# Copyright 2026 The STL authors
"""The hosted game on Vercel: cookies, the Redis command log and the ledger.

``create_production_app`` is the Vercel entry and the only reader of environment
variables. Each player gets a secure cookie and one Redis record per game. A
worker replays the record's commands through ``stl.server.app`` and commits each
mutation with a compare-and-set before it returns a reveal. The Supabase ledger
keeps one row per game, rewritten after each resolved half-round. A row holds
only what an outcome screen has shown plus the private seeds, which never reach
a browser and let an offline job replay the game.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import time
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from stl.dth import Table
from stl.hal import TranslatedHal
from stl.server.app import (
    PlayerNameRequest,
    SeriesConfig,
    SessionConfig,
    create_app,
    top_standings,
)
from stl.server.session import PolicyDrivenAgent

__all__ = ["create_production_app"]

MAX_REQUEST_BYTES = 4096
HTTP_OK = 200
COOKIE = "stl_session"
TTL_SECONDS = 7 * 24 * 60 * 60
PLAYER_COOKIE = "stl_player"
PLAYER_TTL_SECONDS = 365 * 24 * 60 * 60
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
_log = logging.getLogger(__name__)
_PROCESS_ID = secrets.token_hex(4)
_PROCESS_BOOTED = time.monotonic()


def _process_age() -> str:
    """Seconds since the kernel started this process, where Linux reports it."""
    try:
        with Path("/proc/self/stat").open() as file:
            ticks = int(file.read().rsplit(")", 1)[1].split()[19])
        with Path("/proc/uptime").open() as file:
            uptime = float(file.read().split()[0])
        return f"{uptime - ticks / os.sysconf('SC_CLK_TCK'):.1f}"
    except (OSError, ValueError, IndexError):
        return "-"


_AGE_AT_IMPORT = _process_age()
_LOADED_FROM_BYTECODE = (
    "yes" if __spec__ and __spec__.cached and Path(__spec__.cached).exists() else "no"
)
_READ_PATHS = {"/api/rules", "/api/session", "/api/transcript"}
MAX_HELD_GAMES = 256
_WRITE_PATHS = {
    "/api/session",
    "/api/session/begin",
    "/api/session/action",
    "/api/session/ack",
    "/api/session/restart",
}


class HeldGame(NamedTuple):
    stored: str
    game: FastAPI
    series_id: str
    commands: list


class SessionStore(Protocol):
    async def get(self, key: str) -> str | None: ...
    async def compare_set(self, key: str, old: str | None, new: str) -> bool: ...


class SessionMemory(Protocol):
    def dump(self, app: FastAPI) -> str: ...
    def restore(self, app: FastAPI, memory: str) -> None: ...


def _public(payload: object) -> object:
    if isinstance(payload, dict):
        return {
            key: None if key in {"seed", "game_seed", "base_seed"} else _public(value)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [_public(value) for value in payload]
    return payload


def _cross_origin(request: Request) -> bool:
    origin = request.headers.get("origin")
    return bool(origin) and origin.rstrip("/") != str(request.base_url).rstrip("/")


def _player_id(request: Request) -> str | None:
    token = request.cookies.get(PLAYER_COOKIE, "")
    if _TOKEN.fullmatch(token) is None:
        return None
    return hashlib.sha256(token.encode()).hexdigest()


async def _ledger_write(write: Callable[[], Awaitable[None]]) -> None:
    """A ledger failure must not hide a reveal the session store has committed.

    The caller passes a function, so building the row fails here as well.
    """
    try:
        await write()
    except Exception:
        _log.exception("game ledger write failed")


def create_hosted_app(
    store: SessionStore,
    factory: Callable[[int, int, int], FastAPI],
    *,
    version: str,
    secure_cookie: bool = True,
    ledger: GameLedger | None = None,
    memory: SessionMemory | None = None,
    policy_label: str = "certified-dth",
) -> FastAPI:
    """Replay accepted commands with private seeds; persist before revealing.

    A record is one game: its seeds, the sequence its session starts at, and
    the commands accepted since. A restart and a next game each replace the
    record with a fresh one and an empty command list, so replay cost follows
    the current game. The fresh record gets new seeds, so a reload cannot
    rehearse Hal's samples, and the next sequence number, so a request from
    before the change stays stale. An optional memory adapter checkpoints
    opponent evidence at each game boundary. A new worker restores that evidence
    before replay. The checkpoint and accepted commands share one compare-and-set
    record. A request that loses the compare-and-set reveals nothing, and the
    ledger, which follows the committed record, gets no write from it.

    A process keeps the game it last served beside the stored text that game
    matches. A request whose stored text still matches plays on that game and
    skips the rebuild. A held game that another process has moved past plays
    the commands it lacks. A held game from another record is rebuilt, so a
    process cannot answer from a stale game. A request takes its held game out
    of the table while it runs, so a concurrent request for the same player
    rebuilds its own copy. A refused command leaves the game unheld.

    The client's first reads run in parallel, so only ``GET /api/session`` mints
    the session and player cookies. One page load therefore mints one player;
    two tabs opened together can mint two, and the browser keeps the last. One
    shared unplayed game answers a cookieless ``/api/rules`` read, because the
    rules do not depend on the seed. The ledger row is rewritten after each
    resolved half-round and again on the closing acknowledgement, in case the
    last write failed. A restart closes the old series' open game.
    """
    held_games: OrderedDict[str, HeldGame] = OrderedDict()
    unplayed: list[FastAPI] = []
    app = FastAPI(
        title="Surpassing The Leader", docs_url=None, redoc_url=None, openapi_url=None
    )

    served = 0

    @app.middleware("http")
    async def add_latency_diagnosis(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        nonlocal served
        served += 1
        started = time.monotonic()
        response = await call_next(request)
        response.headers["x-stl-diagnosis"] = (
            f"instance={_PROCESS_ID} up={started - _PROCESS_BOOTED:.1f} n={served} "
            f"ms={(time.monotonic() - started) * 1000:.0f} "
            f"held={getattr(request.state, 'held', '-')} "
            f"age={_process_age()} age_at_import={_AGE_AT_IMPORT} "
            f"bytecode={_LOADED_FROM_BYTECODE}"
        )
        return response

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "policy": policy_label, "version": version}

    async def board(player_id: str | None) -> JSONResponse:
        try:
            payload = await cast("GameLedger", ledger).leaderboard(player_id or "")
            body = top_standings(payload).model_dump()
        except (httpx.HTTPError, RuntimeError, ValueError):
            return JSONResponse(
                {"detail": "The leaderboard is unavailable."},
                status_code=503,
                headers={"Cache-Control": "no-store"},
            )
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    @app.get("/api/leaderboard")
    async def read_leaderboard(request: Request) -> JSONResponse:
        if ledger is None:
            return JSONResponse({"detail": "Unknown route"}, status_code=404)
        return await board(_player_id(request))

    @app.post("/api/leaderboard/name")
    async def post_name(request: Request) -> JSONResponse:
        if ledger is None:
            return JSONResponse({"detail": "Unknown route"}, status_code=404)
        if _cross_origin(request):
            return JSONResponse(
                {"detail": "Cross-origin action refused"}, status_code=403
            )
        data = await request.body()
        if len(data) > MAX_REQUEST_BYTES:
            return JSONResponse({"detail": "Request is too large"}, status_code=413)
        try:
            name = PlayerNameRequest.model_validate_json(data).name
        except ValidationError as error:
            # constraint: pydantic prefixes a validator's message with "Value error, ".
            reason = error.errors()[0]["msg"].removeprefix("Value error, ")
            return JSONResponse(
                {"detail": reason[:1].upper() + reason[1:] + "."}, status_code=422
            )
        player_id = _player_id(request)
        if player_id is None:
            return JSONResponse(
                {"detail": "Session expired. Reload the page."}, status_code=409
            )
        try:
            posted = await ledger.set_player_name(player_id, name)
        except (httpx.HTTPError, RuntimeError, ValueError):
            return JSONResponse(
                {"detail": "The leaderboard is unavailable."}, status_code=503
            )
        if posted == "no_game":
            return JSONResponse(
                {"detail": "Play a game before you post a name."}, status_code=409
            )
        if posted == "too_soon":
            return JSONResponse(
                {"detail": "Wait a minute before you change the name."},
                status_code=429,
            )
        if posted != "ok":
            return JSONResponse(
                {"detail": "The leaderboard is unavailable."}, status_code=503
            )
        return await board(player_id)

    @app.api_route("/api/{path:path}", methods=["GET", "POST"])
    async def route(request: Request, path: str) -> JSONResponse:
        route_path = f"/api/{path}"
        command: dict = {}
        mutation = request.method == "POST"
        if route_path not in (_WRITE_PATHS if mutation else _READ_PATHS):
            return JSONResponse({"detail": "Unknown route"}, status_code=404)
        if mutation:
            if _cross_origin(request):
                return JSONResponse(
                    {"detail": "Cross-origin action refused"}, status_code=403
                )
            data = await request.body()
            if len(data) > MAX_REQUEST_BYTES:
                return JSONResponse({"detail": "Request is too large"}, status_code=413)
            try:
                command = json.loads(data)
            except (ValueError, UnicodeDecodeError):
                return JSONResponse({"detail": "Invalid JSON"}, status_code=422)
            if not isinstance(command, dict):
                return JSONResponse({"detail": "Expected an object"}, status_code=422)
            if any(
                key in command for key in ("seed", "start_clock", "max_half_rounds")
            ):
                return JSONResponse(
                    {"detail": "Game settings are server-controlled"}, status_code=422
                )
        token = request.cookies.get(COOKIE, "")
        valid_token = _TOKEN.fullmatch(token) is not None
        player_id = _player_id(request)
        player_token = None
        key = (
            "stl:v1:" + hashlib.sha256(token.encode()).hexdigest()
            if valid_token
            else None
        )
        try:
            raw = await store.get(key) if key else None
            record = json.loads(raw) if raw else None
            new_cookie = False
            if record is not None and record["version"] != version:
                record, raw, key = None, None, None
            if record is None:
                if mutation:
                    return JSONResponse(
                        {"detail": "Session expired. Reload the page."}, status_code=409
                    )
                record = {
                    "version": version,
                    "series_id": secrets.token_hex(16),
                    "game_seed": secrets.randbits(128),
                    "policy_seed": secrets.randbits(128),
                    "sequence_start": 0,
                    "events": [],
                }
                if route_path == "/api/session":
                    token = secrets.token_urlsafe(32)
                    key = "stl:v1:" + hashlib.sha256(token.encode()).hexdigest()
                    raw = json.dumps(record, separators=(",", ":"))
                    if not await store.compare_set(key, None, raw):
                        message = "session creation collision"
                        raise RuntimeError(message)
                    new_cookie = True
            if player_id is None and not mutation and route_path == "/api/session":
                player_token = secrets.token_urlsafe(32)
            series_id = record["series_id"]
            history = None
            held = held_games.pop(key, None) if key else None
            played = len(held.commands) if held else 0
            if held is not None and held.stored == raw:
                request.state.held = "hit"
                inner, pending = held.game, []
            elif (
                held is not None
                and held.series_id == series_id
                and record["events"][:played] == held.commands
            ):
                request.state.held = "behind"
                inner, pending = held.game, record["events"][played:]
            elif raw is None and route_path == "/api/rules":
                request.state.held = "rules"
                if not unplayed:
                    unplayed.append(factory(0, 0, 0))
                inner, pending = unplayed[0], []
            else:
                request.state.held = "miss"
                inner = factory(
                    record["game_seed"],
                    record["policy_seed"],
                    record.get("sequence_start", 0),
                )
                if memory is not None and record.get("opponent_memory") is not None:
                    memory.restore(inner, record["opponent_memory"])
                pending = record["events"]
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=inner), base_url="http://arena"
            ) as client:
                for event in pending:
                    replay = await client.post(event["path"], json=event["body"])
                    if replay.status_code != HTTP_OK:
                        message = "stored session could not be replayed"
                        raise RuntimeError(message)
                response = await client.request(
                    request.method, route_path, json=command if mutation else None
                )
                snapshot = response.json() if response.status_code == HTTP_OK else None
                if (
                    ledger is not None
                    and player_id is not None
                    and snapshot is not None
                    and (
                        route_path == "/api/session/action"
                        or (
                            route_path == "/api/session/ack"
                            and snapshot["phase"] == "game_over"
                        )
                    )
                ):
                    transcript = await client.get("/api/transcript")
                    if transcript.status_code == HTTP_OK:
                        history = transcript.json()
            restarted = snapshot is not None and route_path == "/api/session/restart"
            next_game = (
                snapshot is not None and mutation and route_path == "/api/session"
            )
            if restarted or next_game:
                checkpoint = memory.dump(inner) if memory is not None else None
                record = {
                    "version": version,
                    "series_id": secrets.token_hex(16),
                    "game_seed": secrets.randbits(128),
                    "policy_seed": secrets.randbits(128),
                    "sequence_start": int(response.json()["sequence"]),
                    "events": [],
                }
                if checkpoint is not None:
                    record["opponent_memory"] = checkpoint
                fresh = factory(
                    record["game_seed"], record["policy_seed"], record["sequence_start"]
                )
                if checkpoint is not None and memory is not None:
                    memory.restore(fresh, checkpoint)
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=fresh), base_url="http://arena"
                ) as client:
                    response = await client.get("/api/session")
                if response.status_code != HTTP_OK:
                    message = "fresh game could not be opened"
                    raise RuntimeError(message)
                inner = fresh
            elif mutation and response.status_code == HTTP_OK:
                record["events"].append({"path": route_path, "body": command})
            if mutation and response.status_code == HTTP_OK:
                updated = json.dumps(record, separators=(",", ":"))
                if not await store.compare_set(cast("str", key), raw, updated):
                    return JSONResponse(
                        {"detail": "Stale sequence. Reload the current turn."},
                        status_code=409,
                        headers={"Cache-Control": "no-store"},
                    )
                raw = updated
            if key and raw and (not mutation or response.status_code == HTTP_OK):
                held_games[key] = HeldGame(
                    raw,
                    inner,
                    record["series_id"],
                    list(record["events"]),
                )
                while len(held_games) > MAX_HELD_GAMES:
                    held_games.popitem(last=False)
            if ledger is not None and restarted:
                await _ledger_write(
                    lambda: cast("GameLedger", ledger).abandon_series(series_id)
                )
            elif history is not None:

                async def record_row() -> None:
                    row = game_row(
                        player_id=cast("str", player_id),
                        series_id=series_id,
                        policy_seed=record["policy_seed"],
                        version=version,
                        snapshot=cast("dict", snapshot),
                        transcript=history,
                    )
                    if row is not None:
                        await cast("GameLedger", ledger).record_game(row)

                await _ledger_write(record_row)
            result = JSONResponse(
                _public(response.json()),
                status_code=response.status_code,
                headers={"Cache-Control": "no-store"},
            )
            if new_cookie:
                result.set_cookie(
                    COOKIE,
                    token,
                    max_age=TTL_SECONDS,
                    secure=secure_cookie,
                    httponly=True,
                    samesite="strict",
                    path="/",
                )
            if player_token is not None:
                result.set_cookie(
                    PLAYER_COOKIE,
                    player_token,
                    max_age=PLAYER_TTL_SECONDS,
                    secure=secure_cookie,
                    httponly=True,
                    samesite="strict",
                    path="/",
                )
            return result
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError):
            return JSONResponse(
                {"detail": "Game storage is unavailable. Please retry."},
                status_code=503,
                headers={"Cache-Control": "no-store"},
            )

    return app


class RedisSessionStore:
    """Use an atomic Redis compare-and-set to serialize competing mutations."""

    def __init__(self, url: str, token: str) -> None:
        if not url.startswith("https://") or not token:
            message = "session storage requires an HTTPS URL and token"
            raise ValueError(message)
        self.url, self.token = url, token
        self._client: httpx.AsyncClient | None = None

    async def command(self, command: list) -> object:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15)
        try:
            response = await self._client.post(
                self.url,
                json=command,
                headers={"Authorization": f"Bearer {self.token}"},
            )
        except (httpx.TransportError, RuntimeError):
            # constraint: a suspended Vercel worker can wake with a dead
            # connection or a closed event loop.
            self._client = httpx.AsyncClient(timeout=15)
            response = await self._client.post(
                self.url,
                json=command,
                headers={"Authorization": f"Bearer {self.token}"},
            )
        response.raise_for_status()
        body = response.json()
        if "error" in body:
            message = "session storage command failed"
            raise RuntimeError(message)
        return body["result"]

    async def get(self, key: str) -> str | None:
        return cast("str | None", await self.command(["GET", key]))

    async def compare_set(self, key: str, old: str | None, new: str) -> bool:
        script = """
local current = redis.call('GET', KEYS[1])
if (ARGV[1] == 'missing' and current) or
   (ARGV[1] == 'present' and current ~= ARGV[2]) then return 0 end
redis.call('SET', KEYS[1], ARGV[3], 'EX', ARGV[4])
return 1
"""
        result = await self.command(
            [
                "EVAL",
                script,
                1,
                key,
                "missing" if old is None else "present",
                old or "",
                new,
                TTL_SECONDS,
            ]
        )
        return result == 1


class GameLedger(Protocol):
    async def record_game(self, row: dict[str, object]) -> None: ...
    async def abandon_series(self, series_id: str) -> None: ...
    async def set_player_name(self, player_id: str, name: str) -> str:
        """Return ``ok``, ``no_game`` for a player with no recorded game, or
        ``too_soon`` for a rename inside the hold period."""
        ...

    async def leaderboard(self, player_id: str) -> dict[str, object]:
        """Return the public standings with ``player_id``'s row marked; an
        unknown or empty id marks no row."""
        ...


class SupabaseLedger:
    """Call the ledger's Postgres functions through Supabase's REST gateway."""

    def __init__(self, url: str, key: str) -> None:
        if not url.startswith("https://") or not key:
            message = "the game ledger requires an HTTPS URL and a secret key"
            raise ValueError(message)
        self.url, self.key = url.rstrip("/"), key
        self._client: httpx.AsyncClient | None = None

    async def _rpc(self, function: str, arguments: dict[str, object]) -> object:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=5)
        endpoint = f"{self.url}/rest/v1/rpc/{function}"
        headers = {"apikey": self.key}
        try:
            response = await self._client.post(
                endpoint, json=arguments, headers=headers
            )
        except (httpx.TransportError, RuntimeError):
            # constraint: a suspended Vercel worker can wake with a dead
            # connection or a closed event loop.
            self._client = httpx.AsyncClient(timeout=5)
            response = await self._client.post(
                endpoint, json=arguments, headers=headers
            )
        response.raise_for_status()
        return response.json() if response.content else None

    async def record_game(self, row: dict[str, object]) -> None:
        await self._rpc("record_game", {"p": row})

    async def abandon_series(self, series_id: str) -> None:
        await self._rpc("abandon_series", {"p_series": series_id})

    async def set_player_name(self, player_id: str, name: str) -> str:
        return str(
            await self._rpc("set_player_name", {"p_player": player_id, "p_name": name})
        )

    async def leaderboard(self, player_id: str) -> dict[str, object]:
        return cast(
            "dict[str, object]", await self._rpc("leaderboard", {"p_player": player_id})
        )


def life_left(snapshot: dict) -> float | None:
    """The leaderboard score: a winning human's distance from permanent death.

    Capacity less accrued death time less the squandered time still waiting in
    the cylinder. A game the human did not win has no score.
    """

    if not snapshot["winner_is_human"]:
        return None
    human = next(player for player in snapshot["players"] if player["is_human"])
    return max(
        0.0,
        snapshot["ttd_max"] - human["ttd_seconds"] - human["cylinder_seconds"],
    )


def game_row(
    *,
    player_id: str,
    series_id: str,
    policy_seed: int,
    version: str,
    snapshot: dict,
    transcript: dict,
) -> dict[str, object] | None:
    """One ledger row from a post-reveal snapshot and the inner transcript."""

    outcome = snapshot["last_outcome"]
    game = transcript["current_game"]
    if outcome is None or not game["public_history"]:
        return None
    if outcome["game_over"]:
        status = "finished"
    elif outcome["session_ending"]:
        status = "stopped"
    else:
        status = "active"
    finished = status == "finished"
    human = next(player for player in snapshot["players"] if player["is_human"])
    hal = next(player for player in snapshot["players"] if not player["is_human"])
    return {
        "player_id": player_id,
        "series_id": series_id,
        "game_index": game["game_index"],
        "status": status,
        "human_won": bool(snapshot["winner_is_human"]) if finished else None,
        "score": life_left(snapshot) if finished else None,
        "half_rounds": snapshot["half_rounds"],
        "human_cylinder_seconds": human["cylinder_seconds"],
        "human_ttd_seconds": human["ttd_seconds"],
        "human_deaths": human["deaths"],
        "hal_cylinder_seconds": hal["cylinder_seconds"],
        "hal_ttd_seconds": hal["ttd_seconds"],
        "hal_deaths": hal["deaths"],
        "start_clock": game["start_clock"],
        # constraint: the Supabase ledger schema keeps this retired pure-DTH column.
        "pure_dth": False,
        "hal_agent": transcript["hal_agent"],
        "code_version": version,
        # constraint: JSON numbers and Postgres bigint cannot hold a 128-bit seed.
        "game_seed": str(game["seed"]),
        "policy_seed": str(policy_seed),
        "public_history": game["public_history"],
    }


class OpponentMemory:
    """Checkpoint the app's translated Hal evidence, which hal.py serializes."""

    def dump(self, app: FastAPI) -> str:
        return app.state.hal_provider.dump_state()

    def restore(self, app: FastAPI, memory: str) -> None:
        app.state.hal_provider.restore_state(memory)


def create_production_app(artifact: Path, version: str) -> FastAPI:
    """The Vercel entry: translated Hal over the bundled table.

    ``stl.server.deploy`` rechecks 1,200 classes of the table and assigns
    ``version`` before it writes the bundle. A cold start checks only the
    shape and the six anchors: rehashing 2.3 GB cost about ten seconds before
    the first answer. Without both ledger settings the game records nothing and
    serves no leaderboard; a bad ledger setting costs the leaderboard and never
    the game.
    """
    # constraint: httpx logs one INFO line per call, in-process game calls included.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    table = Table.open(artifact)

    def factory(game_seed: int, policy_seed: int, sequence_start: int = 0) -> FastAPI:
        return create_app(
            hal_factory=lambda: PolicyDrivenAgent(
                TranslatedHal(table), seed=policy_seed
            ),
            config=SessionConfig(seed=game_seed),
            series=SeriesConfig(hal_agent="translated-v1", conceal_hal_details=True),
            webclient_dist=None,
            sequence_start=sequence_start,
        )

    url = os.environ.get("KV_REST_API_URL") or os.environ.get(
        "UPSTASH_REDIS_REST_URL", ""
    )
    token = os.environ.get("KV_REST_API_TOKEN") or os.environ.get(
        "UPSTASH_REDIS_REST_TOKEN", ""
    )
    ledger_url = os.environ.get("SUPABASE_URL", "")
    ledger_key = os.environ.get("SUPABASE_SECRET_KEY") or os.environ.get(
        "SUPABASE_SERVICE_ROLE_KEY", ""
    )
    ledger = None
    if ledger_url and ledger_key:
        try:
            ledger = SupabaseLedger(ledger_url, ledger_key)
        except ValueError:
            logging.getLogger(__name__).exception("game ledger is misconfigured")
    return create_hosted_app(
        RedisSessionStore(url, token),
        factory,
        version=version,
        ledger=ledger,
        memory=OpponentMemory(),
        policy_label="translated-hal-v1",
    )
