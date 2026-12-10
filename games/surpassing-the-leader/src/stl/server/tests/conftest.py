# Copyright 2026 The STL authors
"""Play sessions, local browser clients and fakes for the server tests.

The fakes stand in for Hal and the hosted Redis store. The server tests import
these helpers as ``stl.server.tests.conftest``.
"""

from __future__ import annotations

import random
from typing import TypedDict, Unpack

from fastapi.testclient import TestClient

from stl.game import (
    OPENING_START_CLOCK,
    PHYSICALITY_BAKU,
    PHYSICALITY_HAL,
    Game,
    Player,
    Referee,
)
from stl.server.app import SessionConfig, create_app
from stl.server.session import PlaySession


class RecordingHal:
    """Hal stand-in that records exactly when it is consulted."""

    def __init__(self, second: int = 30) -> None:
        self.second = second
        self.calls: list[str] = []
        self.provider = object()

    def choose_action(self, game: Game, role: str, turn_duration: int) -> int:
        del game
        self.calls.append(role)
        return min(self.second, turn_duration)


def make_session(
    *,
    hal_agent: RecordingHal | StubHal | None = None,
    seed: int | None = 41,
    start_clock: int = OPENING_START_CLOCK,
    max_half_rounds: int | None = None,
    human_display_name: str = "Baku",
) -> PlaySession:
    hal = Player(name="Hal", physicality=PHYSICALITY_HAL)
    human = Player(name="Baku", physicality=PHYSICALITY_BAKU)
    game = Game(
        player1=hal,
        player2=human,
        referee=Referee(),
        rng=random.Random(seed),
    )
    game.game_clock = start_clock
    return PlaySession(
        game=game,
        hal_agent=hal_agent if hal_agent is not None else RecordingHal(),
        hal=hal,
        human=human,
        human_display_name=human_display_name,
        game_seed=seed,
        start_clock=start_clock,
        max_half_rounds=max_half_rounds,
    )


class StubHal:
    """Deterministic Hal. Avoids memory-mapping the 2.4 GB DTH artifact."""

    def __init__(self, second: int = 37) -> None:
        self.second = second
        self.provider = object()

    def choose_action(self, game: Game, role: str, turn_duration: int) -> int:
        del game, role
        return min(self.second, turn_duration)


class ClientConfig(TypedDict, total=False):
    human_name: str
    start_clock: int
    max_half_rounds: int | None


def make_client(**config: Unpack[ClientConfig]) -> TestClient:
    app = create_app(
        hal_factory=StubHal,
        config=SessionConfig(seed=41, **config),
        webclient_dist=None,
    )
    return TestClient(app)


def play_out(client: TestClient, snapshot: dict) -> dict:
    """Drive one game from the rules screen to game over with the first legal second."""

    snapshot = client.post(
        "/api/session/begin", json={"sequence": snapshot["sequence"]}
    ).json()
    while snapshot["phase"] == "awaiting_action":
        snapshot = client.post(
            "/api/session/action",
            json={
                "sequence": snapshot["sequence"],
                "second": snapshot["legal_seconds"][0],
            },
        ).json()
        snapshot = client.post(
            "/api/session/ack", json={"sequence": snapshot["sequence"]}
        ).json()
    assert snapshot["phase"] == "game_over"
    return snapshot


class MemoryStore:
    """Hold hosted session records in memory with the compare-and-set of the
    Redis store."""

    def __init__(self) -> None:
        self.rows = {}

    async def get(self, key: str) -> str | None:
        return self.rows.get(key)

    async def compare_set(self, key: str, old: str | None, new: str) -> bool:
        if self.rows.get(key) != old:
            return False
        self.rows[key] = new
        return True


def begin(client: TestClient) -> dict:
    """Open the first decision of a hosted game and return its snapshot."""
    state = client.get("/api/session").json()
    response = client.post("/api/session/begin", json={"sequence": state["sequence"]})
    assert response.status_code == 200
    return response.json()
