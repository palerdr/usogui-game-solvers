# Copyright 2026 The STL authors
"""Hal inputs for the Hal tests: decisions, reveals and forecasts.

The Hal tests import these helpers as ``stl.hal.tests.conftest``.
"""

from __future__ import annotations

from stl.hal import (
    CanonicalDecision,
    PerfectHalForecast,
    PerfectHalOpponentModel,
    PublicDecisionState,
    PublicHalfRound,
    PublicPlayerState,
)


def make_decision(
    *,
    role: str = "dropper",
    actor_name: str = "Hal",
    legal_seconds: tuple[int, ...] = tuple(range(1, 61)),
    checker_cylinder: float = 12.0,
    checker_ttd: float = 60.0,
    dropper_cylinder: float = 24.0,
    dropper_ttd: float = 120.0,
) -> CanonicalDecision:
    return CanonicalDecision(
        role=role,
        actor_name=actor_name,
        turn_duration=60,
        legal_seconds=legal_seconds,
        checker_cylinder_seconds=checker_cylinder,
        checker_ttd_seconds=checker_ttd,
        dropper_cylinder_seconds=dropper_cylinder,
        dropper_ttd_seconds=dropper_ttd,
    )


def make_reveal(
    *,
    self_role: str = "dropper",
    self_name: str = "Hal",
    opponent_name: str = "Baku",
    self_action: int = 3,
    opponent_action: int = 7,
    game_index: int = 0,
    half_round_index: int = 0,
    game_over: bool = False,
) -> PublicHalfRound:
    if self_role == "dropper":
        dropper_name, checker_name = self_name, opponent_name
        drop_time, check_time = self_action, opponent_action
    elif self_role == "checker":
        dropper_name, checker_name = opponent_name, self_name
        drop_time, check_time = opponent_action, self_action
    else:
        msg = "self_role must be dropper or checker"
        raise ValueError(msg)
    return PublicHalfRound(
        game_index=game_index,
        half_round_index=half_round_index,
        pre_decision_state=PublicDecisionState(
            game_clock_seconds=720.0,
            round_index=1,
            half_index=1,
            turn_duration=60,
            players=(
                PublicPlayerState(self_name, 24.0, 120.0),
                PublicPlayerState(opponent_name, 12.0, 60.0),
            ),
        ),
        dropper_name=dropper_name,
        checker_name=checker_name,
        drop_time=drop_time,
        check_time=check_time,
        outcome="check_success",
        game_over=game_over,
        winner_name=self_name if game_over else None,
    )


def make_forecast(
    model: PerfectHalOpponentModel,
    role: str,
    *,
    game_index: int = 0,
    decision_index: int = 0,
) -> PerfectHalForecast:
    return model.predict(
        role,
        state_regime=(0, 1, 0, 2),
        game_index=game_index,
        game_decision_index=decision_index,
    )
