# Copyright 2026 The STL authors
"""Engine fixtures of the game tests: Hal, Baku, the referee and seeded games."""

from __future__ import annotations

import pytest

from stl.game import (
    PHYSICALITY_BAKU,
    PHYSICALITY_HAL,
    Game,
    Player,
    Referee,
)


@pytest.fixture
def hal() -> Player:
    return Player(name="Hal", physicality=PHYSICALITY_HAL)


@pytest.fixture
def baku() -> Player:
    return Player(name="Baku", physicality=PHYSICALITY_BAKU)


@pytest.fixture
def referee() -> Referee:
    return Referee()


@pytest.fixture
def game(hal: Player, baku: Player, referee: Referee) -> Game:
    """Game with Hal dropping first, seeded for determinism."""
    g = Game(player1=hal, player2=baku, referee=referee, first_dropper=hal)
    g.seed(42)
    return g
