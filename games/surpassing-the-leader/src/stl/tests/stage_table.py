# Copyright 2026 The STL authors
"""A stand-in for the DTH table that the Hal and server tests share."""

from __future__ import annotations

import numpy as np

from stl.dth import Stage
from stl.hal import ACTION_COUNT


def certified_stage(matrix: np.ndarray | None = None) -> Stage:
    resolved = (
        np.eye(ACTION_COUNT, dtype=np.float64)
        if matrix is None
        else np.asarray(matrix, dtype=np.float64)
    )
    uniform = np.full(ACTION_COUNT, 1.0 / ACTION_COUNT, dtype=np.float64)
    return Stage(
        state=(0, 60, 0, 60),
        value=1.0 / ACTION_COUNT,
        matrix=resolved,
        drop=uniform.copy(),
        check=uniform.copy(),
        gap=0.0,
    )


class StageTable:
    """Stand in for ``stl.dth.Table.stage``: every state gets one fixed certified
    stage, and ``states`` records each state asked for."""

    def __init__(self, matrix: np.ndarray | None = None) -> None:
        self.matrix = matrix
        self.states: list[tuple[int, int, int, int]] = []

    def stage(self, state: tuple[int, int, int, int]) -> Stage:
        a, b, c, d = state
        normalized = (int(a), int(b), int(c), int(d))
        self.states.append(normalized)
        stage = certified_stage(self.matrix)
        return Stage(
            state=normalized,
            value=stage.value,
            matrix=stage.matrix,
            drop=stage.drop,
            check=stage.check,
            gap=stage.gap,
        )
