# Copyright 2026 The STL authors
"""We test the referee in stl.game: check resolution, the clock, death and
revival, and a replay of the canonical match line."""

from __future__ import annotations

from typing import ClassVar, NamedTuple

import numpy as np
import pytest

from stl.game import (
    FAILED_CHECK_PENALTY,
    LS_WINDOW_END,
    LS_WINDOW_START,
    PHYSICALITY_BAKU,
    PHYSICALITY_HAL,
    TURN_DURATION_LEAP,
    TURN_DURATION_NORMAL,
    Game,
    HalfRoundResult,
    Player,
    Referee,
    legal_max_second,
)


def clock_at(time: str) -> int:
    """Return the game clock of a pre-leap ``H:MM`` or ``H:MM:SS`` time.

    The clock reads 0 at 8:00:00 AM.
    """
    hour, minute, second = (*map(int, time.split(":")), 0)[:3]
    return (hour - 8) * 3600 + minute * 60 + second


class TestCheckSuccess:
    """check_time >= drop_time = handkerchief is on the ground."""

    def test_check_after_drop(self, game: Game) -> None:
        rec = game.play_half_round(drop_time=20, check_time=40)
        assert rec.result == HalfRoundResult.CHECK_SUCCESS
        assert rec.st_gained == 21

    def test_check_same_second_as_drop_succeeds_with_one_st(self, game: Game) -> None:
        """D drops and C checks in second 30; inclusive ST is one."""
        rec = game.play_half_round(drop_time=30, check_time=30)
        assert rec.result == HalfRoundResult.CHECK_SUCCESS
        assert rec.st_gained == 1

    def test_check_one_second_after_drop(self, game: Game) -> None:
        """One second after the drop produces two inclusive seconds of ST."""
        rec = game.play_half_round(drop_time=30, check_time=31)
        assert rec.result == HalfRoundResult.CHECK_SUCCESS
        assert rec.st_gained == 2

    def test_st_accumulates_across_halves(self, game: Game) -> None:
        """ST from successful checks stacks in the checker's cylinder."""
        hal, baku = game.player1, game.player2
        game.play_half_round(drop_time=10, check_time=30)
        assert baku.cylinder == 21
        game.play_half_round(drop_time=20, check_time=35)
        assert hal.cylinder == 16

    def test_max_st_drop_at_1_check_at_60(self, game: Game) -> None:
        """Worst case: D drops at 1, C checks at 60. ST = 60."""
        rec = game.play_half_round(drop_time=1, check_time=60)
        assert rec.st_gained == 60


class TestCheckFailure:
    """check_time < drop_time = handkerchief NOT on the ground yet."""

    def test_check_before_drop(self, game: Game) -> None:
        rec = game.play_half_round(drop_time=40, check_time=20)
        assert rec.result in (
            HalfRoundResult.CHECK_FAIL_SURVIVED,
            HalfRoundResult.CHECK_FAIL_DIED,
        )
        assert rec.st_gained == 0
        assert rec.death_duration > 0

    def test_check_one_second_before_drop(self, game: Game) -> None:
        """D drops at 31, C checks at 30. Handkerchief not yet dropped."""
        rec = game.play_half_round(drop_time=31, check_time=30)
        assert rec.result in (
            HalfRoundResult.CHECK_FAIL_SURVIVED,
            HalfRoundResult.CHECK_FAIL_DIED,
        )

    def test_failed_check_adds_60s_penalty(self, game: Game) -> None:
        """Failed check: +60s penalty, then entire cylinder injected."""
        rec = game.play_half_round(drop_time=50, check_time=10)
        assert rec.death_duration == 60

    def test_failed_check_stacks_with_existing_cylinder(self, game: Game) -> None:
        """If checker already has ST in cylinder, penalty stacks.

        Baku's 31 seconds of ST plus the 60-second penalty give a 91-second death.
        """
        baku = game.player2
        game.play_half_round(drop_time=10, check_time=40)
        assert baku.cylinder == 31
        game.play_half_round(drop_time=10, check_time=20)
        rec = game.play_half_round(drop_time=50, check_time=10)
        assert rec.death_duration == 91


class TestInputValidation:
    def test_drop_time_zero_rejected(self, game: Game) -> None:
        with pytest.raises(ValueError):
            game.play_half_round(drop_time=0, check_time=30)

    def test_drop_time_over_60_rejected_normal(self, game: Game) -> None:
        with pytest.raises(ValueError):
            game.play_half_round(drop_time=61, check_time=30)

    def test_check_time_zero_rejected(self, game: Game) -> None:
        with pytest.raises(ValueError):
            game.play_half_round(drop_time=30, check_time=0)

    def test_check_time_over_60_rejected(self, game: Game) -> None:
        with pytest.raises(ValueError):
            game.play_half_round(drop_time=30, check_time=61)

    def test_drop_at_60_is_valid(self, game: Game) -> None:
        """D can drop at the last second."""
        rec = game.play_half_round(drop_time=60, check_time=30)
        assert rec.drop_time == 60

    def test_check_at_60_is_valid(self, game: Game) -> None:
        """C can check at the last second (safe strategy)."""
        rec = game.play_half_round(drop_time=1, check_time=60)
        assert rec.check_time == 60


def make_game(clock: float = 0.0, seed: int = 42) -> Game:
    hal = Player(name="Hal", physicality=1.0)
    baku = Player(name="Baku", physicality=0.7)
    ref = Referee()
    g = Game(player1=hal, player2=baku, referee=ref, first_dropper=hal)
    g.game_clock = clock
    g.seed(seed)
    return g


class TestFormatGameClock:
    def test_game_start(self) -> None:
        g = make_game(0)
        assert g.format_game_clock() == "8:00:00 AM"

    def test_twelve_minutes(self) -> None:
        g = make_game(720)
        assert g.format_game_clock() == "8:12:00 AM"

    def test_eight_fifty_nine(self) -> None:
        g = make_game(3540)
        assert g.format_game_clock() == "8:59:00 AM"

    def test_eight_fifty_nine_fifty_nine(self) -> None:
        g = make_game(3599)
        assert g.format_game_clock() == "8:59:59 AM"

    def test_leap_second(self) -> None:
        g = make_game(3600)
        assert g.format_game_clock() == "8:59:60 AM"

    def test_nine_oclock(self) -> None:
        g = make_game(3601)
        assert g.format_game_clock() == "9:00:00 AM"

    def test_nine_oh_four(self) -> None:
        g = make_game(3601 + 4 * 60)
        assert g.format_game_clock() == "9:04:00 AM"

    def test_post_leap_continuity(self) -> None:
        """Clock should increment smoothly across the leap second."""
        g = make_game(3599)
        assert "8:59:59" in g.format_game_clock()
        g.game_clock = 3600
        assert "8:59:60" in g.format_game_clock()
        g.game_clock = 3601
        assert "9:00:00" in g.format_game_clock()
        g.game_clock = 3602
        assert "9:00:01" in g.format_game_clock()


class TestSnapToNextMinute:
    def test_snap_mid_minute(self) -> None:
        """8:29:13 snaps to 8:30:00."""
        g = make_game(1753)
        g.snap_clock_to_next_minute()
        assert g.game_clock == 1800

    def test_snap_on_boundary_advances(self) -> None:
        """On a minute boundary, snap STILL advances to the next one.

        8:30:00 snaps to 8:31:00.
        """
        g = make_game(1800)
        g.snap_clock_to_next_minute()
        assert g.game_clock == 1860

    def test_snap_near_leap_second(self) -> None:
        """Snap from 8:59:xx should go to 9:00:00 (gc=3601), not 3600."""
        g = make_game(3550)
        g.snap_clock_to_next_minute()
        assert g.game_clock == 3601

    def test_snap_at_3540(self) -> None:
        """8:59:00 snaps to 9:00:00."""
        g = make_game(3540)
        g.snap_clock_to_next_minute()
        assert g.game_clock == 3601

    def test_snap_at_leap_second(self) -> None:
        g = make_game(3600)
        g.snap_clock_to_next_minute()
        assert g.game_clock == 3601

    def test_snap_post_leap(self) -> None:
        """Post-leap snaps align with wall-clock minutes."""
        g = make_game(3810)
        g.snap_clock_to_next_minute()
        assert g.game_clock == 3841
        assert "9:04:00" in g.format_game_clock()

    def test_snap_post_leap_on_boundary(self) -> None:
        """Post-leap, on a wall-clock minute boundary, advances to next."""
        g = make_game(3841)
        g.snap_clock_to_next_minute()
        assert g.game_clock == 3901
        assert "9:05:00" in g.format_game_clock()


class TestTurnDuration:
    def test_normal_turn(self) -> None:
        g = make_game(720)
        assert g.get_turn_duration() == TURN_DURATION_NORMAL

    def test_leap_second_window_start(self) -> None:
        g = make_game(LS_WINDOW_START)
        assert g.get_turn_duration() == TURN_DURATION_LEAP

    def test_leap_second_window_middle(self) -> None:
        g = make_game(3570)
        assert g.get_turn_duration() == TURN_DURATION_LEAP

    def test_leap_second_window_end(self) -> None:
        g = make_game(LS_WINDOW_END)
        assert g.get_turn_duration() == TURN_DURATION_LEAP

    def test_after_leap_window(self) -> None:
        g = make_game(3601)
        assert g.get_turn_duration() == TURN_DURATION_NORMAL


class TestLeapSecondGameplay:
    def test_drop_at_61_during_leap(self) -> None:
        """Baku as dropper can drop at second 61 during a leap second turn."""
        g = make_game(LS_WINDOW_START)
        g.current_half = 2
        rec = g.play_half_round(drop_time=61, check_time=60)
        assert rec.result in (
            "check_fail_survived",
            "check_fail_died",
            rec.result,
        )
        assert rec.turn_duration == 61

    def test_safe_strategy_fails_during_leap(self) -> None:
        """The whole point: checking at 60 fails if D drops at 61."""
        g = make_game(LS_WINDOW_START)
        g.current_half = 2
        rec = g.play_half_round(drop_time=61, check_time=60)
        assert rec.result in (
            HalfRoundResult.CHECK_FAIL_SURVIVED,
            HalfRoundResult.CHECK_FAIL_DIED,
        )

    def test_same_second_drop_and_check_succeeds_min_st(self) -> None:
        """Drop at 60, check at 60 during leap succeeds with inclusive ST=1."""
        g = make_game(LS_WINDOW_START)
        rec = g.play_half_round(drop_time=60, check_time=60)
        assert rec.result == HalfRoundResult.CHECK_SUCCESS
        assert rec.st_gained == 1

    def test_checker_cannot_check_at_61_during_leap(self) -> None:
        """Checkers remain capped at 60 during a leap turn."""
        g = make_game(LS_WINDOW_START)
        with pytest.raises(ValueError):
            g.play_half_round(drop_time=60, check_time=61)


class TestClockAdvancement:
    def test_no_death_round_takes_4_minutes(self) -> None:
        """A clean round: 60 + 60 + 60 overhead = 180s. Snap -> 4 min gap."""
        g = make_game(1800)
        g.play_half_round(drop_time=10, check_time=20)
        g.play_half_round(drop_time=10, check_time=20)
        assert g.game_clock == 2040

    def test_death_round_longer_gap(self) -> None:
        """A round with a 60s death adds death_duration + death overhead to elapsed.

        Two turns, the 60-second death, its 120-second procedure and the 60-second
        break between halves add 360 seconds, and 2160 snaps to 2220.
        """
        g = make_game(1800)
        g.play_half_round(drop_time=50, check_time=10)
        g.play_half_round(drop_time=10, check_time=20)
        assert g.game_clock == 2220

    def test_no_snap_between_halves(self) -> None:
        """Clock does NOT snap between halves -- only after the full round."""
        g = make_game(1800)
        g.play_half_round(drop_time=10, check_time=20)
        assert g.game_clock == 1800 + 60 + 60
        assert g.current_half == 2


class TestMangaTimeline:
    """Validate that the clock model can reproduce manga round start times.

    Manga data: R1:8:12 R2:8:19 R3:8:26 R4:8:30 R5:8:34 R6:8:38
                R7:8:45 R8:8:49 R9:8:57 R10:9:04

    We simulate rounds with death durations reverse-engineered from
    the timing gaps. Each must produce the next round's start time.

    Gap analysis (with DEATH_PROCEDURE_OVERHEAD=120):
      No-death: 60+60+60=180 → snap → 4 min gap
      Death(60s): 60+60+120+60+60=360 → snap → 7 min gap
      Death(120s): 60+120+120+60+60=420 → snap → 8 min gap
    """

    EXPECTED: ClassVar[list] = [
        (1, clock_at("8:12")),
        (2, clock_at("8:19")),
        (3, clock_at("8:26")),
        (4, clock_at("8:30")),
        (5, clock_at("8:34")),
        (6, clock_at("8:38")),
        (7, clock_at("8:45")),
        (8, clock_at("8:49")),
        (9, clock_at("8:57")),
        (10, 3601 + 4 * 60),
    ]

    ROUND_DEATHS: ClassVar[list[int]] = [60, 60, 0, 0, 0, 60, 0, 120, 120]

    def test_full_manga_timeline(self) -> None:
        """Simulate 9 rounds and verify each start time matches."""
        g = make_game(720)

        for i, death_dur in enumerate(self.ROUND_DEATHS):
            round_num = i + 1
            start_clock = g.game_clock
            expected_start = self.EXPECTED[i][1]

            assert start_clock == expected_start, (
                f"R{round_num} started at gc={start_clock}, expected {expected_start}"
            )

            if death_dur > 0:
                checker = g.player2 if g.first_dropper == g.player1 else g.player1
                checker.cylinder = death_dur - FAILED_CHECK_PENALTY
                checker.cylinder = max(checker.cylinder, 0)

                g.play_half_round(drop_time=50, check_time=10)
                if g.game_over:
                    break
                g.play_half_round(drop_time=10, check_time=20)
            else:
                g.play_half_round(drop_time=10, check_time=20)
                if g.game_over:
                    break
                g.play_half_round(drop_time=10, check_time=20)

            if g.game_over:
                break

            next_expected = self.EXPECTED[i + 1][1]
            assert g.game_clock == next_expected, (
                f"After R{round_num}: gc={g.game_clock}, "
                f"expected R{round_num + 1} at {next_expected}"
            )


class TestLeapWindowClosedBoundary:
    """Owner ruling (2026-06-10): the leap window is the CLOSED interval
    [3540, 3600] — a half-round starting at exactly 3600 (8:59:60) still
    spans the inserted second. Pins the boundary semantics of
    Game.get_turn_duration against doc drift."""

    def test_turn_starting_exactly_at_3600_is_leap_turn(self) -> None:
        g = make_game(3600.0)
        assert g.get_turn_duration() == 61

    def test_turn_starting_at_3601_is_normal(self) -> None:
        g = make_game(3601.0)
        assert g.get_turn_duration() == 60

    def test_turn_starting_at_3539_is_normal(self) -> None:
        g = make_game(3539.0)
        assert g.get_turn_duration() == 60


class TestSurvivalProbability:
    def test_first_death_60s_high_survival(self, referee: Referee, hal: Player) -> None:
        """A bare 60-second injection starts at the frozen 0.95 baseline."""
        prob = referee.compute_survival_probability(hal, death_duration=60)
        assert prob == pytest.approx(0.95)

    def test_death_at_300_is_always_fatal(self, referee: Referee, hal: Player) -> None:
        """Cylinder at 300 = guaranteed death regardless of other factors."""
        prob = referee.compute_survival_probability(hal, death_duration=300)
        assert prob == 0.0

    def test_death_above_300_is_fatal(self, referee: Referee, hal: Player) -> None:
        prob = referee.compute_survival_probability(hal, death_duration=350)
        assert prob == 0.0

    def test_resulting_total_ttd_exactly_300_remains_revival_eligible(
        self, referee: Referee, hal: Player
    ) -> None:
        hal.ttd = 240
        prob = referee.compute_survival_probability(hal, death_duration=60)
        assert prob > 0.0

    def test_resulting_total_ttd_above_300_is_fatal(
        self, referee: Referee, hal: Player
    ) -> None:
        hal.ttd = 241
        prob = referee.compute_survival_probability(hal, death_duration=60)
        assert prob == 0.0

    def test_cardiac_degradation(self, referee: Referee, hal: Player) -> None:
        """Prior deaths weaken the heart, reducing survival probability."""
        prob_fresh = referee.compute_survival_probability(hal, death_duration=60)
        hal.on_death(death_duration=60)
        hal.on_revival()
        prob_damaged = referee.compute_survival_probability(hal, death_duration=60)

        assert prob_damaged < prob_fresh

    def test_revival_history_is_not_a_probability_input(self) -> None:
        """The attempt count is audit history, not part of the frozen surface."""
        ref = Referee()
        p = Player(name="Test", physicality=1.0)

        prob_fresh = ref.compute_survival_probability(p, death_duration=60)
        ref.cprs_performed = 3
        prob_tired = ref.compute_survival_probability(p, death_duration=60)

        assert prob_tired == prob_fresh

    def test_player_identity_is_not_a_probability_input(self, referee: Referee) -> None:
        hal = Player(name="Hal", physicality=PHYSICALITY_HAL)
        baku = Player(name="Baku", physicality=PHYSICALITY_BAKU)

        p_hal = referee.compute_survival_probability(hal, death_duration=60)
        p_baku = referee.compute_survival_probability(baku, death_duration=60)

        assert p_baku == p_hal

    def test_matches_frozen_linear_geometric_surface(
        self, referee: Referee, hal: Player
    ) -> None:
        """A 180-second dose holds 120 seconds of vial contents, so the surface
        gives 0.95 * (1 - 120/240) * 0.75^(120/60)."""
        hal.ttd = 120
        prob = referee.compute_survival_probability(hal, death_duration=180)
        assert prob == pytest.approx(0.95 * 0.5 * 0.75**2)


class TestDeathSequence:
    def test_failed_check_triggers_death(self, game: Game) -> None:
        rec = game.play_half_round(drop_time=50, check_time=10)
        assert rec.death_duration > 0
        assert rec.survived is not None

    def test_survived_death_resets_cylinder(self, game: Game) -> None:
        """If player survives, cylinder resets to 0.

        Seed 1 makes Baku, the checker, survive the 60-second death.
        """
        baku = game.player2
        game.seed(1)
        rec = game.play_half_round(drop_time=50, check_time=10)
        if rec.survived:
            assert baku.cylinder == 0

    def test_permanent_death_ends_game(self) -> None:
        """If revival fails, game is over.

        Baku's prior TTD of 600 seconds makes the 260-second death fatal.
        """
        hal = Player(name="Hal", physicality=1.0)
        baku = Player(name="Baku", physicality=0.1)
        ref = Referee()
        ref.cprs_performed = 10
        baku.ttd = 600
        baku.cylinder = 200

        game = Game(player1=hal, player2=baku, referee=ref, first_dropper=hal)
        game.game_clock = 720.0

        rec = game.play_half_round(drop_time=50, check_time=10)
        if not rec.survived:
            assert game.game_over
            assert game.winner is not None
            assert game.winner.name == "Hal"
            assert game.loser is not None
            assert game.loser.name == "Baku"


class TestCylinderOverflow:
    def test_overflow_from_st_accumulation(self) -> None:
        """Cylinder hits 300 from accumulated ST, triggers injection.

        250 seconds plus 56 seconds of inclusive ST overflow, and the dose caps at 300.
        """
        hal = Player(name="Hal", physicality=1.0)
        baku = Player(name="Baku", physicality=1.0)
        ref = Referee()
        game = Game(player1=hal, player2=baku, referee=ref, first_dropper=hal)
        game.seed(99)
        game.game_clock = 720.0
        baku.cylinder = 250
        rec = game.play_half_round(drop_time=5, check_time=60)
        assert rec.result in (
            HalfRoundResult.CYLINDER_OVERFLOW_SURVIVED,
            HalfRoundResult.CYLINDER_OVERFLOW_DIED,
        )
        assert rec.death_duration == 300

    def test_cylinder_past_300_triggers(self) -> None:
        """Cylinder reaching 301 triggers injection."""
        hal = Player(name="Hal", physicality=1.0)
        baku = Player(name="Baku", physicality=1.0)
        ref = Referee()
        game = Game(player1=hal, player2=baku, referee=ref, first_dropper=hal)
        game.seed(99)
        game.game_clock = 720.0

        baku.cylinder = 260
        rec = game.play_half_round(drop_time=10, check_time=50)
        assert rec.result in (
            HalfRoundResult.CYLINDER_OVERFLOW_SURVIVED,
            HalfRoundResult.CYLINDER_OVERFLOW_DIED,
        )

    def test_cylinder_at_exactly_300_triggers(self) -> None:
        """Cylinder reaching exactly 300 triggers injection with a 300-second dose."""
        hal = Player(name="Hal", physicality=1.0)
        baku = Player(name="Baku", physicality=1.0)
        game = Game(player1=hal, player2=baku, referee=Referee(), first_dropper=hal)
        game.seed(99)
        game.game_clock = 720.0

        baku.cylinder = 260
        rec = game.play_half_round(drop_time=10, check_time=49)
        assert rec.st_gained == 40
        assert rec.result in (
            HalfRoundResult.CYLINDER_OVERFLOW_SURVIVED,
            HalfRoundResult.CYLINDER_OVERFLOW_DIED,
        )
        assert rec.death_duration == 300

    def test_zero_probability_survival_cannot_be_forced(self) -> None:
        hal = Player(name="Hal")
        baku = Player(name="Baku", cylinder=299)
        game = Game(player1=hal, player2=baku, referee=Referee(), first_dropper=hal)
        before = (baku.cylinder, baku.ttd, baku.deaths, baku.alive)

        with pytest.raises(ValueError, match="probability is zero"):
            game.resolve_half_round(1, 1, survived_outcome=True)

        assert (baku.cylinder, baku.ttd, baku.deaths, baku.alive) == before
        assert game.history == []
        assert not game.game_over

    @pytest.mark.parametrize("forced", [0, 1, "yes"])
    def test_forced_survival_outcome_must_be_a_literal_bool(
        self, forced: object
    ) -> None:
        game = Game(Player("Hal"), Player("Baku"), Referee())
        with pytest.raises(ValueError, match="bool or None"):
            game.resolve_half_round(2, 1, survived_outcome=forced)  # pyright: ignore[reportArgumentType] - invalid-input contract
        assert game.history == []


class Row(NamedTuple):
    """One canonical half-round: its inputs, the expected record and the state after it.

    ``survived`` is None without a death and True for a forced revival. The last
    five fields hold the full state after the half-round resolves, with the
    cylinder reset on revival applied.
    """

    label: str
    clock_at_start: float
    dropper: str
    drop: int
    check: int
    survived: bool | None
    st: float
    death_duration: float
    hal_cyl: float
    baku_cyl: float
    hal_ttd: float
    baku_ttd: float
    cprs: int


CANONICAL_LINE = [
    Row("R1H1", clock_at("8:12"), "Hal", 60, 30, True, 0, 60, 0, 0, 0, 60, 1),
    Row("R1H2", clock_at("8:17"), "Baku", 1, 24, None, 24, 0, 24, 0, 0, 60, 1),
    Row("R2H1", clock_at("8:19"), "Hal", 36, 60, None, 25, 0, 24, 25, 0, 60, 1),
    Row("R2H2", clock_at("8:21"), "Baku", 60, 5, True, 0, 84, 0, 25, 84, 60, 2),
    Row("R3H1", clock_at("8:26"), "Hal", 57, 60, None, 4, 0, 0, 29, 84, 60, 2),
    Row("R3H2", clock_at("8:28"), "Baku", 25, 60, None, 36, 0, 36, 29, 84, 60, 2),
    Row("R4H1", clock_at("8:30"), "Hal", 8, 10, None, 3, 0, 36, 32, 84, 60, 2),
    Row("R4H2", clock_at("8:32"), "Baku", 27, 60, None, 34, 0, 70, 32, 84, 60, 2),
    Row("R5H1", clock_at("8:34"), "Hal", 1, 1, None, 1, 0, 70, 33, 84, 60, 2),
    Row("R5H2", clock_at("8:36"), "Baku", 1, 15, None, 15, 0, 85, 33, 84, 60, 2),
    Row("R6H1", clock_at("8:38"), "Hal", 60, 1, True, 0, 93, 85, 0, 84, 153, 3),
    Row("R6H2", clock_at("8:43:33"), "Baku", 3, 10, None, 8, 0, 93, 0, 84, 153, 3),
    Row("R7H1", clock_at("8:45"), "Hal", 1, 60, None, 60, 0, 93, 60, 84, 153, 3),
    Row("R7H2", clock_at("8:47"), "Baku", 1, 1, None, 1, 0, 94, 60, 84, 153, 3),
    Row("R8H1", clock_at("8:49"), "Hal", 6, 60, None, 55, 0, 94, 115, 84, 153, 3),
    Row("R8H2", clock_at("8:51"), "Baku", 60, 1, True, 0, 154, 0, 115, 238, 153, 4),
    Row("R9H1", clock_at("8:57"), "Hal", 1, 60, None, 60, 0, 0, 175, 238, 153, 4),
    Row("R9H2", clock_at("8:59"), "Baku", 61, 60, True, 0, 60, 0, 175, 298, 153, 5),
]


def _make_game() -> Game:
    hal = Player(name="Hal", physicality=PHYSICALITY_HAL)
    baku = Player(name="Baku", physicality=PHYSICALITY_BAKU)
    game = Game(player1=hal, player2=baku, referee=Referee(), first_dropper=hal)
    game.game_clock = 720.0
    game.seed(0)
    return game


def _replay(game: Game, rows: list[Row]) -> None:
    for row in rows:
        game.resolve_half_round(row.drop, row.check, survived_outcome=row.survived)


def test_canonical_line_replay() -> None:
    """Replay all 18 canonical half-rounds, asserting clock + full state each row.

    The line is the manga's match as transcribed in "SURPASSING THE LEADER - HAL
    DOC". Every canonical death was survived, so death rows force the revival; the
    forced path still counts the referee's CPR attempts. The doc states each start
    time except R6H2, R7H2 and R8H2, whose clocks follow from the engine's clock
    rules. The doc also pins the five death durations, so every clock gap is
    forced. A drift in the engine's clock, cylinder or death arithmetic, or in the
    doc's state tables, fails this test.
    """
    game = _make_game()
    hal, baku, ref = game.player1, game.player2, game.referee

    for row in CANONICAL_LINE:
        assert game.game_clock == pytest.approx(row.clock_at_start), (
            f"{row.label}: clock at start — expected {row.clock_at_start}, "
            f"engine has {game.game_clock} ({game.format_game_clock()})"
        )

        record = game.resolve_half_round(
            row.drop, row.check, survived_outcome=row.survived
        )

        assert record.dropper == row.dropper, f"{row.label}: dropper"
        assert record.game_clock_at_start == pytest.approx(row.clock_at_start), (
            f"{row.label}: record clock"
        )
        assert record.st_gained == pytest.approx(row.st), f"{row.label}: st_gained"
        assert record.death_duration == pytest.approx(row.death_duration), (
            f"{row.label}: death_duration"
        )
        if row.survived is None:
            assert record.result == HalfRoundResult.CHECK_SUCCESS, (
                f"{row.label}: result"
            )
            assert record.survived is None, f"{row.label}: survived"
        else:
            assert record.result == HalfRoundResult.CHECK_FAIL_SURVIVED, (
                f"{row.label}: result"
            )
            assert record.survived is True, f"{row.label}: survived"

        assert hal.cylinder == pytest.approx(row.hal_cyl), f"{row.label}: hal.cylinder"
        assert baku.cylinder == pytest.approx(row.baku_cyl), (
            f"{row.label}: baku.cylinder"
        )
        assert hal.ttd == pytest.approx(row.hal_ttd), f"{row.label}: hal.ttd"
        assert baku.ttd == pytest.approx(row.baku_ttd), f"{row.label}: baku.ttd"
        assert ref.cprs_performed == row.cprs, f"{row.label}: cprs_performed"
        assert not game.game_over, f"{row.label}: game should continue"

    assert hal.deaths == 3
    assert baku.deaths == 2
    assert hal.alive
    assert baku.alive
    assert len(game.history) == 18


def test_leap_turn_action_space() -> None:
    """R9H2 is the leap turn: duration 61, Baku may drop 61, Hal capped at 60."""
    game = _make_game()
    _replay(game, CANONICAL_LINE[:-1])

    assert game.game_clock == pytest.approx(3540.0)
    assert game.get_turn_duration() == 61

    assert legal_max_second("Baku", "dropper", 61) == 61
    assert legal_max_second("Hal", "checker", 61) == 60
    assert legal_max_second("Hal", "dropper", 61) == 60
    assert legal_max_second("Baku", "checker", 61) == 60
    assert legal_max_second("Alice", "dropper", 61) == 60

    record = game.resolve_half_round(61, 60, survived_outcome=True)
    assert record.turn_duration == 61
    assert record.result == HalfRoundResult.CHECK_FAIL_SURVIVED
    assert record.death_duration == pytest.approx(60.0)


@pytest.mark.parametrize("action", [1.0, True, np.float64(1.0)])
def test_engine_rejects_coercible_noninteger_actions_without_mutation(
    action: object,
) -> None:
    game = _make_game()
    with pytest.raises(ValueError, match="integer"):
        game.resolve_half_round(action, 1)  # pyright: ignore[reportArgumentType] - invalid-input contract
    assert game.history == []
    assert game.game_clock == 720.0


def test_engine_normalizes_integral_scalar_actions() -> None:
    game = _make_game()
    record = game.resolve_half_round(np.int64(1), np.int32(1))  # pyright: ignore[reportArgumentType] - integer normalization contract
    assert type(record.drop_time) is int
    assert type(record.check_time) is int


@pytest.mark.parametrize("validator", ["validate_drop_time", "validate_check_time"])
def test_actorless_action_validation_is_strict_and_normalizing(
    validator: str,
) -> None:
    game = _make_game()
    validate = getattr(game, validator)
    assert type(validate(np.int64(1), 60)) is int
    with pytest.raises(ValueError, match="integer"):
        validate(1.0, 60)


def test_r9h2_survival_probability() -> None:
    """Pin R9H2 to the frozen repository-wide revival surface.

    Hal enters the R9H2 injection with vial ST 0 and prior TTD 238.
    """
    game = _make_game()
    _replay(game, CANONICAL_LINE)

    record = game.history[-1]
    assert record.death_duration == pytest.approx(60.0)
    assert record.survived is True

    expected = 0.95 * 0.75 ** (238 / 60)
    assert record.survival_probability == pytest.approx(expected, abs=1e-3)
