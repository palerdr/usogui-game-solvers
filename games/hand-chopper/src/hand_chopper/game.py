"""Hand Chopper positions and legal moves, as RULES.md states them."""

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Hand:
    """One hand: `count` fingers point out of the `total` fingers it has.

    A live hand has 1 <= count < total <= 5, and the one dead hand is `DEAD`.
    Raises ValueError for any other pair.
    """

    count: int
    total: int

    def __post_init__(self) -> None:
        if (self.count, self.total) != (0, 0) and not 1 <= self.count < self.total <= 5:
            raise ValueError(f"no hand has {self.count} of {self.total} fingers out")

    @property
    def live(self) -> bool:
        """True when fewer than all fingers point out."""
        return self.count < self.total

    def cut(self) -> Hand:
        """This hand after its owner cuts off one finger: the count stays.

        Raises ValueError for a dead hand.
        """
        if not self.live:
            raise ValueError("a dead hand has no finger to cut")
        if self.count < self.total - 1:
            return Hand(self.count, self.total - 1)
        return DEAD

    def touched_by(self, other: Hand) -> Hand:
        """This hand after `other` touches it: the sum wraps at this hand's total.

        Raises ValueError when either hand is dead.
        """
        if not (self.live and other.live):
            raise ValueError("only a live hand touches, and only a live hand")
        count = (self.count + other.count) % self.total
        return Hand(count, self.total) if count else DEAD


DEAD = Hand(0, 0)
"""The one dead hand. A dead hand's finger total has no effect on play."""

type Hands = tuple[Hand, Hand]
"""One player's two hands, in either order. The rules do not tell left from right."""


@dataclass(frozen=True)
class Cut:
    """The mover cuts one finger off their own `hand`."""

    hand: Hand


@dataclass(frozen=True)
class Touch:
    """The mover touches the opponent's `target` with their own `hand`."""

    hand: Hand
    target: Hand


type Move = Cut | Touch


@dataclass(frozen=True)
class Position:
    """The hands of the player to move and the hands of the opponent.

    Each pair is stored sorted, so two positions that differ only in the order
    of a pair are equal. Raises ValueError when the opponent has no live hand.
    """

    mover: Hands
    opponent: Hands

    def __post_init__(self) -> None:
        object.__setattr__(self, "mover", _sorted(self.mover))
        object.__setattr__(self, "opponent", _sorted(self.opponent))
        if not any(hand.live for hand in self.opponent):
            raise ValueError(f"the opponent has no live hand: {self}")

    @property
    def lost(self) -> bool:
        """True when the mover has no live hand. The game is over."""
        return not _live(self.mover)

    def moves(self) -> list[tuple[Move, Position]]:
        """Each legal move with the position it leads to.

        A cut keeps the mover. A touch hands the move to the opponent. A lost
        position has no moves.
        """
        cuts: list[tuple[Move, Position]] = [
            (Cut(hand), Position(_replace(self.mover, hand, hand.cut()), self.opponent))
            for hand in _live(self.mover)
        ]
        touches: list[tuple[Move, Position]] = [
            (
                Touch(hand, target),
                Position(
                    _replace(self.opponent, target, target.touched_by(hand)),
                    self.mover,
                ),
            )
            for hand in _live(self.mover)
            for target in _live(self.opponent)
        ]
        return cuts + touches


def _live(hands: Hands) -> list[Hand]:
    return [hand for hand in dict.fromkeys(hands) if hand.live]


def _replace(hands: Hands, old: Hand, new: Hand) -> Hands:
    return (new, hands[1] if hands[0] == old else hands[0])


def _sorted(hands: Hands) -> Hands:
    first, second = hands
    return (first, second) if first <= second else (second, first)


START = Position((Hand(1, 5), Hand(1, 5)), (Hand(1, 5), Hand(1, 5)))
