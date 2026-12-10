"""Array form of the D_K game tree, organized by public transcript.

A public node is an ordered transcript of misses. It stores the bead pairs
(x0, x1) that are still alive there: every announcement so far was legal for
its actor and missed. Layer d holds the decision nodes of turn d // 2 + 1;
P0 acts on even layers and P1 on odd layers.

A slot is a (public node, own beads) pair for one player. The actor's slots
are its information sets. Each full-tree decision node is one alive pair.
"""

from dataclasses import dataclass

import numpy as np

HANDS = 10
MIN_TOTAL = 2
MAX_TOTAL = 2 * HANDS
TOTALS = MAX_TOTAL - MIN_TOTAL + 1


@dataclass(frozen=True, slots=True)
class Layer:
    """One decision layer of the public tree.

    parent and total map each public node to its parent public node (-1 at the
    root) and to the announcement that led to it (0 at the root). pair_node,
    pair_hand and pair_slot map each alive pair to its public node, to (x0, x1)
    and to the slot of each player. slot_node, slot_hand and slot_parent map
    each slot to its public node, to its own beads and to the same player's
    slot one layer up. child_slot maps (actor slot, action) to the actor's slot
    one layer down, or -1.
    """

    actor: int
    turn: int
    parent: np.ndarray
    total: np.ndarray
    pair_node: np.ndarray
    pair_hand: tuple[np.ndarray, np.ndarray]
    pair_slot: tuple[np.ndarray, np.ndarray]
    slot_node: tuple[np.ndarray, np.ndarray]
    slot_hand: tuple[np.ndarray, np.ndarray]
    slot_parent: tuple[np.ndarray, np.ndarray]
    child_slot: np.ndarray

    @property
    def nodes(self) -> int:
        return len(self.parent)

    @property
    def pairs(self) -> int:
        return len(self.pair_node)


def _slots(pair_node: np.ndarray, hand: np.ndarray):
    key = pair_node.astype(np.int64) * HANDS + (hand - 1)
    uniq, inverse = np.unique(key, return_inverse=True)
    return (uniq // HANDS).astype(np.int32), (uniq % HANDS + 1).astype(np.int8), inverse.astype(np.int32), uniq


def _layer(actor, turn, parent, total, pair_node, x0, x1, prev_keys, prev_parent_of_node):
    hands = (x0, x1)
    slot_node, slot_hand, pair_slot, keys = [], [], [], []
    for q in (0, 1):
        n, h, inv, k = _slots(pair_node, hands[q])
        slot_node.append(n), slot_hand.append(h), pair_slot.append(inv), keys.append(k)
    slot_parent = []
    for q in (0, 1):
        if prev_keys is None:
            slot_parent.append(np.full(len(slot_node[q]), -1, dtype=np.int32))
        else:
            up = prev_parent_of_node[slot_node[q]].astype(np.int64) * HANDS + (slot_hand[q] - 1)
            slot_parent.append(np.searchsorted(prev_keys[q], up).astype(np.int32))
    layer = Layer(
        actor=actor,
        turn=turn,
        parent=parent,
        total=total,
        pair_node=pair_node,
        pair_hand=(x0, x1),
        pair_slot=(pair_slot[0], pair_slot[1]),
        slot_node=(slot_node[0], slot_node[1]),
        slot_hand=(slot_hand[0], slot_hand[1]),
        slot_parent=(slot_parent[0], slot_parent[1]),
        child_slot=np.full((len(slot_node[actor]), HANDS), -1, dtype=np.int32),
    )
    return layer, keys


def build_public_tree(horizon: int) -> list[Layer]:
    """Return the 2 * horizon decision layers of D_horizon."""
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}")
    grid = np.arange(1, HANDS + 1, dtype=np.int8)
    x0 = np.repeat(grid, HANDS)
    x1 = np.tile(grid, HANDS)
    layer, keys = _layer(
        0, 1, np.array([-1], np.int32), np.array([0], np.int8),
        np.zeros(HANDS * HANDS, np.int32), x0, x1, None, None,
    )
    layers = [layer]
    for d in range(1, 2 * horizon):
        prev = layers[-1]
        p = prev.actor
        own = prev.pair_hand[p].astype(np.int16)
        announced_by_pair_action = own[:, None] + np.arange(1, HANDS + 1, dtype=np.int16)[None, :]
        hit = (prev.pair_hand[0] + prev.pair_hand[1]).astype(np.int16)
        miss = announced_by_pair_action != hit[:, None]
        rows, acts = np.nonzero(miss)
        g_child = announced_by_pair_action[rows, acts]
        node_key = prev.pair_node[rows].astype(np.int64) * TOTALS + (g_child - MIN_TOTAL)
        uniq, child_node = np.unique(node_key, return_inverse=True)
        parent = (uniq // TOTALS).astype(np.int32)
        total = (uniq % TOTALS + MIN_TOTAL).astype(np.int8)
        layer, new_keys = _layer(
            1 - p, d // 2 + 1, parent, total, child_node.astype(np.int32),
            prev.pair_hand[0][rows], prev.pair_hand[1][rows], keys, parent,
        )
        k = layer.slot_parent[p]
        a = layer.total[layer.slot_node[p]].astype(np.int16) - layer.slot_hand[p] - 1
        prev.child_slot[k, a] = np.arange(len(k), dtype=np.int32)
        layers.append(layer)
        keys = new_keys
    return layers


@dataclass(frozen=True, slots=True)
class Sizes:
    nodes: int
    hit_leaves: int
    draw_leaves: int
    public_nodes: int
    information_sets: tuple[int, int]
    sequences: tuple[int, int]


def sizes(layers: list[Layer]) -> Sizes:
    """Count the full extensive-form tree that the layers represent."""
    decisions = sum(layer.pairs for layer in layers)
    draws = layers[-1].pairs * (HANDS - 1)
    bead_choice = 1
    infosets = [bead_choice, bead_choice]
    for layer in layers:
        infosets[layer.actor] += len(layer.slot_node[layer.actor])
    sequences = tuple(1 + HANDS + HANDS * (n - 1) for n in infosets)
    return Sizes(
        nodes=1 + HANDS + 2 * decisions + draws,
        hit_leaves=decisions,
        draw_leaves=draws,
        public_nodes=sum(layer.nodes for layer in layers),
        information_sets=(infosets[0], infosets[1]),
        sequences=sequences,
    )
