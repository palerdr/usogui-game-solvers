# Pure Dotty solver

**Mechanical authority:** [`RULES.md`](RULES.md)
**Target:** complete solution of `D_K`, beginning with `K = 1`

## Claim

For a fixed `K`, solve the complete two-player zero-sum extensive-form game over
strategic hidden bead choices and all legal Dotty histories. Do not assign
Baku-like or Suteguma-like personalities: optimal behavior is the equilibrium
behavioral strategy at each information set.

## Primary solver

Generate the extensive form and solve its sequence-form primal and dual linear
programs. Sequence form preserves information sets and perfect recall without
enumerating complete contingent normal-form strategies.

Required engine boundary:

```text
initial_state(K)
current_actor(state)
legal_actions(state)
apply(state, action)
information_state(state, player)
terminal_returns(state)
```

The solver may optimize representation but may not reproduce or alter rules.

### Linear programs

`solve.py` builds both programs from the payoff matrix `A` and the flow
constraints `E x = e` of P0 and `F y = f` of P1. `A` holds P0's payoff by
(P0 sequence, P1 sequence).

```text
P0 primal:  max u_0  s.t.  F^T u - A^T x <= 0,  E x = e,  x >= 0,  u free
P1 dual:    min w_0  s.t.  A y - E^T w <= 0,  F y = f,  y >= 0,  w free
```

`abstraction.py` writes the guarantee LP of either player in one form:

```text
min w_0  s.t.  G r - H^T w <= 0,  own flow on r
```

`r` is the player's realization plan. `G` holds the opponent's payoff by
(opponent sequence, own sequence). `H` is the opponent's flow matrix. The
optimal `w_0` is the opponent's best-response value. P0's value is `w_0` when
P1 is the player and `-w_0` when P0 is the player.

## Certification

For every solved profile, independently compute exact information-set-consistent
best responses and the saddle gap:

```text
max_response_value_against_P1 - min_response_value_against_P0
```

A profile is certified when:

- sequence-flow, probability, and legality residuals pass;
- primal and dual values agree;
- the independently computed saddle gap is at most `1e-6`.

`engine_certificate.py` computes each best response by a walk of the rules
engine. It groups histories by public transcript. The value of a group to the
responder is a vector over the responder's own bead counts. Each entry is the
sum, over the opponent hands still alive, of opponent reach times payoff. The
responder's information set is (own beads, transcript), so the maximum per
bead count is a best response.

“Exact” means complete traversal of the frozen model with this numerical
certificate. Literal rational arithmetic is optional because rational game data
guarantees that a rational equilibrium exists.

## Independent reference

Implement alternating exact-traversal CFR+ after the LP solver. CFR+ must
converge toward the LP value and declining exploitability on `D_1` and `D_2`.
Finite CFR+ output is approximate and must never be labeled exact without the
same best-response certificate.

MCCFR, neural policies, and state abstraction are out of scope until complete
tree measurements show they are necessary.

## Choosing one optimal behavior

Zero-sum games can have many equilibrium strategies. A linear program normally
returns an arbitrary sparse vertex, so two correct solvers may produce visibly
different policies with the same value and exploitability.

Use this two-stage selection:

1. Solve for the equilibrium value `v` and each player's complete set of
   security-optimal realization plans.
2. Within that optimal set, choose the realization plan with maximum dilated
   entropy, subject to retaining value `v` within the certification tolerance.

In behavioral terms, entropy at information set `I` is:

```text
H(I) = -sum_a sigma(a | I) * log(sigma(a | I))
```

Dilated entropy weights this by the player's probability of reaching `I` and
expresses the result in sequence-form realization variables. It selects the
most spread-out strategy among strategies that remain fully optimal. It does
not trade away game value, model mistakes, or claim to imitate a character.

Convert the selected realization plan `r` back to behavior by:

```text
sigma(a | I) = r(sequence_to_I_then_a) / r(sequence_to_I)
```

Maximum entropy does not determine actions at zero-reach information sets. For
an arena policy that must act everywhere, solve a documented perturbed game with
a small minimum probability on every legal action, then decrease the perturbation
and verify that values and on-path behavior stabilize.

Publish both the raw equilibrium certificate and the selected representative.
The entropy-selected policy is a reproducible convention, not a stronger
equilibrium claim.

## Scaling order

Solve and certify in order:

```text
D_1 -> D_2 -> D_3
```

A deepest all-miss branch multiplies by `9 * 9 = 81` per turn for each hidden
bead pair. Measure tree nodes, information sets, sequences, matrix nonzeros,
memory, and solve time at every rung before adding compression or Rust.
