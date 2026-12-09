---------------------------- MODULE HandChopper ----------------------------
EXTENDS Naturals

VARIABLES hands, turn
vars == <<hands, turn>>

Players == {0, 1}
Sides == {1, 2}
Fresh == [count |-> 1, total |-> 5]

Live(h) == h.count < h.total
Lost(p) == \A s \in Sides : ~Live(hands[p][s])
Over == Lost(0) \/ Lost(1)
Wrap(n, t) == IF n % t = 0 THEN t ELSE n % t

Init ==
    /\ hands = [p \in Players |-> [s \in Sides |-> Fresh]]
    /\ turn = 0

Cut(s) ==
    /\ ~Over
    /\ Live(hands[turn][s])
    /\ hands' = [hands EXCEPT ![turn][s].total = @ - 1]
    /\ UNCHANGED turn

Touch(mine, theirs) ==
    LET me == hands[turn][mine]
        them == hands[1 - turn][theirs]
    IN /\ ~Over
       /\ Live(me)
       /\ Live(them)
       /\ hands' = [hands EXCEPT ![1 - turn][theirs].count = Wrap(@ + me.count, them.total)]
       /\ turn' = 1 - turn

Done == Over /\ UNCHANGED vars

Next ==
    \/ \E s \in Sides : Cut(s)
    \/ \E mine, theirs \in Sides : Touch(mine, theirs)
    \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ turn \in Players
    /\ \A p \in Players, s \in Sides :
        /\ 1 <= hands[p][s].count
        /\ hands[p][s].count <= hands[p][s].total
        /\ hands[p][s].total <= 5

OpponentAlive == ~Lost(1 - turn)

CutKeepsTurnTouchPassesIt ==
    [][\/ /\ turn' = turn
          /\ hands'[1 - turn] = hands[1 - turn]
       \/ /\ turn' = 1 - turn
          /\ hands'[turn] = hands[turn]]_vars

EndedStaysEnded == [][Over => UNCHANGED vars]_vars

DeadStaysDead ==
    [][\A p \in Players, s \in Sides : ~Live(hands[p][s]) => ~Live(hands'[p][s])]_vars

TotalsNeverGrow ==
    [][\A p \in Players, s \in Sides : hands'[p][s].total <= hands[p][s].total]_vars
=============================================================================
