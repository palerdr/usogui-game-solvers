----------------------------- MODULE Retrograde -----------------------------
EXTENDS Naturals, Sequences, FiniteSets

CONSTANT N

Nodes == 1..N
Kinds == {"none", "cut", "touch"}

VARIABLES kind, label, depth, queue, undecided, current, todo
vars == <<kind, label, depth, queue, undecided, current, todo>>

Succ(p) == {q \in Nodes : kind[p, q] # "none"}
Pred(q) == {p \in Nodes : kind[p, q] # "none"}
Good(p, q, l) == (l = "win") = (kind[p, q] = "cut")

RECURSIVE SeqOf(_)
SeqOf(S) ==
    IF S = {} THEN <<>>
    ELSE LET x == CHOOSE x \in S : \A y \in S : x <= y
         IN <<x>> \o SeqOf(S \ {x})

Layer(dec, k) ==
    [p \in Nodes |->
        IF dec[p][1] # "none" THEN dec[p]
        ELSE IF \E q \in Succ(p) : dec[q][1] # "none" /\ Good(p, q, dec[q][1]) /\ dec[q][2] = k - 1
             THEN <<"win", k>>
        ELSE IF \A q \in Succ(p) : dec[q][1] # "none" /\ ~Good(p, q, dec[q][1])
             THEN <<"loss", k>>
        ELSE <<"none", 0>>]

RECURSIVE After(_)
After(k) == IF k = 0 THEN Layer([p \in Nodes |-> <<"none", 0>>], 0) ELSE Layer(After(k - 1), k)

Reference == After(N)

Init ==
    /\ kind \in [Nodes \X Nodes -> Kinds]
    /\ label = [p \in Nodes |-> IF Succ(p) = {} THEN "loss" ELSE "none"]
    /\ depth = [p \in Nodes |-> 0]
    /\ queue = SeqOf({p \in Nodes : Succ(p) = {}})
    /\ undecided = [p \in Nodes |-> Cardinality(Succ(p))]
    /\ current = 0
    /\ todo = {}

Pop ==
    /\ current = 0
    /\ queue # <<>>
    /\ current' = Head(queue)
    /\ queue' = Tail(queue)
    /\ todo' = Pred(Head(queue))
    /\ UNCHANGED <<kind, label, depth, undecided>>

Settle(p, l) ==
    /\ label' = [label EXCEPT ![p] = l]
    /\ depth' = [depth EXCEPT ![p] = depth[current] + 1]
    /\ queue' = Append(queue, p)

Visit(p) ==
    /\ current # 0
    /\ p \in todo
    /\ todo' = todo \ {p}
    /\ IF label[p] # "none"
       THEN UNCHANGED <<label, depth, queue, undecided>>
       ELSE IF Good(p, current, label[current])
       THEN Settle(p, "win") /\ UNCHANGED undecided
       ELSE /\ undecided' = [undecided EXCEPT ![p] = @ - 1]
            /\ IF undecided[p] = 1
               THEN Settle(p, "loss")
               ELSE UNCHANGED <<label, depth, queue>>
    /\ UNCHANGED <<kind, current>>

Finish ==
    /\ current # 0
    /\ todo = {}
    /\ current' = 0
    /\ UNCHANGED <<kind, label, depth, queue, undecided, todo>>

Done == current = 0 /\ queue = <<>> /\ UNCHANGED vars

Next == Pop \/ (\E p \in Nodes : Visit(p)) \/ Finish \/ Done

Spec == Init /\ [][Next]_vars

QueueInDepthOrder ==
    /\ \A i, j \in 1..Len(queue) : i < j => depth[queue[i]] <= depth[queue[j]]
    /\ current # 0 => \A i \in 1..Len(queue) :
        depth[current] <= depth[queue[i]] /\ depth[queue[i]] <= depth[current] + 1

LabelsMatchTheReference ==
    (current = 0 /\ queue = <<>>) =>
        \A p \in Nodes :
            /\ label[p] = Reference[p][1]
            /\ label[p] # "none" => depth[p] = Reference[p][2]

LabelledOnce ==
    [][\A p \in Nodes : label[p] # "none" => label'[p] = label[p] /\ depth'[p] = depth[p]]_vars
=============================================================================
