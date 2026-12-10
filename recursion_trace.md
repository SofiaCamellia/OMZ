# Worked recursion trace for `111?111`

This trace applies the joint count-span recurrence in Section 2.2 to a seven-node grid with one missing value.

## Grid and state

The seven depths are 0, 10, 20, 30, 40, 50, and 60 m. A `1` marks a node below the threshold. A `0` marks a node at or above the threshold. The fourth node is unknown, so `?` allows either state. A maximal low run qualifies when it contains at least `k = 3` nodes. A qualifying run of `r` nodes spans `r - 1` grid steps. Each step is 10 m.

After reading the first `i` nodes, `W_i(r,c)` stores a bitset of attainable closed-run spans. The index `r` is the length of the current open run in nodes. The index `c` is the number of closed qualifying runs. A set bit at position `s` means that those closed runs can have a combined span of `s` grid steps. An open run contributes to the count and span when it closes and meets the minimum length.

- On `1`, extend the open run and carry the bitset to `W_(i+1)(r+1,c)`.
- On `0`, reset the open length to zero. If `r >= k`, increment `c` and shift the bitset left by `r - 1`. Otherwise, keep `c` and the bitset as they are.
- At `?`, apply both transitions. When transitions reach the same `(r,c)`, merge their bitsets with bitwise OR.

## Trace

Each table entry lists the set-bit positions in the single active bitset for that branch. Before the unknown node, both branches share the same prefix. Together the two columns give all nonempty bitsets at each step.

| Step `i` | Input | `? = 0` branch | `? = 1` branch |
| --- | --- | --- | --- |
| 0 | Initial state | `W_0(0,0) = {0}` | `W_0(0,0) = {0}` |
| 1 | `1` at 0 m | `W_1(1,0) = {0}` | `W_1(1,0) = {0}` |
| 2 | `1` at 10 m | `W_2(2,0) = {0}` | `W_2(2,0) = {0}` |
| 3 | `1` at 20 m | `W_3(3,0) = {0}` | `W_3(3,0) = {0}` |
| 4 | `?` at 30 m | `W_4(0,1) = {2}` | `W_4(4,0) = {0}` |
| 5 | `1` at 40 m | `W_5(1,1) = {2}` | `W_5(5,0) = {0}` |
| 6 | `1` at 50 m | `W_6(2,1) = {2}` | `W_6(6,0) = {0}` |
| 7 | `1` at 60 m | `W_7(3,1) = {2}` | `W_7(7,0) = {0}` |
| 8 | Closing `0` sentinel | `W_8(0,2) = {4}` | `W_8(0,1) = {6}` |

At step 4, an input of `0` closes the three-node run from 0 to 20 m. The bitset `0b1` shifts left by two positions to `0b100`, recording a closed span of two steps. An input of `1` extends the open run to four nodes and leaves the closed-span bitset unchanged.

After 60 m, the algorithm applies a zero sentinel to close the last open run. The sentinel is a computational step outside the seven-node grid. The two final states give the exact set `T_joint = {(1,6), (2,4)}` of `(K,s)` pairs. In metres, the possible results are one run spanning 60 m (`1111111`) and two runs spanning 40 m in total (`1110111`).

## Prediction-set verdict

The complete predicted sequence `1111100` gives the singleton prediction set `C = {(1,4)}` in grid-step units. Its single run has five nodes and spans 40 m. Grid geometry permits this pair. The observed low nodes at 50 and 60 m rule it out for the reference pattern `111?111`.

| Reference representation | Candidate pairs `(K,s)` | Verdict for `C = {(1,4)}` |
| --- | --- | --- |
| Product of marginal sets | `(1,4), (1,6), (2,4), (2,6)` | Indeterminate |
| Product after global geometric filtering | `(1,4), (1,6), (2,4)` | Indeterminate |
| Exact joint set | `(1,6), (2,4)` | Certified exclusion |

Global geometry removes `(2,6)`. Two qualifying runs with total span `s` occupy `s + 2` low nodes and need a separating node. The seven-node grid therefore permits at most four span steps when `K = 2`. The exact joint set also removes `(1,4)` because of the observed node states. Every compatible reference outcome then lies outside `C`.

Run `python -B example.py` from the repository root to check the three candidate sets and their verdicts. See [example.py](example.py) for the executable example and [omz.py](omz.py) for `joint_kh` and `kh_candidates`.
