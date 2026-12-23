# From an order score to a decision

[Paper](../artifacts/paper.pdf) · [Design](protocol.md) · [Scores and results](results/)

For a fixed candidate order, compare its score to all cyclic shifts. A circulation cannot affect those comparisons. A unit directed cycle running through the candidate in order makes its shifts the only maximizers. Theorem 1 gives both the exact oracle ceiling and the minimum squared cost of changing the winner within that orbit.

## Files

- [score_bank.py](code/score_bank.py) scores all six orders. Model files ending in dev, wiki and acl store the validation, test and short-paper panels. The short-paper identifiers refer to the short volume. Long-paper identifiers in the earlier experiments use a separate namespace.
- [bank_stats.py](code/bank_stats.py) reconstructs every threshold, energy split, event count and paired interval. [Summary](results/summary.csv) uses proportions. [Decisions](results/decisions.csv) gives one row per document, display and scoring convention. Full counts every token. Within omits only the first token of each sentence. Open interval endpoints may be infinite. The relative-order [penalty](results/kernel.csv) is learned on validation and subtracted from the intact score.
- [rows.py](code/rows.py) compares unmarked text and an explicit list. The mask acts on the row predicting the indicated token. [row_stats.py](code/row_stats.py) checks the matched unmarked rerun against the original data and reports agreement with native attention in [row-summary.csv](results/row-summary.csv).
- [cycles.py](code/cycles.py) verifies the cycle witness on all permutations through eight items, checks the optimality conditions for the squared costs and recomputes four-of-eight decisions. [Cycle results](results/cycle-summary.csv) compare restoring area to likelihood scores on four and five items, or replacing maximum completion by mean completion on four of eight items.

Both bank and order columns index ABC, ACB, BAC, BCA, CAB and CBA from zero. Each donor is a different article in the same panel. Identical model inputs are used for the cut and intact versions. The sweep includes the initially assigned display. The 516 displays come from 86 papers.

## Run

From this directory, use `make check` for an offline rebuild. For fresh inference, use `make replay TORCH=/path/to/python` after installing the [language dependencies](../language/requirements.txt). This overwrites the archived scores. Both model scripts also accept a local checkpoint directory via `--local`. Checkpoint revisions and corpus checksums are shared with the [language study](../language/).
