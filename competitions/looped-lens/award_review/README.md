# How far is the public podium?

**Snapshot taken 2026-12-16 at 12:30 UTC.** The [Phase 2 public board](https://huggingface.co/spaces/NDIF/looped-lens-challenge) contained 69 ranked teams and 521 nonbaseline submissions. [The rules](https://ndif.us/looped-lens-challenge/#phase-2) distinguish final placement prizes, public leadership and scientific contribution. Third on this snapshot is a moving public reference. No entry in this project has an official score.

## Equal-weight score arithmetic

| Public reference | A | B | C | D | E | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Starter | 21.4% | 78% | 25% | 67% | 2% | 38.68% |
| Third | 96% | 92% | 35% | 95% | 2% | 64.00% |
| Second | 94.4% | 88% | 52% | 94% | 2% | 66.08% |
| First | 94.8% | 90% | 64% | 93% | 2% | 68.76% |

Of the 25.32 percentage points separating the starter and third, A contributes 14.92, D contributes 5.60, B contributes 2.80 and C contributes 2.00. E contributes zero to that contrast. A and D account for 81.0% of that particular gap. The first team's 29-point lead over third on C adds 5.80 points to the mean, more than the net 4.76-point difference. Dataset letters do not reveal task identities. Recalculate these contrasts using our own first authorized result before choosing what to optimize.

[Machine-readable snapshot](standings.json) · [Official scoring description](https://github.com/ndif-team/looped-lens-challenge#scoring)

## Does changing the schedule close the gap?

We held the released Lexical Lens fixed and compared four schedules on already examined public examples. Each policy is defined in advance for every question. For computational reuse we memoize a single visit's prediction. Each policy reads only its fixed visit list. No adaptive selection from the combined predictions occurs. The public teams' lens implementations are outside this comparison.

| Schedule source | Visits | Passed / 323 | Passed / 288 | Total / 611 |
|---|---:|---:|---:|---:|
| Released kit | 10 | 62 | 60 | 122 |
| Public first | 10 | 57 | 61 | 118 |
| Public second | 10 | 52 | 61 | 113 |
| Public third | 7 | 45 | 61 | 106 |

The released visits had the highest pooled count. The 288-question set improved by one for each alternative. The third schedule changes the number of visits as well as their locations. These local exact-match totals cannot estimate the five-dataset score or identify the best schedule for another algorithm. All four policies used the same vocabulary processing and cached states. The packaged model and schedule have not changed.

## Reproduce

From the challenge project directory, follow the [replay instructions](../REPLAY.md) and the [rank trace instructions](../NUMERIC.md#reproduce) first. Then run the following. The local script checks the released module hash, per-row activation digest and earlier family counts before producing [the comparison](replay.json). The live query will change as teams submit.

```sh
python -B award_review/snapshot.py
python -B award_review/schedule_replay.py "$CACHE" "$ENTRY" "$UPSTREAM"
cat "$CACHE/award_study.json"
```

## Research decision

For ranking, establish an official baseline when eligible and compare a general vocabulary readout with a visit-specific translator trained on disjoint task families. Evaluate the partner-pair and per-line objectives separately. For scientific assessment, freeze the early-versus-late prediction before evaluating the [768 newly generated control pairs](../loop_probe/controls/pairs.csv). Test a nonlinear readout and a different word order to distinguish a change in linear accessibility from a loss of information. Keep the two-choice diagnostic separate from independent top-one recovery.
