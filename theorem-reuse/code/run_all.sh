#!/bin/bash
# Full pipeline, about 20 minutes on 2 cores / 8 GB. Run from code/ after get_data.sh. Steps run one at a time to stay within memory.
set -e
for y in $(seq 2016 2026); do python3 mmparse.py ../data/setmm/snap/set_$y.mm ../data/pk/$y.pkl; done
python3 build.py                                    # cohorts: features at birth, outcomes 3 years on
python3 e1_e2.py        > ../results/e1_e2.log      # retrospective null; prospective AUC and slopes
python3 e3_e5.py        > ../results/e3_e4.log      # forward-chained prediction, scaling, subsets
python3 a1_a5_e5.py     > ../results/a1_a5_e5.log   # transitive reach, celebrated theorems, hindsight
python3 a6_fragments.py > ../results/a6.log         # unnamed fragments, as written
python3 a6_fragments.py inline > ../results/a6b.log # unnamed fragments, new lemmas inlined
python3 mathlib.py      > ../results/e6_mathlib.log # Lean replication: extraction and AUC
python3 e6b.py          > ../results/e6b.log        # Lean replication: slopes, scaling, retrospective null
python3 diag.py         > ../results/diag.log       # range restriction
python3 ci_extra.py     > ../results/ci_extra.log   # bootstrap intervals, within-contributor
python3 verify.py       > ../results/verify.log     # independent checks
python3 vizdata.py            # points for the figures
python3 visuals.py            # figures, English and Chinese
python3 page.py               # interactive.html
