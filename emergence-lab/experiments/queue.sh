#!/bin/sh
# Remaining jobs in order; safe to restart at any time (finished runs are skipped).
cd "$(dirname "$0")/.."
python3 experiments/run.py coop --seeds 8
[ -f results/transplant.json ] || python3 experiments/transplant.py
[ -f results/assay_ko.json ] || python3 experiments/assays.py main --fossil 0 --reps 4 --conds A_base,E_shifting,E_seasonal,D_coevolution,F_build,ALL --ko none,noise,memory,signal,kin,neighbor,food_sense,attack,build --out results/assay_ko.json
[ -f results/assay_coop.json ] || python3 experiments/assays.py coop --fossil 0 --reps 4 --conds b1_local,b2_local,b4_local,b8_local,b4_global,b8_global,cons2_local,cons4_local,cons8_local,cons8_global,free_local --ko none,share,kin
python3 experiments/run.py follow --seeds 8
[ -f results/assay_follow.json ] || python3 experiments/assays.py follow --reps 4
python3 experiments/run.py long --seeds 4
[ -f results/assay_long.json ] || python3 experiments/assays.py long --reps 8
python3 experiments/run.py memory --seeds 8
[ -f results/memory_test.json ] || python3 experiments/memory_test.py
python3 experiments/collapse.py
echo QUEUE_DONE
