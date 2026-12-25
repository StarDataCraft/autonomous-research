#!/bin/bash
# Fetch the exact public snapshots used. Run from code/. Needs git and ~3 GB disk.
set -e
D=../data; mkdir -p $D/setmm/snap $D/mathlib/w $D/pk
[ -d $D/setmm/repo ] || git clone -q --filter=blob:none --no-checkout --single-branch https://github.com/metamath/set.mm $D/setmm/repo
while read y c _; do [ -s $D/setmm/snap/set_$y.mm ] || git -C $D/setmm/repo show $c:set.mm > $D/setmm/snap/set_$y.mm; done < snapshots_setmm.txt
[ -d $D/mathlib/shallow ] || { git init -q $D/mathlib/shallow; git -C $D/mathlib/shallow remote add origin https://github.com/leanprover-community/mathlib4; }
while read d c _; do [ -d $D/mathlib/w/$d/Mathlib ] || { mkdir -p $D/mathlib/w/$d; git -C $D/mathlib/shallow fetch -q --depth 1 origin $c; git -C $D/mathlib/shallow archive $c Mathlib | tar x -C $D/mathlib/w/$d; }; done < snapshots_mathlib.txt
