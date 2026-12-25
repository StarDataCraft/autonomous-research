# Does compression foretell reuse?

**English** · [中文](README.zh.md) · [Paper](manuscript.md) · [Interactive page](https://stardatacraft.github.io/autonomous-research/shuffle/explore.html)

[![Film: The Shuffle](figures/en/film.png)](https://stardatacraft.github.io/autonomous-research/shuffle/#en)

**[Watch The Shuffle](https://stardatacraft.github.io/autonomous-research/shuffle/#en)** (1:32, sound on): the correlation is a pitch, so you can hear whether it changes. · **[Check your own data](shuffle-check/)**: one command tells you whether a correlation is real or built into the formula.

Recent work proposes scoring theorems by *compression*: a long proof behind a short statement. We tested whether that score tells you which theorems people will go on to use. **It does not, in either library we tested.**

![Scatter plot of 43,600 theorems: heavily cited tools on the left, celebrated theorems at the bottom right](figures/en/01_landscape.png)

The Prime Number Theorem is cited by no other proof in this library. A two-step rule for chaining implications is cited 15,366 times.

## The published correlation, shuffled

![Animation: citation counts are shuffled at random and the correlation stays near 0.77](figures/en/shuffle.gif)

A 2026 paper reports a correlation of 0.756 between compression and "utility" in Mathlib. Utility there means citations × proof length, so proof length is on both sides. Our version gives 0.774. Give every theorem a random other theorem's citations, and it is still 0.772.

![Compression and utility both contain proof length; real and shuffled data look nearly the same](figures/en/02_shared_factor.png)

## A fair test: measure at birth, then wait

![Timeline of the prospective design](figures/en/03_design.png)

![Share of theorems later reused, by compression quintile, in both libraries](figures/en/04_quintiles.png)

In set.mm, more compressed theorems were reused *less*. In Mathlib, compression made almost no difference.

## What does foretell reuse?

![Forward prediction accuracy by feature set](figures/en/06_prediction.png)

In set.mm: short, general statements with short proofs. We could not reproduce this accuracy in Mathlib.

![Birth-only prediction compared with counting early uses](figures/en/07_hindsight.png)

## How far to trust this

![Which findings are supported in which library](figures/en/10_verdict.png)

- Independent study, not peer reviewed. All evidence is observational.
- We did not rerun the published analysis on its own data or exact length measures.
- set.mm has few contributors (6–21 per yearly cohort). Mathlib reuse is counted from source text and misses some automated uses.
- Hypotheses were written down before results, but only locally. Several tests were added after the first results.
- We found no equivalent earlier test, after a limited literature search. This is not a claim of priority.

<details><summary><b>More figures</b></summary>

![AUC by birth cohort](figures/en/05_cohorts.png)
![Reuse against size for named lemmas and unnamed fragments](figures/en/08_scaling.png)
![Observed correlations against the shuffled null](figures/en/09_null.png)

</details>

## Files and reproduction

| Path | Content |
|---|---|
| [`manuscript.md`](manuscript.md) · [`manuscript.zh.md`](manuscript.zh.md) | Paper in English and Chinese |
| [`film/`](film/) · [`shuffle-check/`](shuffle-check/) | The film with its source; a checking tool for any CSV |
| [`notes/`](notes/) | Protocol, 12 candidate questions, literature map, notebook, critical review, next questions |
| [`code/`](code/) | All code; `snapshots_*.txt` list the exact source commits |
| [`results/`](results/) | Tables, logs and per-theorem data |

Python 3.13, about 8 GB of memory, git. The analysis takes about 20 minutes on two cores.

```sh
pip install -r requirements.txt
cd code
bash get_data.sh     # downloads into ../data
bash run_all.sh
```

Figures need the Noto Sans CJK SC font. A complete rerun reproduced all correlations, single-feature AUCs, slopes and exponents; boosted-tree AUCs moved by at most 0.004. Published tables show contributors as codes; rerunning the code rebuilds them from the public attributions.

Data: [metamath/set.mm](https://github.com/metamath/set.mm) and [leanprover-community/mathlib4](https://github.com/leanprover-community/mathlib4).
