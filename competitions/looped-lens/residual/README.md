# How much of a looped decoder's gain transfers to new words?

**[Download the interactive Chinese report](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/residual/report.html)** · [Trained translator](translator.safetensors) · [Offline CLI](inspect_states.py) · [Frozen experiment plan](PLAN.md) · [Checks](checks.txt)

Save the HTML file and open it locally. The four datasets, five merge comparisons and ten-visit probe chart work offline. [Chromium tests](browser_checks.txt) cover phone and desktop widths.

The rank-128 translator made familiar target words much easier to retrieve from Inkling 2 Mini. **The improvement did not carry over to unseen words in either transfer study.** Lexical Lens remains the release candidate. All numbers below come from public cached states. The private leaderboard and its LLM judge have not evaluated these models.

## 1. Fixed full-vocabulary readout

We fit ten independent encoders and one shared output basis to 7,942 examples from nine public families. Each encoder maps a single 2,304-dimensional state to 128 coefficients. Training regresses onto centered directions that increase the mean frozen-head logit of the target's exact token variants. The leading 128 directions retain 80.7% of centered target energy. This is supervised reduced-rank regression. We did not train against a model's final distribution.

Each call adds the predicted correction to the final-normalized input and ranks all 200,058 tokens with the frozen head. It sees only one visit, one position and no question text. Every method uses the same ten visits and lexical classes. The [568-item development set](dev.json) selected gain 180 from 30, 90 and 180. We then froze all settings. The [manifest](data.json) records exclusions and group counts. [Weights and hash](map.json) occupy 13.1 MB.

| Public evaluation | Metric, equal weight per family | Original | Translated | Difference in points, 95% interval |
|---|---|---:|---:|---:|
| [566 new prompts, 7 familiar families](audit_scores.json) | Target in a visit's top ten | 14.15% | 63.43% | +49.28 [46.30, 52.13] |
| [216 new prompts, 11 new families](transfer_scores.json) | Five-option plurality | 44.77% | 49.55% | +4.78 [−2.14, 11.70] |
| [323 historical prompts](lexical_scores.json) | Five-option plurality | 23.27% | 61.42% | +38.16 [32.84, 43.55] |
| [288 historical prompts](test_scores.json) | Five-option plurality | 25.54% | 56.64% | +31.11 [24.58, 37.89] |

The first set lacks distractors. Its metric is the fraction of ten visits that name the target. At least one visit hit on 442/566 questions versus 144/566. The other sets use the organizer's local string judge with one vote per visit and ties failing. The two historical sets had already been examined. Their combined pass count went from 122 to 350 out of 611. Do not use them to estimate future performance.

**Specificity.** In the 216-item transfer study, 32 questions improved and 11 regressed, taking the total from 88 to 109. One family, htl_bridge, contributed 17 net gains. Assigning each item all other readouts from its family outside its group yielded a +0.37 point change over 8,104 mismatches. Matching operation kind as well left 197 eligible items, with +6.26 points for correct assignments and +5.17 for unrelated readouts. The stricter control leaves little separation. Intervals resample groups 10,000 times within each fixed family. They do not measure variation over new families.

## 2. Target exposure and a second test

[Exposure analysis](strata.json) uses stripped, lowercased exact target text. The 216 items split into 114 seen and 102 unseen targets. The translator gained 24 passes on seen words and lost three on unseen words. This association can reflect task mix and word frequency.

We [fixed a new merge rule](MIX.md) and collected 190 further prompts spanning 20 families. Alternate original and corrected rankings, original first, skipping duplicate classes. This takes two output projections. All three methods saw exactly the same states.

| [Fresh comparison](merged.json) | Original | Translated | Merged |
|---|---:|---:|---:|
| Seen target | 27/71 | 43/71 | 41/71 |
| Unseen target | 43/119 | 39/119 | 41/119 |
| All | 70/190 | 82/190 | 82/190 |
| Nine additional families only | 23/86 | 27/86 | 30/86 |
| Mean of 20 families | 33.53% | 41.01% | 41.28% |

The merge gained 7.75 points over the original [2.48, 13.05] and 0.26 over translation [−3.22, 3.78]. It still lost two unseen-target cases against the original. Neither experimental method cleared its [promotion criteria](MIX.md). The 190 cases are now used. The next test needs independent prompts with whole target strings held out, and enough examples per family to compare seen and unseen words within a task.

## 3. What survives the recurrent passes?

[Same-answer arithmetic controls](../loop_probe/) keep the ordered operands and final answer fixed while changing the intermediate. The evaluator compares the two possible assignments of known intermediate values. We reused 91 pairs across 49 final-answer groups. This diagnostic follows an earlier analysis of these pairs.

We trained two networks per visit for each of three seeds. Each has 128 hidden units and predicts 51 decimal labels. They differ only in whether the hidden layer uses GELU or identity. Both use the same feature normalization and development-selected 32 epochs. The identity model is linear in the normalized features. The older ridge baseline uses different preprocessing and loss.

| [Paired assignment](comparison.json) | Pass 1 | Pass 2 | Pass 3 | Visit 47 | Both independently top one at 47 |
|---|---:|---:|---:|---:|---:|
| Ridge | 79.5% | 76.6% | 64.1% | 63/91 | 5/91 |
| [Identity](linear.safetensors) | 82.8% | 76.6% | 74.0% | 68/91 | 6/91 |
| [GELU](nonlinear.safetensors) | 79.5% | 75.5% | 72.9% | 70/91 | 3/91 |

Each recurrent pass averages three aligned visits. At pass three GELU gained 8.79 points versus ridge [−0.33, 18.18] and lost 1.10 against identity [−4.76, 2.78]. These data do not establish a benefit from nonlinearity or a causal loss of reasoning information. The 768 newly authored pairs still need independent inference.

**A different test using all vocabulary tokens.** In [an exploratory follow-up](pair_tokens.json), both correct intermediate tokens appeared in the same visit's top ten for 459 of 910 pair-visit observations with translation. Swapping the targets still yielded 364 hits. The paired gap was 10.44 points [5.68, 15.07] after clustering by final answer. Only 34 cases contained both correct targets while excluding the partner's value from each list. Merging yielded 302 hits, 130 swapped hits and 96 exclusive hits. It preserved the original first choice, which never got both right. Translation alone got both first choices right 87 times. Coverage and selectivity can move in opposite directions. The 910 observations share questions and are not independent.

## Run locally

From this directory use Python 3.12, PyTorch 2.14.1 CPU, NumPy 2.3.5, tokenizers 0.23.3 and safetensors 0.8.0. Supply a safetensors file with key `h` of shape [2304] or [N,2304] containing incoming read-token states. The three diagnostics return decimal values. The two full-vocabulary modes return ordered token IDs and require the matching public head, normalizer and compiled lexical entry as described below.

```bash
python -B inspect_states.py states.safetensors --model linear --visit 33
python -B inspect_states.py states.safetensors --model nonlinear --visit 33
python -B inspect_states.py states.safetensors --model translator --visit 47 --cache "$CACHE"
python -B inspect_states.py states.safetensors --model merge --visit 47 --cache "$CACHE"
```

### Reproduction

Restore the pinned public [replay](../REPLAY.md), [numeric checks](../NUMERIC.md#reproduce) and [probe cache](../loop_probe/#reproduction-and-provenance) first. Use the lexical entry at `$CACHE/lexical-entry`. The scripts verify the lexical module, cached inputs and saved outputs by SHA-256. The source data are garipovroma's MIT-marked restart families and CHARLIE states with the matching Thinking Machines checkpoint. External caches, original head weights and prompt texts are excluded from this release. The translated and merged lenses are offline prototypes. Remote testing requires publishing and fetching weights through the approved mechanism.

```bash
export PYTHONPATH="$PWD/..:$PWD/../loop_probe:$UPSTREAM:$UPSTREAM/final-evals:$PYTHONPATH"
python -B collect_data.py "$CACHE"
python -B fit_mlp.py "$CACHE"
python -B fit_mlp.py "$CACHE" --linear
python -B compare.py "$CACHE"
python -B fit_map.py "$CACHE"
for split in dev audit transfer lexical test; do
  python -B retrieve.py "$CACHE" "$split"
  if [ "$split" != dev ]; then python -B score.py "$CACHE" "$split"; fi
done
python -B strata.py "$CACHE"
python -B reserve.py "$CACHE"
python -B test_merge.py "$CACHE"
python -B pair_tokens.py "$CACHE"
python -B validate.py "$CACHE"
python -B dashboard.py
python -B test_dashboard.py
```

Retraining overwrites local artifacts. Floating-point tie order and learned weights can vary by platform. The optional browser test uses Playwright with Chromium at `/usr/bin/chromium`. This pipeline performs no leaderboard submission.
