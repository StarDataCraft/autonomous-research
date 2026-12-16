# Loop Probe · Intermediate arithmetic in Inkling 2 Mini

**[Download the offline kit](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/loop_probe/loop-probe.zip)** · [SHA-256](SHA256SUMS) · [中文交互报告](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/loop_probe/report.html) · [Control pairs](controls/pairs.csv) · [Weights](probes.safetensors)

Extract the ZIP and open `report.html`. The chart compares loop passes and the question browser reveals the intermediate values of 768 original pairs. Both run offline without Python. The model results use 91 separate pairs drawn from cached public activations. The new 768 pairs have verified arithmetic and no model predictions yet.

## What the decoder can distinguish

Consider `(20 + 10) + 16` and `20 + (10 + 16)` from the new bank. Both finish at 46. The first step produces 30 or 26. A predictor using only the final answer cannot decide which is which.

The [protocol](PLAN.md) fixes the experiment. Each of ten linear probes reads only the incoming hidden vector at one visit and position. The probe has 117,555 parameters including its intercept. Its 51 outputs are decimal values seen in training. They are ridge scores, not probabilities or vocabulary token IDs. This is a research diagnostic. A competition entry must return model token IDs and work on unfamiliar tasks.

**The development-selected probe at visit 47 correctly assigned 63 of 91 pairs (69.2%).** The 95% interval from resampling 49 distinct final-answer groups was 57.6–79.5%. Assignment gives the evaluator two possible intermediate values and asks which mapping has the higher summed score. The model receives neither option. A predictor returning the same scores for both questions earns half credit. Two harder measurements show the gap to unconstrained decoding.

- On 36 of 91 pairs, both members individually scored their own value above the partner's value.
- On 5 of 91 pairs, both members independently ranked the correct value first among all 51. On all 915 test questions, the selected probe ranked 205 first and 454 in the top five.

| Physical layer | First pass | Second pass | Third pass |
|---|---:|---:|---:|
| 9 | 79/91 | 76/91 | 61/91 |
| 13 | 65/91 | 66/91 | 51/91 |
| 17 | 73/91 | 67/91 | 63/91 |
| Mean assignment | 79.5% | 76.6% | 64.1% |

The third pass fell 15.4 percentage points relative to the first on aligned layers (grouped 95% interval −23.1 to −8.3). Visit 9 had the highest observed assignment rate, 86.8%, a post-hoc finding. The choice fixed before evaluation remains visit 47. Later states may preserve the information in a form that is harder for these linear probes to read.

At visit 47, the model head restricted to the same 51 labels assigned 54/91 correctly. The probe's paired advantage of 9.9 points has a 95% interval of −1.1 to +20.6 points. This sample does not establish superiority over that head. Shuffling training labels within templates gave 45/91. An additive position and template control tied all 91 pairs. Of the 91 pairs, only 17 shared a broad wording style (15 assigned correctly). Addition and multiplication preserve the operators (40/63 correct). The other 28 use a subtraction identity that changes an operator (23/28 correct). Surface cues and learned arithmetic shortcuts remain possible. These measurements cannot establish the model's causal reasoning path.

## Use the weights

Tested with Python 3.12, PyTorch 2.14.1 CPU and safetensors 0.8.0. Save a floating-point vector of width 2304 or a batch under the key `h` in a local safetensors file. Use the layer input for the last token, with zero-based visit numbering. A visit is the physical layer plus 0, 12 or 24 in the recurrent core. Visit 47 is the late comparison outside the core.

```bash
python -B verify_pairs.py
python -B test_kit.py
python -B decode.py states.safetensors --visit 47 --k 5
```

`verify_pairs.py` uses the standard library. `test_kit.py` checks the release with synthetic fixtures. The last command requires your own activation file. The ten available visits are 9, 13, 17, 21, 25, 29, 33, 37, 41 and 47. Do not use a different model's hidden states.

## New control bank

[The CSV](controls/pairs.csv) supplies expressions and labels. [The JSONL](controls/questions.jsonl) is shuffled by opaque ID and contains only model inputs and reading positions. Each pair uses three distinct operands in identical order, two distinct intermediate values and one final value. None of these three values appears as a literal operand. The generator excludes displayed operand triples seen in the source and previous benchmark prompts. Each identity has 256 pairs. In half the left intermediate is larger. Addition and multiplication change only grouping. Subtraction changes grouping and the second operator. Measure these conditions separately.

For scoring, supply one safetensors file per visit. Each key must be an exact ID from the JSONL, with one 2304-dimensional state. Run `python -B score_bank.py my-states.safetensors --visit 47`. Pair IDs map to the first 20 hexadecimal characters of SHA-256 over `pair_id/left` or `pair_id/right` in UTF-8. The scorer joins predictions only after inference. The official loader accepted all prompts in a local tokenizer check. Synthetic perfect, swapped, tied and missing-ID cases exercise the scoring path.

## Reproduction and provenance

[Partition audit](partition.json) · [Activation checksums](activation_audit.json) · [Development selection](selection.json) · [All results](results.json) · [Reload checks](checks.txt) · [Browser tests](browser_checks.txt)

The research scripts are in [the project folder](https://github.com/StarDataCraft/autonomous-research/tree/main/competitions/looped-lens/loop_probe). We used the MIT-marked arithmetic training inputs from [garipovroma's restart families](https://huggingface.co/datasets/garipovroma/inkling2-mini-restart-families/tree/69c148e5ad5e31bc893daece23d7c5854c812370/train), [CHARLIE activations](https://huggingface.co/datasets/garipovroma/inkling2-mini-activations-charlie/tree/86a74bb019393b599e67a9c1073593d0447a0eee) and the matching [Thinking Machines checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195). Thanks to both providers. The release contains fitted probes and original controls. Source activation tensors and model weights stay outside the repository.

All 5,029 public inputs were distinct from the 1,723 earlier benchmark inputs. We used 3,540 to fit, 333 to choose regularization and a visit, and 915 to test. The remaining 241 shared an ordered operand triple with a primary test pair and were excluded. The six evaluation structures and their templates never occurred in training or development. We retain public training rows with positive upstream selection flags, so generalization beyond this distribution is unknown.

In a fresh research checkout, follow [the parent replay instructions](../REPLAY.md) and [earlier benchmark steps](../NUMERIC.md#reproduce) to restore the cache and official checkout first. Use NumPy 2.3.5 and tokenizers 0.23.3 in addition to the packages above. Allow about 1.6 GB of additional space. Run from this directory. Store local cache files outside Git. Retraining rewrites the local model and reports. Numerical differences across BLAS backends are possible.

```bash
python -B collect.py "$CACHE"
python -B partitions.py "$CACHE"
python -B prepare.py "$CACHE"
python -B train.py "$CACHE"
python -B evaluate.py "$CACHE"
python -B create_pairs.py "$CACHE"
python -B check.py "$CACHE" "$UPSTREAM"
python -B render.py
python -B check_report.py
```

The optional browser check uses Python Playwright and Chromium at `/usr/bin/chromium`. All scores are offline diagnostic results. No NDIF submission or leaderboard result is implied.
