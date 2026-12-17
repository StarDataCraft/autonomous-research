# Reproduce the pass study

The pipeline runs on CPU in a checkout of this repository. Keep the cache outside Git. Use the [previous environment and cache instructions](../residual/README.md#reproduction), including the pinned organizer checkout, tokenizer, normalization and output projection files, compiled lexical module, previous split manifests and residual fit/dev/audit state cache. The source manifests and activation hashes are strict. The new downloads are public byte ranges and require roughly 0.5 GB additional space. We used Python 3.12, torch 2.14.1+cpu with BF16 support, NumPy 2.3.5, safetensors 0.8.0 and tokenizers 0.23.3. Numerical ties can vary between systems.

Run from this directory. Training regenerates the model files and local reports. The commands use no hosted model or paid evaluator. The last browser check needs Playwright and Chromium at `/usr/bin/chromium`.

```bash
export PYTHONPATH="$PWD/..:$PWD/../loop_probe:$PWD/../residual:$UPSTREAM:$UPSTREAM/final-evals:$PYTHONPATH"
python -B data.py "$CACHE"
python -B distill.py "$CACHE" fit
python -B distill.py "$CACHE" audit
python -B specificity.py "$CACHE"
python -B trajectory.py "$CACHE"
python -B crossfit.py "$CACHE"
python -B retrieve_test.py "$CACHE"
python -B validate.py "$CACHE"
python -B bravo_fetch.py "$CACHE"
python -B bravo_score.py "$CACHE" val
python -B bravo_score.py "$CACHE" test
python -B dashboard.py
python -B test_report.py
```

## Use the trained readout

With a single 2,304-dimensional incoming last-token state `h` at visit 12, 24 or 36 and its matching frozen final-normalized tensor `z`, run the following in this directory. The output is a corrected vector for the frozen model head. The supervised map from the earlier study has a different basis, training objective and API. No final state, target text or other activation is an inference input.

```python
from safetensors.torch import load_file
from lens import adapt

weights = load_file('tuned.safetensors')
corrected = adapt(h, z, weights, 12)
```

## Independent bank of 768 original pairs

The [question file](../loop_probe/controls/questions.jsonl) contains 1,536 prompts with opaque IDs. The [capture script](bank_capture.py) checks the exact file digest, tokenizer, positions and IDs. The default offline check needs just the local tokenizer, PyTorch and safetensors. The separate [fixture test](test_capture.py) uses the organizer's pinned NNsight 0.8.4, Transformers 5.24.0 and matching torchvision. It creates a small random 24-layer Inkling text model with the original three passes. It compares two synthetic traces with PyTorch pre-hooks, then tests interruption, export and refusal of reordered chunks. No scores on the original pairs are produced by these checks.

```bash
python -B bank_capture.py --tokenizer "$CACHE/tokenizer.json"
python -B test_capture.py "$CACHE"
```

Only for an authorized free NDIF session with Inkling 2 Mini available, the separate optional command below runs remote inference on the authored inputs. It sends 16 prompts per request, saves ten state vectors per prompt, checks completed chunks and resumes in the same directory. Use a new directory if the model changes. Remote execution and compatibility have not been verified. No leaderboard submission is performed. Keep any credentials outside the repository.

```bash
python -B bank_capture.py --remote "$CACHE/authored"
python -B bank_score.py "$CACHE/authored" "$CACHE/authored-results.json"
```

Before interpreting any live scores, verify deployment revision and input/output alignment on known controls. Preserve the original 91-pair analysis separately. If pursuing a competition entry, follow the current organizer requirements for live practice, custom smoke tests, weight hosting and team registration. No trained map in this directory is packaged as an official submission.

## Score validation

[Independent bank protocol](BANK.md) · [Synthetic tests](bank_checks.txt)

Run `python -B test_bank_score.py` to check all ten positions, group bootstrap estimates and input rejection without any live model call. The joint scorer requires all ten complete exports and writes only a new output file. It verifies input metadata, ID coverage, question and weight digests and checks paired assignment against the original one-visit scorer. It cannot certify remote provenance.
