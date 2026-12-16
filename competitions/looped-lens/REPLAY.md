# Reproduce a practice replay without a remote inference job

This experiment runs the [organizers' string-match evaluator](https://github.com/ndif-team/looped-lens-challenge/blob/59aa1a3038aea47f30c37bd6b146395f754531c6/evaluator/evaluate.py) on readouts from public cached layer inputs. It tests readout methods on actual Inkling activations. It cannot certify NDIF execution or reproduce the leaderboard's LLM judge.

## Inputs

- [NDIF public practice set](https://huggingface.co/datasets/NDIF/looped-lens-challenge-test/tree/ee25afdf76b034b1cc51964ff6e5d6db29e3a7f8/practice). The organizers publish both the inputs and the answer file named `practice/private/questions.jsonl`. Only the scoring code reads the answer file.
- [garipovroma's CHARLIE release](https://huggingface.co/datasets/garipovroma/inkling2-mini-activations-charlie/tree/86a74bb019393b599e67a9c1073593d0447a0eee). We read the raw bf16 decoder inputs and validate final-state projections with its top IDs. All state tensors stay in the external cache.
- [Public restart families](https://huggingface.co/datasets/garipovroma/inkling2-mini-restart-families/tree/69c148e5ad5e31bc893daece23d7c5854c812370/eval) by garipovroma. We use the public, MIT-marked calendar and arithmetic templates, and two EntityQuestions families with Wikidata facts. See the [per-source license notes](https://huggingface.co/datasets/garipovroma/inkling2-mini-activations-charlie/blob/86a74bb019393b599e67a9c1073593d0447a0eee/LICENSE.md).
- [Thinking Machines Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195), Apache 2.0, at the revision used by CHARLIE. We download byte ranges for the final RMSNorm, output projection and final attention query, plus the tokenizer.

## Run

Use a separate cache outside the repository. Allow about 1.3 GB of space for the downloaded data, plus the Python environment. The scripts require HTTP byte-range support. Use a trusted copy of the challenge repository. We tested Python 3.12 on CPU with PyTorch 2.14.1+cpu, tokenizers 0.23.3, PyYAML and Pydantic 2. No nnsight server, API credential or judge purchase is needed for replay.

```bash
git clone https://github.com/ndif-team/looped-lens-challenge.git /tmp/ndif-runner
git -C /tmp/ndif-runner checkout 59aa1a3038aea47f30c37bd6b146395f754531c6
export UPSTREAM=/tmp/ndif-runner
export CACHE=/tmp/inkling-public
python fetch_public.py "$CACHE"
python replay.py "$CACHE" "$UPSTREAM"
python fetch_transfer.py "$CACHE"
python audit.py "$CACHE"
python transfer.py "$CACHE" "$UPSTREAM" val
python transfer.py "$CACHE" "$UPSTREAM" test
python matched.py "$CACHE" "$UPSTREAM"
python report.py
python smoke.py "$CACHE" "$UPSTREAM"
python extra_questions.py "$CACHE" "$CACHE/custom"
```

Compare the [audit checksums](audit.txt) first. Both transfer commands write summary JSON in this directory. Running validation first freezes the candidate selection. If upstream sources change or a cache is corrupt, use a fresh cache and investigate before interpreting scores. The local scripts never submit.

## Reconstruction checks

A block boundary adds its incoming state *after* the decoder call. The loop restarts at visits 18 and 30 with the pre-loop block stack. The cache stores incoming states, so we can reconstruct exactly which block indices to supply under these semantics. The test checks 16 boundary positions and equality of the three pre-loop inputs. No readout uses a state that the official callback would not receive. The cache does not provide an independent copy of the entire block stack to compare against.

The output matrix stores 201,024 rows. The model exports 200,058 vocabulary logits. An initial diagnostic that included padding reproduced only 11 of the 100 top-ten slots and was rejected. Applying the official vocabulary size restored agreement on all 100 as sets. Readout rankings use float32 accumulation with bf16 inputs and output rounding. The practice run also checks unrounded logits. Actual accelerator rounding can differ.

Question IDs, tokenization and exact input strings are checked. No exact input overlaps between the public practice, auxiliary validation and auxiliary test sets. Shared templates, entity facts and model-specific preselection can still bias estimates. Each auxiliary family uses the organizers' exact string judge with its own five choices. This experiment uses no remote judge and no hidden evaluation data.

## Remaining external checks

[Registration and access](https://ndif.us/looped-lens-challenge/) are separate from this experiment. Once authorized, use the official checkout and its locked environment for the practice run, with `LENS_EVAL_JUDGE=string-match`. Run the original smoke questions prepared above as well. The official local runner still requires NDIF inference. Verify the current rules, account admission and team name, and obtain approval for the entry and MIT publication terms before any actual submission.

## Reading the follow-up

[matched.py](matched.py) recomputes all four combinations and checks every overlapping count against the initial results. The matched study comes after the frozen test, so it is exploratory. [report.py](report.py) builds a self-contained HTML comparison from the aggregates alone. It needs only Python's standard library. The [six custom examples](extra_questions.py) were validated by the official input loader using a tokenizer adapter, including a deliberate mismatch as a negative control. See the [validation log](smoke.txt). No custom question has yet run through NDIF.

For the optional offline browser check, install Python Playwright and provide Chromium at `/usr/bin/chromium`. Run `python check_report.py` from this folder. The check exercises the split selector and verifies all displayed percentages at phone and desktop widths.

## Repeat the calibration and lexical studies

Run the earlier cache and audit steps first. Continue in the same folder, with the same `CACHE` and `UPSTREAM`. Keep the 128 reference items and both new evaluation sets outside the repository. NumPy 2.3.5 was used for stratified resampling. The kit ships with a ready-built entry. Building it again needs an empty destination.

```bash
python -B fetch_round2.py "$CACHE"
python -B round2.py "$CACHE" "$UPSTREAM" val
python -B round2.py "$CACHE" "$UPSTREAM" fresh
python -B uncertainty.py
python -B fetch_round3.py "$CACHE"
export ENTRY="$CACHE/lexical-entry"
python -B build_lexical.py "$CACHE" "$ENTRY"
python -B check_lexical.py "$CACHE" "$UPSTREAM" "$ENTRY"
python -B round3.py "$CACHE" "$UPSTREAM" "$ENTRY"
python -B round3.py "$CACHE" "$UPSTREAM" "$ENTRY" --unrounded
python -B dissect.py "$CACHE" "$UPSTREAM" "$ENTRY"
python -B verify_rounds.py "$CACHE"
```

The new studies use native CPU bfloat16 matrix multiplication, with the same vocabulary and normalizer as the initial replay. The original starter's four development counts and four earlier holdout counts reproduced. The sensitivity run casts the same bfloat16 operands to float32 and keeps logits in float32 for ranking. It does not change the tokenizer or the lens. GPU tie handling and the remote judge may differ.

The [builder](build_lexical.py) can also run independently. It needs Python and tokenizers, and downloads only the pinned tokenizer if absent. The integer table records a class identifier for each vocabulary ID and uses -1 for excluded tokens. The generated module decodes this fixed binary array with standard-library functions. It loads no remote code. Differences in Unicode versions or compression libraries may affect binary reproducibility. Compare the [class table digest](build-checks.txt) and [module digest](lexical-checks.txt).

To rebuild the release, supply the original Apache License 2.0 text. On Debian the command is `python -B package_kit.py "$ENTRY" /usr/share/common-licenses/Apache-2.0`. This writes the archive and checksum in the current project folder. The verifier checks that the archived metrics match the replay, so keep the original JSON if using a different numerical backend.
