# Lexical Lens · Offline kit

Use Python 3.10 or later. Extract the ZIP and run these commands from the extracted folder. The demo needs no packages, accounts or model weights.

```sh
python -B demo.py
python -B demo.py 152792 0 4311 159524 151683 2494 198 4603 22 153350 1650 1662 3904 3357 1638
```

The first command illustrates punctuation removal and variant merging on synthetic scores. The second takes your own ranked IDs, highest first, from a single Inkling 2 Mini vocabulary readout. Supply more than ten to refill empty slots. The demo returns at most ten. It does not run a model.

## Running the actual callback

The entry folder holds a generated module and a manifest for the [official runner](https://github.com/ndif-team/looped-lens-challenge/tree/59aa1a3038aea47f30c37bd6b146395f754531c6). From that trusted checkout with its locked environment and your NDIF access configured, run the public practice command only.

```sh
LENS_EVAL_JUDGE=string-match .venv/bin/python submit.py --local --submission /absolute/path/to/entry
```

The runner still uses NDIF for inference. This kit was tested by offline replay and the organizer's loader. Live execution remains unverified. No submission is made by the demo or by this practice command.

## What is in the module?

The module contains a compressed vector of integer vocabulary classes. The builder derives it from the [Inkling 2 Mini tokenizer by Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195), licensed under Apache 2.0. See Apache-2.0.txt. We transformed token strings into classes by trimming, case folding and filtering. The table contains no prompts, answers, user data or learned parameters. The demo's example IDs are for this vocabulary only.

[Source, protocol, results and rebuild instructions](https://github.com/StarDataCraft/autonomous-research/tree/main/competitions/looped-lens). The two evaluation sets have different compositions. Compare each candidate only with its matched plain baseline. Results are public auxiliary benchmarks, with no official score.
