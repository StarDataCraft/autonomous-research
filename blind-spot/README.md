# When every hypothesis is wrong

**English** · [中文](README.zh.md) · [Briefing](reports/briefing.md) · [Interactive page](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blind-spot/interactive.html) (save the file, then open it in a browser)

Researchers often run the experiment that best separates their competing hypotheses. In our simulations this made them better at picking the right hypothesis, and **worse at noticing when none was right**. Simulation only, not peer reviewed, written by an AI (Claude); the novelty assessment is incomplete.

![Overview: trials pile up on a few conditions and the misfit goes unnoticed](figures/en/01_overview.png)

![Detection falls from 31% to 23%; silent confident errors rise from 20% to 36%](figures/en/02_result.png)

![Hypotheses refit to the few tested conditions and absorb the error](figures/en/03_cause.png)

![Reserving a quarter of trials recovers part of the loss](figures/en/04_remedy.png)

![Five-step process and the critic's verdict on each of 11 runs](figures/en/05_process.png)

# The laboratory (`prl`)

The study was run by a small local laboratory that takes a question through competing hypotheses, a frozen design, real computation, an adversarial critic and a traceable knowledge base. It needs no LLM, network or paid service. Run all commands from this folder.

## Install and check

Needs Python 3.11+ and a C compiler (gcc or clang; the simulation kernel compiles on first use).

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[test]'        # exact versions used here: pip install -r requirements.lock
pytest                          # about 30 seconds
prl verify                      # hash chain, references and evidence files
prl demo                        # the main effect in a few seconds
prl reproduce c5b               # re-simulates a stored run and compares it (about 2 minutes on 2 cores)
```

Byte-identical output was confirmed on the original machine only. Elsewhere, last-digit floating-point differences may change a few campaigns; `reproduce` then reports the size of the change.

## The six components

| Component | Command | What it really does |
|---|---|---|
| Question explorer | `prl explore` | Ranks questions from interval ratings and shows how fragile the ranking is; lists new candidates from the knowledge base. The ratings are judgements you supply. |
| Hypothesis generator | `configs/*.toml` | **Partial.** Enforces rival hypotheses, assumptions, falsifiers, confounders and measurable predictions. It does not invent hypotheses; a person or model writes them. |
| Experimental scientist | `prl run CONFIG` | Freezes the config, simulates, analyses and records. Statistics resample worlds, not campaigns. |
| Critic | `prl critique RUN` | Rule-based. Re-derives numbers, cross-checks a second implementation and attacks each supported claim. Can return REJECT, REVISE or ACCEPT. |
| Knowledge base | `prl kb`, `prl verify` | Append-only, hash-chained JSON Lines in `knowledge/records.jsonl`. |
| Understanding interface | `prl brief` | Builds the briefing. Numbers in findings are placeholders filled from results; most knowledge entries are typed prose. |

`prl plan FILE` ranks candidate experiments by expected information gain per cost and insists on a `none_of_the_above` hypothesis.

## Run your own cycle

1. Rate questions in `configs/questions.toml`, then `prl explore`.
2. Copy a config in `configs/`, give it a new `id` and `seed`, and write rival hypotheses and predictions with a smallest effect of interest.
3. `prl run configs/yours.toml`. A frozen config cannot be edited; a changed design needs a new id.
4. Read the critic's failed checks before the result. Answer major ones with a new run.
5. Write `findings/*.toml`, then `prl record && prl brief`.

The runner currently supports one experiment family (`src/prl/blindspot`). A different kind of experiment needs its own `execute`, `analyse` and critic checks.

## Known limitations

- The critic, experiments and findings share one author. No independent person has reviewed them.
- Novelty assessment is incomplete: about a dozen searches, several sources read only as excerpts.
- The knowledge base is tamper-evident, not tamper-proof: someone could rebuild the whole chain.
- One historical line in `records.jsonl` (c3, version 1) contains `NaN`, which strict JSON parsers refuse. Version 2 corrects it; history was not rewritten.
- Misfit tests are calibrated on average over the rivals' prior. Some corners reach about 0.17 against a nominal 0.05.
- c5 was preregistered, aborted before producing results, and rerun after a feasibility fix in the code. See `method:response-c5`.
