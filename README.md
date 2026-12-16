# Autonomous Research · StarDataCraft

A collection of working tools and reproducible experiments for applied machine learning.

**[Download both offline apps and examples (.zip)](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/validation-tools.zip)** · [SHA-256](downloads/SHA256SUMS)

Extract the archive, then open either HTML file. The two example CSVs use different datasets. For individual HTML links below, save the file locally if your browser displays source text.

## Competitions

[Looped Lens Challenge · Phase 2](competitions/looped-lens/) · [Hugging Face leaderboard](https://huggingface.co/spaces/NDIF/looped-lens-challenge)

**Offline research · No official submission.** On 288 public auxiliary questions, Agreement passed 38 with its original visits and 52 with the starter visits. The plain starter passed 54. [Explore the paired results offline](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/report.html) · [Reproduce the experiment](competitions/looped-lens/REPLAY.md)

## SplitCheck · Audit your validation folds

**[Download SplitCheck](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/splitcheck/index.html)** · [Example CSV](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/splitcheck/example.csv) · [Results](splitcheck/)

Do the same devices, users or experimental settings appear on both sides of a validation split? Import just the fold and group columns. Inspect overlap and export a new partition that holds whole groups together. The offline tool removed all overlap on the supplied group keys in [nine test partitions](splitcheck/evaluation.csv).

**[Run the complete regression workflow](WORKFLOW.md)** · SplitCheck → [retrain in Python](nested.py) → Foldwise 2. A [browser integration test](integration.txt) checks the exports, changes held-out labels and verifies all four error scores independently.

## Foldwise 2 · Offline regression lab

**[Download Foldwise](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blend/index.html)** · [Sample CSV](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blend/sample.csv) · [Methods and source](blend/)

Open the downloaded HTML file in a browser. Try the built-in example or import two sets of out-of-fold predictions. Compare their errors, inspect how the blend weights change across folds and export a JSON report or predictions CSV. Your data stays on your device.

### What changes when test groups are new?

Import the [five-column example](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blend/study/yacht.csv) to score weights learned inside each outer training split. The app should show 308 predictions and RMSE 1.0651.

In a [four-dataset study](blend/study/), learning weights improved red-wine RMSE by 1.37% over the stronger individual model. A simple average came within 0.00005 RMSE. On Airfoil, holding out whole test settings increased the tree model’s error by about 62% compared with a random row split.

[Study design](blend/study/DESIGN.md) · [Per-seed measurements](blend/study/scores.csv) · [Paired resampling](blend/study/wine-results.txt)

### Did blending improve the predictions?

On 442 observations from the scikit-learn diabetes dataset, the first split suggested a slight improvement over Ridge. When we trained the blend weights inside each outer training split, Ridge won on all three seeds.

| Model | Mean RMSE across three seeds ↓ |
| --- | ---: |
| Ridge | **54.984** |
| Nested blend | 55.205 |
| Equal blend | 55.370 |
| Extra Trees | 57.894 |

[Reproduce the experiment](blend/experiment.py) · [Per-seed results](blend/results.txt) · [Calculation and browser checks](blend/checks.txt)

## AI Governance Lab · When a keyword is just part of a word

A rule matching “SLA” inside “translation” can produce a misleading risk label. [The proposed change](https://github.com/StarDataCraft/ai-governance-lab/pull/3) uses word boundaries and explicit variants. All 41 tests passed locally. The [coverage audit](https://github.com/StarDataCraft/ai-governance-lab/blob/6e4e9c5f9877d0b5cb16c23cbb48d59322b4e270/docs/evidence.md) also found that 23 of 25 archived descriptions still lacked a direct category match.

## Autonomous Research Mini-Pipeline · Streamlit

A 20-minute research sprint assistant. Start with a hypothesis, condense the literature, challenge your assumptions and design a minimal experiment. Use the conclusion template to record what you learned.

### Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
