# Autonomous Research · StarDataCraft

A collection of working tools and reproducible experiments for applied machine learning.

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

## Autonomous Research Mini-Pipeline · Streamlit

A 20-minute research sprint assistant. Start with a hypothesis, condense the literature, challenge your assumptions and design a minimal experiment. Use the conclusion template to record what you learned.

### Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
