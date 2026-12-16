# Autonomous Research · StarDataCraft

A collection of working tools and reproducible experiments for applied machine learning.

## Foldwise · Offline regression lab

**[Download Foldwise](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blend/index.html)** · [Sample CSV](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blend/sample.csv) · [Methods and source](blend/)

Open the downloaded HTML file in a browser. Try the built-in example or import two sets of out-of-fold predictions. Compare their errors, inspect how the blend weights change across folds and export a JSON report. Your data stays on your device.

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
