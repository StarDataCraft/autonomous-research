# The textbook formula is wrong, and the proof shows where and why

**English** · [中文](README.zh.md) · [Red-ink proof, PDF](proof/proof-zh.pdf) · [Tracked changes for Word](proof/proof-zh.docx)

**[Play it now: can you catch the textbook’s mistakes?](https://stardatacraft.github.io/autonomous-research/redpen/#en)**

**[Check your own draft in the browser](https://stardatacraft.github.io/autonomous-research/redpen/check/#en)**

[![The red-pen game](figures/play_en.png)](https://stardatacraft.github.io/autonomous-research/redpen/#en)

Problems in a manuscript are best shown on the page: strike out what is wrong, write in what is right, and put the reason beside it.

![Proof page from a diffusion chapter: the square root in the covariance is struck out, the product limit changes from T to t, and the margin cites the derivation](figures/01_diffusion.png)

This page is from a public Chinese tutorial on diffusion models. It prints the covariance as √(1−ᾱₜ)·I. Composing the one-step formula printed just above gives (1−ᾱₜ)·I. The square root is the standard deviation, not the variance.

In the VAE chapter the headings of the encoder and decoder sections are swapped. Across three chapters the proof marks 22 places: 20 corrections and 2 questions for the author. The proofs are in Chinese, the language of the manuscript.

## Use

1. **Read** the [red-ink proof](proof/proof-zh.pdf). It holds only the pages with changes.
2. **Decide** in Microsoft Word with the [tracked changes](proof/proof-zh.docx). Each comment gives a reason and its evidence.
3. **Collect** with `sps proof --read returned.docx --by "Name"`. Decisions are stored under the editor's name; the author's file is never altered.

The same tool checks code, terms and figures, manages a Chinese-to-Japanese edition, and exports Word, LaTeX and PDF. The sample [Japanese text](proof/japanese-draft.pdf) is an unapproved draft.

## How far to trust it

Formula errors come from derivation scripts you can re-run. Wording corrections were proposed by an AI (Claude); **no expert has reviewed them**. The tracked-changes file has not been tested in Microsoft Word itself. See the [evaluation, including false alarms](docs/EVALUATION.md) and the [limitations](docs/LIMITATIONS_AND_ROADMAP.md).

[Install](docs/INSTALL.md) · [User guide](docs/USER_GUIDE.md) · Code: MIT. Sample texts: third-party works under Apache-2.0, see [NOTICE](NOTICE).

## Browser edition

[The upload page](https://stardatacraft.github.io/autonomous-research/redpen/check/#en) runs the rule-based checks on a Word, PDF, Markdown, LaTeX, text or notebook file inside the reader's browser (Python through Pyodide). The page has no server side and its security policy blocks requests to other sites.

- It returns the corrected source for text formats (only the changes the author accepted), the original Word file with comments, or a list of notes.
- It calls no AI model. It does not judge facts, argument or style, and it does not translate.
- It reads code but never runs it. Formulas in PDF files are not checked, and scans need text recognition first.
- It misses errors and raises false alarms. The commented Word file was validated with python-docx and LibreOffice, not with Microsoft Word.

`src/sps/web.py` holds the browser code. `python make_web.py <site>` rebuilds `check/engine/sps.zip` and `terms.json`. The third-party runtime files (`engine/pyodide*`, `sympy.zip`, `lib/`) are stored only on the `gh-pages` branch, under `redpen/check/`; `play/check/THIRD-PARTY.txt` lists their versions and licences.
