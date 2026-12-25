# The textbook formula is wrong, and the proof shows where and why

**English** · [中文](README.zh.md) · [Red-ink proof, PDF](proof/proof-zh.pdf) · [Tracked changes for Word](proof/proof-zh.docx)

**[Play it now: can you catch the textbook’s mistakes?](https://stardatacraft.github.io/autonomous-research/redpen/#en)**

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
