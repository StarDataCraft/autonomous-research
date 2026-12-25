# Evaluation

Run on 25 December 2026. Reproduce with `evaluation/fetch.sh DIR` and `python evaluation/run.py DIR --code PYTHON`; raw results are in `evaluation/results.json`. All judgements below were made by programs or by Claude. **No human expert has reviewed any output.**

## Import and round trip

A separate scanner that shares no code with the importer supplied the reference counts.

| Text | Files identical | Formulas (precision / recall) |
|---|---|---|
| d2l-zh, Chinese Markdown | 135 of 136 | 1.000 / 1.000 of 4,148 |
| TensorFlow tutorials, Chinese notebooks | 5 of 5 | 1.000 / 1.000 of 21 |
| d2l-ja GAN chapter, Japanese Markdown | 1 of 1 | 1.000 / 1.000 of 33 |

Of the d2l-zh elements, all 1,068 headings, 2,641 listings, 183 figures, 799 cross-references and 442 labels survived, and 207 of 208 citations. **The d2l-zh figure is not a held-out result:** the first run gave 97 of 136, and the importer was corrected using those failures. Passages for other frameworks are set aside by design and excluded.

Round trip of 15 chapters: through DOCX, headings 110/110, display equations 46/46, listings 203/203, all formulas 340/340; through LaTeX the same except formulas 339/340. These files were written by pandoc. Two OpenIntro LaTeX exercise files import, but they use custom macros and contain almost nothing to count (one display equation in 368 lines, and it was lost). **Import of real-world LaTeX and author-made Word files is therefore largely untested.**

## Planted errors

| Error planted in unseen chapters | Found |
|---|---|
| Broken reference, wrong citation key, missing caption, unbalanced brace, Chinese text in formula, syntax error | 48 of 48 |
| Removed import | 5 of 8 |
| Skipped heading level | 7 of 8 |
| Term variant | 6 of 8 |
| English sentence left in text | 7 of 8 |

Several misses are plants with no visible effect: `torch` was not used in the pooling chapter checked, the term variants fell in code comments or similar, and the English sentence probably landed in a paragraph that already had an unrelated English passage. They are still counted as misses.

Twelve constructed formulas with one error each: 12 of 12 found, and none of the 12 correct twins was flagged. The first run found 10; two gaps were then fixed. The set was written by the tool's author, so it shows that the checks work, not how often they catch errors in the wild.

Damaged Japanese drafts: formula altered 14/15, number altered 9/10, simplified character 15/15, register 15/15, discouraged term 14/14, second half dropped 15/15.

## Errors in the real sample

The studio found these in published texts without being told where to look:

- **Diffusion chapter:** the covariance of q(x_t|x_0) is printed as √(1−ᾱ_t)·I. Composing the printed one-step kernel gives (1−ᾱ_t)·I, which agrees with eq. (8) of arXiv:2102.09672. ᾱ_t is also printed as a product up to T instead of t.
- **VAE chapter:** the headings for the encoder and decoder sections are swapped, and μ and σ are twice attributed to the decoder.
- **Softmax chapter:** argmax over the label y_j where the prediction ŷ_j is meant; W changes orientation between sections; H[P] and H(P) are mixed.
- An untranslated English sentence, a file name used as a caption, and three Chinese words for "sampling".

The encoder/decoder rule was written after Claude had read that chapter, so it shows that the rule works, not that it generalises. The variance and index checks are general.

## Code

40 listings in the two sample chapters with code: 3 reproduced the printed output (including the parameter counts 309,057 and 1,707,009), 17 ran with nothing to compare, 17 ran on synthetic images instead of MNIST, 1 printed a different model summary with the current library, 1 failed (`tensorflow_docs` is not installed), 1 fragment was not executed. The synthetic data mean that **no published loss or image quality was reproduced**. The PyTorch listings of the d2l-ja GAN chapter (10 of 10) ran with no substitution.

## False alarms

On 12 chapters not used to write the rules, findings of medium severity or higher: 72. Of these, 64 follow from importing single chapters without their images and neighbours (30 unresolved references, 17 missing files, 17 images without a licence record). They are true for this input but not defects of the book. Claude judged the other 8: 2 useful (an unsourced hardware comparison; a figure never referred to) and **6 false** (4 parallel sentences reported as repetition, 2 ordinary sentences reported as performance claims).

In the sample, 126 of 146 extracted claims are `requires_review`. The ledger organises that work; it does not do it.

## Acceptance criteria

All ten criteria of the brief are met. Limits: "document structure is preserved" rests on Markdown, notebooks and pandoc-written DOCX/LaTeX; the export was checked with python-docx, LibreOffice, LuaLaTeX and pypdf, **not with Microsoft Word**; the Japanese edition is an unapproved draft.
