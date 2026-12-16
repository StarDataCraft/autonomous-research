# Where does intermediate reasoning go?

### Task-dependent changes in decodability across three passes of Inkling 2 Mini

**Working paper · StarDataCraft · Public activation replay**
[Download Loop Pass Lab](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/passes/loop-pass-lab.zip) · [CLI instructions](QUICKSTART.md) · [Download the Chinese interactive report](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/passes/report.html) · [Methods and reproduction](REPRODUCE.md) · [Tuned maps](tuned.safetensors) · [Numerical checks](checks.txt) · [Integrity manifest](SHA256SUMS)

**Abstract.** An earlier arithmetic probe became less accurate as a recurrent decoder repeated the same layers. We asked whether the pattern extends to other tasks. On 2,175 previously unscored public inputs, we compared three passes at aligned layers. With the frozen vocabulary head, relative target preference rose by 6.51 percentage points on factual bridges and 5.41 points on multilingual prompts. Arithmetic changed by 0.59 points, with the interval spanning zero. An exploratory cross-fitted ridge probe declined on a smaller arithmetic subset but improved on factual prompts. We also trained three low-rank maps to predict the model's final next-token distribution. These maps improved final-distribution fidelity while reducing intermediate-or-answer retrieval. On a separate factual benchmark, preserving the original lexical rankings beat a previously trained supervised translator by 60 questions out of 321. These findings support task-specific tests of decodability. They do not establish that the network discarded information or used an intermediate causally.

## 1. Question and design

The [earlier 91-pair study](../loop_probe/) matched operand order and final answer while varying arithmetic grouping. A ridge decoder's two-way assignment fell from 79.5% to 64.1% over three passes. [Changing decoder training](../residual/) reduced the decline. Neither study measured how accessible factual and multilingual targets were across passes.

We fixed an [analysis plan](PLAN.md) and compared the same physical layers at visits (9, 13, 17), (21, 25, 29) and (33, 37, 41). A visit is the input to a decoder layer at the last prompt token. Each policy sees only the state of that visit. The native mixture additionally uses the saved block states available there, with the model's final attention query and RMS normalization. We verified the loop resets and matched the first example's batched mixture against a separate scalar implementation.

The new [sample](data.json) contains the public MIT-marked training partitions of 17 auxiliary families. We used those partitions for evaluation, excluding earlier input strings and groups. Some validation or test examples from these families were seen in previous projects. Layer maps used only earlier fitting and development pools. No model labels from the new partitions were used to fit those maps. The later cross-fitting experiment is explicitly separate.

## 2. Pass trajectories

For each target, score its highest-logit exact token after lowercasing and stripping spaces. Compare its score to each other distinct representable target in its family, awarding half credit for a tie. Average over distractors, then the three aligned layers, then examples within a family, finally families equally. A random ordering has expectation 50%. This diagnostic restricts candidates during analysis. It does not measure open-vocabulary success.

Of 753 distinct target strings, 126 have no exact single token. The trajectory analysis retained 1,960 representable rows, then set aside eight multilingual rows whose target equaled the final string. The six equal-string reference families include source-defined targets and do not guarantee that the model would emit the word.

| Frozen head, raw state | Rows | First | Second | Third | Third minus first, points [95% interval] |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 443 | 53.32% | 51.87% | 53.91% | +0.59 [−1.86, 3.01] |
| Factual bridge | 821 | 57.63% | 60.81% | 64.14% | +6.51 [4.85, 8.16] |
| Multilingual | 217 | 62.40% | 64.62% | 67.81% | +5.41 [2.70, 8.08] |
| Equal-string reference | 471 | 55.60% | 57.60% | 61.47% | +5.88 [3.78, 7.94] |

[Full results](trajectory.json) include native mixing and per-family scores. After resampling by target string, the factual interval was [+3.61, +9.07] points and the multilingual interval [+2.11, +8.80]. Native mixing yielded changes of +0.07 points for arithmetic, +4.28 for factual prompts and +3.46 for multilingual prompts. Thus the observed direction on factual and multilingual items also appeared with the model's block mixer.

### Holding final answers fixed

Within a family and question kind, consider all pairs with identical final strings and different targets. Compare the summed target scores for the correct assignment to the sum after swapping targets. Average pairs inside a kind-and-answer group first, then groups within families. Resample final answers within families so that overlapping pairs are not independent replicates.

| Domain | Groups | Overlapping pairs | Pass 1 | Pass 3 | Change, points [95% interval] |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 70 | 181 | 50.33% | 51.83% | +1.50 [−5.95, 8.83] |
| Factual bridges | 35 | 1,008 | 62.31% | 71.53% | +9.22 [1.84, 17.08] |

Only five factual families supplied pairs. One has just four groups. There were no eligible multilingual pairs. Matching the final answer removes a final-answer-only shortcut, while entity identity, prompt wording and operand changes remain. A positive score could reflect retrieval of a lexical association.

### Does the readout matter?

After seeing the trajectories we ran an [exploratory five-fold comparison](crossfit.json). Within each family we retained classes with at least five distinct subject, source-item or prompt groups, assigned whole groups to folds by target, and fit a separate ridge probe per visit using training-only centering. Rank both the original head and ridge on exactly the same examples and classes. Each row is scored out of fold.

| Domain | Rows | Frozen head, first → third | Ridge, first → third | Difference in changes, points [95% interval] |
|---|---:|---:|---:|---:|
| Arithmetic | 151 | 47.65 → 47.82% | 64.23 → 58.11% | −6.29 [−13.27, 0.50] |
| Facts | 467 | 50.79 → 63.16% | 63.86 → 73.71% | −2.52 [−15.43, 10.80] |
| Multilingual | 16 | 56.25 → 72.92% | 84.38 → 97.92% | −3.13 [−23.96, 17.71] |
| Reference | 126 | 51.44 → 60.69% | 75.49 → 83.94% | −0.80 [−10.90, 9.87] |

The ridge arithmetic change was −6.12 points [−10.50, −1.80]. The factual change was +9.85 [+3.37, +16.94]. **Every between-method change interval included zero.** This limits claims about the role of the decoder. The multilingual subset has only three labels in one family. Intervals condition on the fitted folds.

## 3. Final-token fidelity versus target retrieval

Following the idea of [Belrose et al., *Eliciting Latent Predictions from Transformers with the Tuned Lens*](https://arxiv.org/abs/2303.08112), we built a low-rank adaptation at visits 12, 24 and 36. We centered unit-normalized input features, projected final-minus-current normalized head inputs onto 64 principal directions, and initialized an affine map by ridge regression. We then optimized the encoder and bias with Adam against the final soft-capped distribution using forward KL over all 200,058 real tokens. The final state is a training target only. During fitting we cached frozen-head logits and accumulated the low-rank correction in float32. Evaluation reapplies the saved map before the bfloat16 head.

The [selection record](selection.json) covers 768 public fitting and 192 development examples. The shared development choice was epoch four. These 768 fitting prompts have no connection to the separately authored 768 arithmetic pairs. The final-head replay matched the cached top choice on 192 of 192 separate audit examples, with 1,888 of 1,920 top-ten tokens in common.

| [Audit fidelity](fidelity.json) | Mean KL in nats ↓ | Top-one agreement across 576 visits |
|---|---:|---:|
| Untranslated | 18.043 | 1 |
| Rank-64 ridge initialization | 2.024 | 437 |
| After full KL refinement | 1.479 | 467 |

**A formatting shortcut explains much of the agreement.** For 111 of 192 prompts, the model's favorite next token was the thinking-block marker. A [diagnostic null](specificity.json) predicting the most common fitting-set continuation per last prompt token matched 147/192, or 441/576 when repeated across visits. This null uses metadata only for analysis. It is never a competition policy. Outside the modal 111 examples, the tuned maps recovered 46, 45 and 44 of 81 choices versus 36 for the null.

Now return to the 2,175 new items. Query the full vocabulary at the same three visits and apply the same lexical filter throughout. Count a hit when the canonical target is in a visit's ten tokens. An unrepresentable target always misses. Each column averages families equally within its own subset.

| [Exact top-ten rate](transfer.json) | All | Distinct from final | Seen target | Unseen target |
|---|---:|---:|---:|---:|
| Examples | 2,175 | 1,633 | 1,011 | 1,164 |
| Lexical | 8.23% | 8.85% | 7.66% | 7.78% |
| Earlier supervised map | 15.24% | 22.87% | 29.96% | 2.39% |
| Tuned | 7.19% | 7.43% | 6.81% | 7.26% |
| Lexical and tuned, alternating | 8.12% | 8.70% | 7.45% | 7.98% |

The tuned change was −1.04 points [−1.74, −0.36]. Alternation gained 0.20 points [−0.28, 0.69] on unseen targets. Neither cleared the advancement rule. Seen means a target string occurred as supervision in the earlier nine-family fit, with no claim about pretraining. The earlier supervised map used many more labeled prompts. This comparison tests the frozen policies and does not isolate their loss functions.

## 4. External transfer on BRAVO

We [predefined](BRAVO.md) a ten-visit test on a separate source. Preserve the first k lexical choices per visit and complete the list with distinct supervised candidates. The [validation split](bravo_val.json) selected k = 10, retaining the original lexical ranking. Validation passes for k = 0, 2, 5, 8 and 10 were 102, 107, 111, 113 and 118 of 158. We tested only the two endpoints because the selected method coincided with one of them.

| [Test split](bravo_test.json) | Lexical | Supervised |
|---|---:|---:|
| All questions | 238/321 | 178/321 |
| Unseen target | 198/273 | 137/273 |
| Seen target | 40/48 | 41/48 |
| Two-hop questions | 51/87 | 39/87 |
| Mean pass rate over four families | 69.12% | 51.30% |

Lexical gained 68 cases and lost eight. The equal-family difference was +17.82 points [11.84, 23.70], or [11.64, 23.87] with subject clustering. The unseen stratum accounted for 61 net gains. The overlap between familiarity, task mix and difficulty prevents a causal interpretation. The ranking reversal across sources is consistent with a supervised vocabulary bias.

Here we use the organizer's local string matcher, five options and strict plurality. These are **public auxiliary data**, selected in part by an upstream model check. The official datasets, grouping and judge differ. No result here is a leaderboard percentage.

## 5. Scope and next falsification

All intervals use 10,000 paired cluster resamples within fixed families. They are descriptive, with no multiplicity correction. No sampling of new task families, independent retraining across folds or causal intervention is implied. The work studies one model. Following the emphasis on controls in [Hewitt and Liang, *Designing and Interpreting Probes with Control Tasks*](https://aclanthology.org/D19-1275/), we report competing readouts and shortcuts alongside the favorable results.

The [768 authored pairs](../loop_probe/controls/) remain untouched by the pretrained model. The [capture tool](bank_capture.py) verifies all 1,536 inputs and resumes partial batches. [A small random architecture fixture](capture_checks.txt) checked NNsight against independent hooks. Live capture requires NDIF access and deployment verification. An independent arithmetic study should preserve the preselected visits, report both pair assignment and both-first-choice accuracy, and split by identity. A future decoder should test target-disjoint supervision and avoid rewarding prediction of a formatting token.

### Data and code

- [Pinned CHARLIE states](https://huggingface.co/datasets/garipovroma/inkling2-mini-activations-charlie/tree/86a74bb019393b599e67a9c1073593d0447a0eee) and [restart families](https://huggingface.co/datasets/garipovroma/inkling2-mini-restart-families/tree/69c148e5ad5e31bc893daece23d7c5854c812370) by garipovroma.
- [BRAVO](https://huggingface.co/datasets/garipovroma/inkling2-mini-public-bridges-bravo/tree/65671f92475e151bb503385b10bd7249c44d8ddd) by garipovroma, drawing on RELATIONS and CounterFact. We used rows marked MIT at the top level. Underlying sources can have additional terms, including GeoNames and Wikidata. No prompt text or source activations are redistributed here.
- [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195) by Thinking Machines. [Official evaluator](https://github.com/ndif-team/looped-lens-challenge/tree/59aa1a3038aea47f30c37bd6b146395f754531c6). [Public standings at experiment start](standings.json).
- [Code and recovery guide](REPRODUCE.md) · [Offline browser checks](browser_checks.txt) · [Training script](distill.py) · [Single-state inference](lens.py).
