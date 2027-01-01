# Autonomous Research · StarDataCraft

## [你能找出教科书里的错吗？ / Can you catch the textbook’s mistakes?](https://stardatacraft.github.io/autonomous-research/redpen/)

[![红笔找错游戏：划掉多余的根号，再用 4000 个点的实时模拟验证 / The red-pen game: strike out a wrong formula, then test it in a live simulation](publishing-studio/figures/play_zh.png)](https://stardatacraft.github.io/autonomous-research/redpen/)

**[打开就能玩](https://stardatacraft.github.io/autonomous-research/redpen/#zh)** · **[Play it now](https://stardatacraft.github.io/autonomous-research/redpen/#en)** · [中文说明](publishing-studio/README.zh.md) · [About the tool](publishing-studio/README.md)

**[上传你自己的稿子，让它批改](https://stardatacraft.github.io/autonomous-research/redpen/check/#zh)** · **[Upload your own draft and get it marked](https://stardatacraft.github.io/autonomous-research/redpen/check/#en)**: Word, PDF, scans, Markdown, LaTeX, text or notebook. Marking runs inside your browser; a free AI reader is optional.

拿起红笔，在真实发布过的机器学习教程里找错，再用实时模拟亲手验证。背后是一套校对技术书稿的程序。更正由 AI 提出，未经专家审阅。 / Take a red pen to machine-learning tutorials that were really published, then test each mistake in a live simulation. Behind it is a program that proofreads technical books. Corrections proposed by an AI, not reviewed by an expert.

## [小生物会一直变聪明吗？ / Will they keep getting better?](emergence-lab/)

[![A world living on gifts looks full until it suddenly dies](emergence-lab/figures/zh/collapse.gif)](emergence-lab/README.zh.md)

**[短片《满员》/ Film: Full House](emergence-lab/film/)**（2:09）· [中文图解](emergence-lab/README.zh.md) · [English overview](emergence-lab/README.md) · [技术报告 / Report](emergence-lab/docs/REPORT.md) · [下载交互网页 / Interactive page](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/emergence-lab/interactive.html)

让 1,500 个随机小生物自行演化，最长一百万步：行为一直在翻新，竞争力却很快停住。动图是其中一个靠互相送礼（黄线）为生的世界，看似满员，随后突然灭绝。仅为模拟，未经同行评审。 / Creatures evolved for up to a million steps kept changing but stopped getting better. The animation shows a world living on gifts (yellow) that looks full until it dies. Simulation only, not peer reviewed.

## [查清了谁更像凶手，凶手却是第三个人 / Two suspects, and the culprit is a third person](blind-spot/)

[![侦探越来越确定，真凶却在暗处 / The detective grows certain while the culprit waits in the dark](blind-spot/figures/zh/film.gif)](https://youtu.be/smmT7FvTEk4)

**80 秒短片 / Film**：[中文 YouTube](https://youtu.be/smmT7FvTEk4) · [English YouTube](https://youtu.be/zfOUrSO3ogc)　**可打印卡牌 / Card game**：[中文](blind-spot/cards/cards-zh.pdf) · [English](blind-spot/cards/cards-en.pdf)

[中文图解](blind-spot/README.zh.md) · [English overview](blind-spot/README.md) · [下载交互网页 / Interactive page](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blind-spot/interactive.html)

只查能分出胜负的线索，会更快选出赢家，也更难发现大家都错了。计算机模拟研究，未经同行评审。 / Checking only what separates the candidates finds a winner sooner, and makes it harder to notice that all of them are wrong. Simulation study, not peer reviewed.

## [压缩度能预言定理的复用吗？ / Does compression foretell reuse?](theorem-reuse/)

[![短片《洗牌》：把相关系数变成音高 / The Shuffle: a correlation you can hear](theorem-reuse/figures/zh/film.png)](https://stardatacraft.github.io/autonomous-research/shuffle/)

**短片《洗牌》/ Film: The Shuffle**（1:32，请开声音 / sound on）：[中文](https://stardatacraft.github.io/autonomous-research/shuffle/#zh) · [English](https://stardatacraft.github.io/autonomous-research/shuffle/#en)· **[检查你自己的数据 / Check your own data](theorem-reuse/shuffle-check/)** · [中文图解](theorem-reuse/README.zh.md) · [English overview](theorem-reuse/README.md) · [论文](theorem-reuse/manuscript.zh.md) / [Paper](theorem-reuse/manuscript.md) · [交互网页 / Interactive page](https://stardatacraft.github.io/autonomous-research/shuffle/explore.html)

在两个形式化数学库的 46,953 个新定理上，诞生时的压缩度都不能正向预测日后复用。独立研究，未经同行评审。 / Across 46,953 new theorems in two formal libraries, compression at birth did not positively predict later reuse. Independent study, not peer reviewed.

[SOHO 优先续查与运动复核 / Priority checks and motion review](competitions/sungrazer/WATCH.md)

[SOHO 五帧预警 / Five-frame comet screening](competitions/sungrazer/FIVE.md)

[SOHO 双区域提前筛查 / Early comet screening](competitions/sungrazer/ANNULUS.md)

[SOHO 低对比度目标复测 / Dim comet holdout](competitions/sungrazer/DIM.md)

[彗星盲测与续查 / Comet replay and follow-up](competitions/sungrazer/FINE.md)

[SOHO 暗弱彗星搜索 / Faint comet search](competitions/sungrazer/DEEP.md)

[SOHO 星场与双相机复核 / Star field and camera matching](competitions/sungrazer/FIELD.md)

[彗星自动追踪审计 / Comet tracking audit](competitions/sungrazer/TRUST.md)

[SOHO 多目标追踪实验 / Parallel comet tracking](competitions/sungrazer/BANK.md)

A collection of working tools and reproducible experiments for applied machine learning.

**[Sungrazer · comet track review](competitions/sungrazer/)** — [Cross-camera validation and faint-object search](competitions/sungrazer/DISCOVERY.md) · 40 of 44 historical pairs linked. Includes a local review tool, decoy tests and [forecast benchmarks](competitions/sungrazer/FORECAST.md). No new discovery claimed. [Sequential tracking and background controls](competitions/sungrazer/TRACKING.md).

近期续查工具的 [六小时边界与缺测状态](competitions/sungrazer/TRACKING.md#六小时续查--six-hour-follow-up) 已加入合成测试；缺测不能视为目标不存在。The follow-up script now bounds predictions to six hours; missing observations remain unknown.

[2026-12-19 SOHO 图像分窗初筛 / Windowed screening](competitions/sungrazer/RUN_20261220.md)：C2 与 C3 各 12 帧，独立搜索与留出检验；候选尚未确认，也未报送。 / One C3 screen remains unconfirmed; no report submitted.

**Sungrazer v4 · 第四代下载 / Downloads**

| 语言 / Language | 完整研究工具包 / Research kit | 双相机交互报告 / Dual-camera review |
|---|---|---|
| 中文 | [下载 ZIP](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/sungrazer-v4/sungrazer-discovery.zip) | [下载 HTML](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/sungrazer-v4/dual-review.html) |
| English | [Download ZIP](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/sungrazer-v4/sungrazer-discovery-en.zip) | [Download HTML](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/sungrazer-v4/dual-review-en.html) |

保存 HTML 后用浏览器离线打开。Save the HTML and open it offline in a browser.

**[Download both offline apps and examples (.zip)](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/validation-tools.zip)** · [SHA-256](downloads/SHA256SUMS)

Extract the archive, then open either HTML file. The two example CSVs use different datasets. For individual HTML links below, save the file locally if your browser displays source text.

## Competitions

[Looped Lens Challenge · Phase 2](competitions/looped-lens/) · [Hugging Face leaderboard](https://huggingface.co/spaces/NDIF/looped-lens-challenge)

**[Where does intermediate reasoning go?](competitions/looped-lens/passes/)** · [Download Loop Pass Lab](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/passes/loop-pass-lab.zip) · [Interactive report in Chinese](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/passes/report.html)

We compared aligned layers across three passes of Inkling 2 Mini. On 2,175 new public examples, distilling the final distribution reduced exact top-ten target retrieval from 8.23% to 7.19%. On a separate factual benchmark, the original lexical lens passed 238/321 against 178/321 for a supervised map. The paper includes a matched-answer analysis and five-fold probe controls. All results are offline.

**[Residual Lens · Testing unseen targets](competitions/looped-lens/residual/)**

[Download the offline Chinese report](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/residual/report.html) · [Results and trained decoders](competitions/looped-lens/residual/) · [Run on local states](competitions/looped-lens/residual/inspect_states.py)

A rank-128 decoder trained on 7,942 examples improved local passes from 88 to 109 on 216 questions from eleven held-out families. On 190 additional prompts, translation and a merged ranking both passed 82 versus 70 for the original. Both lost ground on previously unseen target words. The original remains the candidate. No official score.

**[Loop Probe](competitions/looped-lens/loop_probe/)** · [Download probes, report and control questions](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/loop_probe/loop-probe.zip)

Can a linear decoder distinguish two intermediate values when the final answer is held fixed? Ten trained probes cover three passes and a late comparison. The selected probe assigned 63/91 pairs correctly, with both independent predictions correct on 5/91. The offline kit also includes 768 new pairs awaiting inference. Open `report.html` after extracting.

**[Download Lexical Lens](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/lexical-lens.zip)** · [Quick start](competitions/looped-lens/KIT.md) · [Results](competitions/looped-lens/lexical.json) · [Reproduction](competitions/looped-lens/REPLAY.md)

Lexical Lens uses ten token slots to show distinct words and numbers. On 323 public auxiliary questions, it passed 62 against 48 for the plain logit lens. Both passed 6/10 public practice questions. A [follow-up control](competitions/looped-lens/NUMERIC.md) found that wider number coverage can raise arithmetic scores even with unrelated readouts. Offline replay only, with no official submission. Extract the kit and run `python -B demo.py` for a dependency-free example.

## SplitCheck · Audit your validation folds

**[Download SplitCheck](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/splitcheck/index.html)** · [Example CSV](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/splitcheck/example.csv) · [Results](splitcheck/)

Do the same devices, users or experimental settings appear on both sides of a validation split? Import just the fold and group columns. Inspect overlap and export a new partition that holds whole groups together. The offline tool removed all overlap on the supplied group keys in [nine test partitions](splitcheck/evaluation.csv).

**[Run the complete regression workflow](WORKFLOW.md)** · SplitCheck → [retrain in Python](nested.py) → Foldwise 2. A [browser integration test](integration.txt) checks the exports, changes held-out labels and verifies all four error scores independently.

## Foldwise 2 · Offline regression lab

**[Download Foldwise](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blend/index.html)** · [Sample CSV](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blend/sample.csv) · [Methods and source](blend/)

Open the downloaded HTML file in a browser. Try the built-in example or import two sets of out-of-fold predictions. Compare their errors, inspect how the blend weights change across folds and export a JSON report or predictions CSV. Your data stays on your device.

The scorer is cross-checked against an independent formula on [120 seeded synthetic datasets](blend/property-check.cjs), including uneven fold sizes and reversed row order. This checks arithmetic, not whether predictions are leakage-free.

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

## [从一个问题到一个能跑的实验 / From a question to a testable plan](https://autonomous-research-6d9ziskdbxl5nc5mphsnbg.streamlit.app/)

[![论文列表，摘要里的问题、结论和数字用荧光笔标出 / Papers with problems, claims and numbers highlighted in the abstracts](ui/screenshot.png)](https://autonomous-research-6d9ziskdbxl5nc5mphsnbg.streamlit.app/)

**[打开应用 / Open the app](https://autonomous-research-6d9ziskdbxl5nc5mphsnbg.streamlit.app/)**

写下研究问题（中文或英文），应用会先问 arXiv 和 Europe PMC 哪边收的论文多，再实时检索那一边，把相关论文分组，标出摘要里的问题、结论和数字，从最新论文里找可以做的方向，并算出你的实验每组要跑几次。每次都显示查询时间和最新一篇论文的日期。不需要密钥。AI 综述是可选的，用你自己的密钥。 / Write a question in Chinese or English. The app asks arXiv and Europe PMC which holds more on it, queries that one live, groups the papers, highlights problems, claims and numbers in the abstracts, looks for directions in the newest papers, and works out how many runs your experiment needs. Every result shows when it was queried and how recent the newest paper is. No key required; an AI brief is optional and uses your own.

**方向从哪来 / Where the directions come from.** 应用不带任何预置的方法名单，全部从当时取回的论文里读出来。 / No list of methods is stored; everything is read from the papers fetched at that moment.

1. **刚被测出来的失败 / Failures just measured.** 作者做完实验后报告的坏消息，并附上之后最接近的论文。“X 尚未被研究”这类句子不算，因为它通常就是那篇论文自己要填的空。 / Bad news authors report after running the experiment, with the closest later paper. Sentences such as "X remains unexplored" are left out: that is usually the gap the same paper fills.
2. **别处在用、这里还没试的方法 / Used elsewhere, untried here.** 条件有三个：两边都抱怨同一个毛病；全库里最多 2 篇同时提到两者；这个方法仍在升温。每条都附一段**反证**：它在别处失败过吗，已经试过的那几篇怎么说。 / Three conditions: both sides raise the same complaint, at most 2 papers in the whole library mention both, and the method is still gaining ground. Each one carries **evidence against it**: has it failed elsewhere, and what do the few papers that already tried it say.

**它在哪些题目上管用 / Where it works.** 要同时满足三件事：论文在 arXiv 或 Europe PMC 上（物理、数学、计算机、统计、医学、生物、化学；人文和大部分社科不在）；近两年至少 12 篇用同一说法；论文会点名方法、也会用应用认得的英文句式抱怨（23 种毛病：算力、标注、分布漂移这些，加上机理不明、耐药、毒性、临床转化、产率、稳定性、可重复性、递送）。三条缺一条，应用会说“这次没有找到证据够硬的方向”，而不是硬凑一个。第三条在生物医学上最常卡住：一百篇耐药论文会写到八十个不同的基因、药物和癌种，共享的是题材而不是方法，所以“大家都在用的方法”这一步找不出东西来。数过：1,500 篇 Europe PMC 摘要里，“用 X 做”的 X 有 1,118 个不同写法，出现三次以上的只有 6 个，而且全是统计方法。这不是规则写得不好，是这片文献本来就没有共用的方法层。另一半——作者自己测出来的失败——不需要共用方法，在生物论文上照样能找到，只是每一百篇里才有一两篇，所以读 Europe PMC 时一次读一千篇而不是两百五十篇（它没有 arXiv 的三秒间隔）。 / Three things have to hold: the papers are on arXiv or Europe PMC (physics, maths, computing, statistics, medicine, biology, chemistry — the humanities and most social science are on neither); at least 12 papers in the last two years use the same wording; and the papers name their methods and complain in wording the app knows (23 kinds: compute, labels and distribution shift among them, plus unexplained mechanism, resistance, toxicity, clinical translation, yield, stability, reproducibility and delivery). When any one fails, the app says it found nothing solid rather than inventing something. The third is what usually fails in biomedicine: a hundred papers on drug resistance name eighty different genes, drugs and cancers. They share a subject, not a method, so the step that looks for the methods everyone already relies on comes back empty. Counted: across 1,500 Europe PMC abstracts, the X in `using X` takes 1,118 distinct forms and only 6 of them appear three times or more, all of them statistics. That is the literature, not the rules. The other half — failures the authors measured themselves — needs no shared method and does turn up in biology, but in only one or two papers per hundred, so a scan of Europe PMC reads a thousand papers rather than 250: it asks for no pause between requests, where arXiv asks for three seconds.

**它自己的战绩 / Its own record.** 每条推荐都写进 [`engine/ledger.json`](engine/ledger.json)：登记日期、配平的对照问题、以及此后论文数的变化。计数每周由 GitHub Action 从 arXiv 刷新，每月再登记一批新预测，所以这份记录会自己长大、自己打分，也可以在页面上逐条当场核对。 / Every proposal goes into [`engine/ledger.json`](engine/ledger.json) with its date, matched control problems, and the paper counts since. A GitHub Action refreshes the counts from arXiv weekly and registers a fresh batch monthly, so the record grows and scores itself, and any row can be checked live from the page.

起步的 78 条是历史回测：只读登记日以前的论文来推荐，再数之后的论文。 / The first 78 rows are a backtest: propose from papers before the registration date, then count what came after.

| 登记于 / Registered | 条数 / Rows | 后来至少 3 篇 / Taken up | 同方法配同样没人做过的问题 / Same method, equally untried problems |
|---|---:|---:|---:|
| 2022-12、2023-12（用来选定规则 / used to choose the rule） | 64 | 44% | 27% |
| 2021-12（选定后才测 / tested afterwards） | 14 | 64% | 41% |

2021 那一批多积累了两年，所以两栏都更高；要比的是同一行内部的两个数字。 / The 2021 rows have had two more years to accumulate, which lifts both columns; the comparison that matters is within a row.

优势真实但不大，142 个问题里多数得不到推荐。有人跟进不等于值得做。另一种做法，用句子相似度从别的领域借一篇论文，在 26 条推荐上与随机无异（p = 0.90）；从摘要里挖“两篇论文互相矛盾”，20 条里只有 1-3 条成立。两者都已删除。 / The edge is real but modest, and most of the 142 problems get no proposal. Followed up does not mean worthwhile. Two other approaches were dropped: borrowing a single paper from another field by sentence similarity did no better than chance (26 proposals, p = 0.90), and mining abstracts for pairs of papers that contradict each other gave only 1 to 3 real disagreements in 20.

**实验怎么判 / How the test decides.** 不必事先定跑几次。每跑完一个种子就下一注赌新方法赢，证据到 20 倍就可以停。模拟里真实无差异时的误判率，在正态、t(3)、对数正态、双峰、柯西、指数六种分布下是 4.1% 到 4.9%，都在 5% 以内；正态数据下相差一个标准差，中位 14 个种子就能判定。 / No need to fix the number of runs in advance. Each seed is a bet that the new method wins, and you may stop once the evidence reaches 20. In simulation, with no real difference, it cried wolf on 4.1% to 4.9% across normal, t(3), lognormal, bimodal, Cauchy and exponential draws, all inside the 5% promised; on normal data a one-deviation difference settles after a median of 14 seeds.

**它的局限 / Limits.** 只读标题和摘要，不读全文。句子按措辞规则分类：在 120 句盲测样本上，识别“问题句”的查准率和查全率都是 13/21（约 62%），旧版分别是 6/13 和 6/21；样本由 AI 标注，数量不大。方向是待检验的想法，不是结论。 / It reads titles and abstracts, not full papers. Sentences are sorted by wording rules: on a blind sample of 120 sentences, labelled by an AI, precision and recall for problem statements were both 13/21 (about 62%), against 6/13 and 6/21 for the previous rules. Directions are ideas to test, not conclusions.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
python -m pytest tests          # no network needed
python tools/refresh_ledger.py  # update the record from arXiv
```

可选设置写在 Streamlit 的 secrets 里 / Optional Streamlit secrets:

| Name | Purpose |
|---|---|
| `APP_PASSCODE` | 访客输入这个口令才能使用下面的密钥 / Visitors must enter this to use the keys below |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | AI 综述。没有设置口令时不会启用，避免访客花你的钱 / For the AI brief. Ignored unless a passcode is set, so visitors cannot spend your credit |
| `S2_API_KEY` | Semantic Scholar 被引数，不设也能用 / Citation counts; works without it, less reliably |

`examples/`、`engine/background.json` 与 `engine/topics.json` 取自 CC0 的 arXiv 元数据；`engine/background_europepmc.json` 是从 11,000 篇 Europe PMC 摘要里数出来的词频。 / `examples/`, `engine/background.json` and `engine/topics.json` are derived from CC0 arXiv metadata; `engine/background_europepmc.json` counts word stems across 11,000 Europe PMC abstracts.
