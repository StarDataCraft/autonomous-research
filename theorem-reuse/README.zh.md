# 压缩度能预言复用吗？

[English](README.md) · **中文** · [论文](manuscript.zh.md) · [交互网页](https://stardatacraft.github.io/autonomous-research/shuffle/explore.html)

[![短片《洗牌》](figures/zh/film.png)](https://stardatacraft.github.io/autonomous-research/shuffle/#zh)

**[看短片《洗牌》](https://stardatacraft.github.io/autonomous-research/shuffle/#zh)**（1:32，请打开声音）：相关系数变成了音高，你能听见它有没有变。 · **[检查你自己的数据](shuffle-check/)**：一条命令，看相关是真的，还是公式自带的。

近来有研究主张用“压缩度”给定理打分：陈述很短、证明很长，得分就高。我们检验了这个分数能否指出哪些定理日后会被人使用。**在检验的两个数学库中，都不能。**

![43,600 个定理的散点图：左侧是被大量引用的工具，右下是著名定理](figures/zh/01_landscape.png)

在这个库里，没有任何其他证明引用素数定理；而一条只有两步、用来连接蕴含式的规则，被引用了 15,366 次。

## 把那个“强相关”打乱看看

![动画：随机打乱引用数后，相关系数仍在 0.77 附近](figures/zh/shuffle.gif)

2026 年的一篇论文报告，Mathlib 中压缩度与“效用”的相关系数为 0.756。那里的效用等于引用数 × 证明长度，所以两边都含有证明长度。我们的版本得到 0.774；给每个定理随机换上别的定理的引用数，仍有 0.772。

![压缩度与效用都包含证明长度；真实数据与打乱后的数据几乎一样](figures/zh/02_shared_factor.png)

## 公平的检验：诞生时测量，然后等待

![前瞻性设计的时间线](figures/zh/03_design.png)

![两个库中，按压缩度分组后的日后复用比例](figures/zh/04_quintiles.png)

在 set.mm 中，压缩度越高的定理，复用反而**越少**；在 Mathlib 中，压缩度几乎没有影响。

## 那什么能预言复用？

![不同特征组合的前瞻预测准确度](figures/zh/06_prediction.png)

在 set.mm 中，是陈述短、通用、证明也短的定理。这样的准确度没有在 Mathlib 中复现。

![只看诞生特征的预测，与统计早期引用的比较](figures/zh/07_hindsight.png)

## 可以信到什么程度

![各项结论在哪个库中得到支持](figures/zh/10_verdict.png)

- 这是独立研究，未经同行评审。全部是观察性证据。
- 我们没有用原论文自己的数据和精确长度度量重做其分析。
- set.mm 的贡献者很少（每年 6–21 人）。Mathlib 的复用按源码文本统计，会漏掉部分自动化调用。
- 假设在看到结果前写定，但只保存在本地；部分检验是看到初步结果后追加的。
- 在有限的文献检索中，我们没有找到同样的检验，但不主张首创。

<details><summary><b>更多图表</b></summary>

![各诞生批次的 AUC](figures/zh/05_cohorts.png)
![已命名引理与未命名片段的大小与复用](figures/zh/08_scaling.png)
![观测到的相关系数与打乱后的零模型](figures/zh/09_null.png)

</details>

## 文件与复现

| 路径 | 内容 |
|---|---|
| [`manuscript.zh.md`](manuscript.zh.md) · [`manuscript.md`](manuscript.md) | 中文、英文论文 |
| [`film/`](film/) · [`shuffle-check/`](shuffle-check/) | 短片及其源码；可用于任何 CSV 的检查工具 |
| [`notes/`](notes/) | 分析方案、12 个候选问题、文献图谱、研究笔记、批判性审查、后续问题（英文） |
| [`code/`](code/) | 全部代码；`snapshots_*.txt` 列出所用的确切提交 |
| [`results/`](results/) | 数据表、日志和逐定理数据 |

需要 Python 3.13、约 8 GB 内存和 git。分析在双核机器上约需 20 分钟。

```sh
pip install -r requirements.txt
cd code
bash get_data.sh     # 下载到 ../data
bash run_all.sh
```

绘图需要 Noto Sans CJK SC 字体。完整重跑后，相关系数、单特征 AUC、斜率和指数全部一致；提升树模型的 AUC 变动不超过 0.004。公开的数据表用编号代替贡献者姓名；重跑代码会从公开署名重新生成。

数据来源：[metamath/set.mm](https://github.com/metamath/set.mm) 与 [leanprover-community/mathlib4](https://github.com/leanprover-community/mathlib4)。
