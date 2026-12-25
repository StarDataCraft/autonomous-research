# 花样一直在翻新，本事却不再长进

[English](README.md) · **中文** · [技术报告（英文）](docs/REPORT.md) · [交互网页](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/emergence-lab/interactive.html)（保存文件后用浏览器打开，中英双语）

我们造了一个小世界，放进 1,500 个随机生成的小生物，让它们自己觅食、繁殖、变异，最长跑了一百万步。没有人告诉它们该做什么。它们会一直变得更厉害吗？**不会。** 它们很快学会谋生，之后行为仍在不断更换，竞争力却停在原地。

结果仅来自模拟，由 AI（Claude）完成，未经同行评审。

## 先看短片：《满员》

[![短片《满员》，2 分 09 秒](figures/zh/film.png)](film/full_house.zh.mp4)

2 分 09 秒，请打开声音：铃声越密，送礼越多；低音越响，活着的越多。画面还满员时，你会先听见它变稀。[在线播放](film/full_house.zh.mp4) · [下载](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/emergence-lab/film/full_house.zh.mp4)

画面和铃声、低音都由同一次模拟的逐步记录生成（[制作代码](film/)）。开头的规则演示和结尾音乐除外。

## 图解

![生物的一生：看、想、做、生](figures/zh/01_life.png)

规则里没有打分，也没有“这样做是好的”。所以，凡是看起来聪明的行为，都要追问一句：它真的有用，还是碰巧出现？

## 它们会一直进步吗？

最直接的办法，是把早期的生物“冷冻”起来，之后和它们的后代比一场。

![把祖先和后代放进同一个新世界，数数谁多](figures/zh/02_contest.png)

早期进步很快，差距随后越来越小。从第 10 万步到第 100 万步，没有测到任何优势。

![后代赢得的份额，从 76% 逐渐回到 50% 附近](figures/zh/03_prog.png)

## 种类变多，就是进化得好吗？

我们给每个世界配了一个影子：出生和死亡一样多，但谁生谁死全靠抽签。抽签的影子反而有约四倍的谋生花样，因为没有淘汰，没用的东西也都留了下来。所以我们不拿多样性当证据，只认比赛结果。

![自然选择 5.8 种，抽签 22.5 种](figures/zh/04_shadow.png)

## 自私的世界里，会有人分享吗？

起初，送出 1 份能让对方得到 2 份，分享果然盛行。但两只生物来回互送，能量就凭空变多，相当于一台永动机。

![两种送礼规则](figures/zh/05_pump.png)

堵上漏洞之后，分享一次也没有盛行起来。

![三种条件下的送礼次数：62、0、0](figures/zh/06_coop.png)

## 一个繁荣的世界，怎样悄悄走向灭绝？

这是我们没有料到的发现。礼物放大到 8 倍、后代随机散开时，世界会挤满靠互相送礼为生的生物。送得少的占了便宜，后代更多，于是送礼（黄线）越来越少，世界看上去却始终满员，直到突然崩塌。

![动图：黄线逐渐稀疏，世界在第 10,324 步灭绝](figures/zh/collapse.gif)

![数量一直不变，送礼次数持续下滑](figures/zh/07_collapse.png)

24 个这样的世界有 7 个彻底灭绝。把 14 个世界倒带重来，只有“留下最慷慨的一批”能救它们。

![瓦解的数量：8、7、1（共 14 个）](figures/zh/08_branch.png)

在交互网页里点一下，就能让它在你的浏览器中重新上演。

## 离不开，等于有用吗？

一直靠导航开车的人，突然没了会迷路；从一开始就不用它的人，一样能到。记忆也是如此：临时切掉，生物立刻溃败；但从头就没有记忆的种群，比起来并不吃亏。

![有记忆的一方赢得的份额：95%、24%、37%、41%](figures/zh/09_memory.png)

## 哪些话可以信，信到什么程度

![各项结论的把握](figures/zh/13_verdict.png)

这里只有 7 种动作、3 种食物和固定长度的基因组，可能性从一开始就有上限。小于约 10 个百分点的差别，这些实验分辨不了。

<details><summary><b>另外三个发现：筑土、算法、放过亲戚</b></summary>

**改造环境能开出新的活路。** 生物学会花力气筑土，让脚下的食物长得更快，谋生方式随之接近翻倍。好处一旦落到别处，这种行为就消失了。

![筑土与三种对照](figures/zh/10_soil.png)

**算法最会探索，但选出的尖子生不会相处。** MAP-Elites 找到 144 种活法中的 139 种。可是放进真正的世界后，它们占不到 1%。

![各算法找到的活法数](figures/zh/11_algo.png)

**攻击者会放过亲戚。** 16 次运行全部如此。分辨亲疏的感官由我们提供，把它和手下留情连起来的是演化。

![面对陌生者和亲戚时选择攻击的比例](figures/zh/12_kin.png)

</details>

## 文件与复现

| 路径 | 内容 |
|---|---|
| [`interactive.html`](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/emergence-lab/interactive.html) | 双语交互实验室：看故事、改规则、做对照实验。单个文件，可离线使用 |
| [`docs/`](docs/) | 技术报告、参考文献和路线图（英文） |
| [`engine/`](engine/) · [`emlab/`](emlab/) | 模拟引擎，以及测量与分析代码 |
| [`experiments/`](experiments/) · [`results/`](results/) | 全部实验条件、结果汇总，以及 356 次运行的校验清单 |
| [`film/`](film/) | 短片、字幕和制作代码 |
| [`web/`](web/) · [`tests/`](tests/) | 网页源码与自动测试 |

需要 C 编译器和 Python 3.11 以上。在本文件夹中运行：

```sh
pip install -r requirements.txt
./build.sh                                   # 编译引擎
python3 -m pytest -q tests                   # 约 10 秒
python3 experiments/verify.py main ALL 5     # 重跑一次正式实验并核对，约 40 秒
```

原始运行数据约 300 MB，没有放进仓库；`results/runs.csv` 列出每次运行的条件、随机开局和最终状态校验码。完整重跑的步骤见 [README.md](README.md)。
