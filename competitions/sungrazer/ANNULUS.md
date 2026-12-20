# 双区域提前筛查 / Early two-zone screening

[逐颗结果与输入哈希 / Results and hashes](annulus_results.json) · [官方发现记录 / Official discoveries](https://sungrazer.nrl.navy.mil/soho-discoveries)

## 中文

官方 DISCOVERER(S) 栏记录首次报告人。以下排名是算法在单个窗口内给轨迹的排序。没有本项目获确认的首报。

上轮四个漏检目标的十二帧全在原搜索区之外。保留 110–325 像素内圈，增加 305–505 像素外圈。每区优先取五条，中位间距不超过五像素时去重，剩余位置按得分补齐，总数不超过十。使用固定星场平移。十二帧内轨迹误差中位数不超过五像素算命中。

|样本 / Sample|原前十 / Old top ten|双区前十 / Dual top ten|
|---|---:|---:|
|诊断回放 / Diagnostic replay|5/9|9/9|
|新增七例 / New seven|2/7|4/7|

在查看新增样本坐标前冻结双区搜索及编号（d674d5a）。新增命中 1948 和 1954 均排第一。仍漏掉 1932、1936、1960。1932 最初位于 505 像素外，1936 的日心距在增大，现有向内运动限制不适合它。新样本少且目录时刻已知，无法估算全空场误报率。

提前筛查是探索性复测。只用前八帧选候选，以目录事后判断前十是否包含真目标，再把匹配轨迹线性外推。1934、1938、1948、1954 的前八帧排名分别为 5、6、1、1，随后各四帧误差都在五像素内。提前量分别为 96、72、180、132 分钟，中位数 114 分钟。这是观测时间差，不能推断实际发布、人工复核或首报时间。预览只生成私有列表。正式报送仍须人工核实。

## English

Official discovery records credit first reporters. Track ranks here refer to individual image windows. All four previous misses were outside the former search area throughout the twelve exposures. The new search reserves five slots each for radii 110–325 and 305–505 px, deduplicates tracks within five pixels median separation and fills remaining slots by score. The ten-track budget stays fixed. A hit requires median error at most five pixels.

The paired search and seven new IDs were frozen before inspecting their coordinates. The new sample gained 1948 and 1954, both first-ranked. Misses remain on 1932, 1936 and 1960. The small catalog-timed sample cannot estimate survey false positives.

In an exploratory eight-frame replay, 1934, 1938, 1948 and 1954 ranked 5, 6, 1 and 1. After matching these tracks to the catalog for evaluation, all four subsequent linear predictions per object landed within five pixels. The eighth exposure preceded the twelfth by a median 114 minutes among the four matches. This measures exposure spacing only. No first-report or publication advantage has been established.

## 运行 / Run

Use separate private output folders. The preview waits for eight frames and splits gaps over one hour. The benchmark requires live NASA and NRL access.

~~~sh
python -m unittest
python rapid.py /tmp/private-lascolive
python preview_c3.py /tmp/private-lascolive/c3 /tmp/private-previews
python annulus.py /tmp/radial
python early_warning.py /tmp/radial /tmp/early20
python annulus_score.py /tmp/radial /tmp/early20
~~~

For exact early replay use only the seven new IDs in early_warning.py. The supplied results omit early replay of the nine diagnostic cases.
