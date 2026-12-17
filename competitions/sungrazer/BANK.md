# 多目标并行追踪与重捕获 / Parallel tracking and reacquisition

[English](#english) · [逐帧证据 / Evidence](bank_evidence) · [本地工具 / CLI](parallel_c3.py)

## 中文

在 10 颗新增已知彗星的 150 次 C3 读图前预测中，以距目录位置不超过 5 像素计，固定跟随初始第一名命中 69 次，动态重排 76 次，加入每六帧重搜的内圈通道 78 次。SOHO‑1900 从 0 升至 15，但 1823 从 12 降至 11，1844 从 9 降至 4。旧六例开发集也从 30/69 降至 26/69。保留原始轨迹供回查。

旧搜索区为距图心 104–370 像素。分析漏检后增加了 295–510 像素独立通道，1814 和 1816 均从零变成 16/16。每帧保留两个首选时，至少一个命中 118/150。这是双候选覆盖率。外圈方案在观察这批数据后设计，仍需全新盲测。

|筛选|已知彗星匹配|背景窗口触发|
|---|---:|---:|
|内圈严格|6/10|2/19|
|双通道严格|8/10|3/19|
|双通道含人工复核|9/10|5/19|

严格档沿用原背景规则。复核档额外保留六帧均有支持、至少三帧超额大于 1 且均值至少 0.8 的候选，找回 1825 的第 2 名，仍漏掉 1815。任一通过筛选的同一轨迹在该批前六个预测中至少四次命中才算匹配。背景只要任一轨迹触发即计一次。两档均不得据此直接报送。

强制丢弃前 18 帧结束时的全部跟踪状态，用第 7–18 帧重新搜索内圈，随后 6/10 颗至少连续三次命中。这是状态丢失压力测试。新样本中没有观察到内圈首选自然连续命中三次、失误三次后又连续命中三次的完整事件。开发集 1786 是晚锁定。

按编号 1800–1900 获取可用目录，要求至少 18 帧，最多取前 28 帧。目录决定观测时间，坐标只用于评分。4 月背景取预选日期最早 18 帧，22 日仅 16 帧排除。10 个目标窗口 270 帧次与 19 个背景窗口 342 帧次共 587 张不同图像，1815、1816 共享观测。窗口并非统计独立，背景未证明为空，触发率不能解释为绝对误报率。短背景窗口只测第一批筛选，未测长序列反复重搜的累计触发率。

## English

On 150 pre-measurement forecasts for ten additional catalogued comets, the fixed initial leader scored 69 hits within 5 px. Reranking scored 76 and adding periodic inner searches scored 78. SOHO‑1900 gained 15 hits, while 1823 lost one and 1844 lost five. The previous six development cases regressed from 30/69 to 26/69.

The inner search uses radii 104–370 px. Every six frames it adds up to ten tracks from the preceding twelve images. A track's score uses its last six proximity hits with one pseudo-hit and one pseudo-miss, a log-rank penalty and a clipped temporal contrast bonus available only after six measurements. Predictions precede the current measurement. A separate outer search at 295–510 px on the first twelve images recovered all 16 forecasts each for 1814 and 1816. Allowing two leaders covered 118/150 frames. The outer channel was designed after inspecting these misses and needs fresh blind validation.

Strict inner, strict dual and review-inclusive dual gates matched 6, 8 and 9 of ten comets respectively, triggering on 2, 3 and 5 of 19 background windows. A match requires one accepted trajectory within 5 px on at least four of its first six forecasts. Any accepted track triggers a control. The review tier also accepts six proximity hits with at least three excess values above one and mean excess at least 0.8. It recovered rank two for 1825 and missed 1815. Neither tier authorizes reporting.

Discarding tracker state after frame 18 and rebuilding from frames 7–18 yielded three consecutive subsequent inner-leader hits for six of ten objects. No natural three-hit, three-miss, three-hit recovery was observed in the new inner leaders. Development case 1786 was a late lock.

Available IDs 1800–1900 with 18 or more C3 timestamps contributed up to 28 frames each. Catalog times select windows, coordinates only score predictions. April controls use the first 18 frames of selected dates, excluding April 22 with 16. The 270 positive and 342 control exposures include 587 distinct images because 1815 and 1816 overlap. Controls may contain uncatalogued objects. Short controls measure first-batch triggers only. Longer repeated-search false alarms remain uncalibrated.

## 复现 / Reproduce

Run from this directory with requirements.txt installed. Local input requires 18–28 time-ordered NASA C3 1024 JPEGs in one folder. Batch offsets and seed ranks identify tracks, scores are relative. Use fresh output directories for changed code.

~~~sh
python -m unittest
python summary_bank.py
python parallel_c3.py /path/to/c3-window > private-review.json
# Optional network replay / 可选联网复测
D=/tmp/c3-reproduction
python restore_bank.py "$D"
python bank.py "$D" "$D" "$D/cache" "$D/inner"
python outer.py "$D" "$D" "$D/cache" "$D/outer"
python reset_bank.py "$D" "$D/cache" > "$D/reset.jsonl"
~~~

[NRL catalogs](https://sungrazer.nrl.navy.mil/sites/sungrazer/files/comet_txts/) · [SOHO/LASCO images](https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/) · [原始跟踪方法 / Baseline](TRACKING.md)
