# C3 轨迹自动排序与重捕获 / C3 selection and recovery

[逐帧审计 / Audit](trust_results.json) · [已知彗星候选 / Known-object features](trust_known.jsonl.gz) · [算法 / Selector](trust.py)

## 中文

26 个已知彗星窗口，605 张不同图像。用目录时刻选择历史窗口，坐标仅用于事后评分。每六帧在两个区域各用前十二帧产生最多十条候选，每条最多向前预测十六帧。两种排序使用完全相同的候选，每帧只选一个，读图前误差不超过 5 像素为命中。

|窗口|原排序规则|新排序|
|---|---:|---:|
|2008 年十例|107/120|108/120|
|此前六例开发集|39/69|44/69|
|此前十例双通道实验|101/150|124/150|
|合计|247/339|276/339|

新规则结合初始信号强度、最近六帧支持、已完整观察的时间对比度，并给现有首选少量优先权。近水平或位移不足的轨迹降权。分数未经概率校准。SOHO-1825 从 0 增至 10 次，1514 从 4 降至 0，1787 从 4 降至 3。旧排序也使用新增的外圈重搜，因此本表与上轮不同。窗口有重叠，规则在看过部分历史样本后开发，结果不能代替独立盲测。

**重捕获**。在至少有九次预测的 20 个窗口中，第 18 帧后清空初始批次，保留图像缓存，用第 7–18 帧及后续滚动搜索重建。15 个窗口在重置前已连续命中至少三次，其中 14 个重置后再次连续命中至少三次，1816 失败。全部 20 例中重置后有 15 例连续命中。未重置时，1787、1825、1844 出现晚锁定。没有首选满足先连续三次命中、再连续三次失误、最后连续三次命中的自然重捕获。亮峰支持状态可跨目标，不能证明身份。

**提醒审计**。沿用六帧严格筛选，后四帧至少三次支持，再要求十次预测首尾纵向位移至少 2 像素且至少为横向位移的 30%。保留降级记录。confirmed 仅表示优先复核。两段三月开发背景的 9 条初筛记录剩 1 条，五段此前触发过的四月窗口各补四帧后，6 条剩 0 条。12 月 16–17 日连续 148 帧的 6 条剩 0 条。全部 21 条均通过了后四帧支持检查，减少来自方向筛选。轨迹可能重复，背景未证实为空，不能推算长期绝对误报率。方向筛选可能漏掉近水平真目标。17 个有初筛匹配且可完整续查的已知窗口中，16 个至少保留一条匹配，1823 未保留。匹配要求同一轨迹前六次至少四次命中，续查后四次至少三次命中。短窗口未完成续查时保留 pending。

## English

Across 26 historical windows (605 distinct C3 images), one pre-exposure choice per frame scored 276/339 within 5 px versus 247/339 for the old ranking on the identical rolling dual-zone pool. Every six exposures, each zone seeds up to ten tracks from twelve prior frames and predicts up to sixteen steps. Selection combines seed strength, recent support, completed six-frame temporal contrast, a continuity bonus and a drift penalty. Scores are relative. SOHO-1825 gained ten hits, 1514 lost four and 1787 lost one. Catalog timestamps select windows, coordinates only score them. Overlap and prior inspection limit generalization.

After frame 18 we discarded the initial batch while retaining raw images. Of 20 eligible windows, 15 achieved three consecutive hits after reset. Among 15 already locked before reset, 14 recovered and 1816 failed. In uninterrupted runs 1787, 1825 and 1844 acquired late. No leader exhibited three consecutive hits, three misses and three renewed hits. Peak support alone cannot verify identity.

The strict six-frame gate requires three additional supports in the next four exposures for priority review. Over ten predictions absolute vertical displacement must reach two pixels and 30% of horizontal displacement. This can suppress real near-horizontal comets. Of 17 known windows with an initially matched track and enough follow-up, 16 retained a match, missing 1823. Matching requires four of six initial and three of four subsequent forecasts within 5 px on the same track.

Two March development controls went from nine triggers to one, five previously flagged April windows from six to zero, and a 148-frame December replay from six to zero. All passed the extra support check. Drift filtering accounted for the reduction. Duplicate tracks, selected controls and unknown objects preclude an absolute false-alarm estimate. The confirmed status means priority review only.

## 本地运行 / Local use

Run here with requirements.txt installed. Use a dedicated directory of chronologically named LASCO C3 1024 JPEGs. Keep candidate outputs private. The compressed JSON Lines file stores known-object feature pools by catalog ID. Tests replay the published selections without downloading images.

~~~sh
python -m unittest
python trust_stats.py
python audit_trust.py
python stream.py /path/to/c3 private-tracks.json
python trust.py private-tracks.json > private-review.json
~~~

[SOHO/LASCO](https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/) · [NRL coordinates](https://sungrazer.nrl.navy.mil/sites/sungrazer/files/comet_txts/) · [Previous benchmark](BANK.md)
