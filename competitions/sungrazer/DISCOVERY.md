# 双相机关联与暗弱彗星复核

2026-12-17 UTC · SOHO / LASCO。此次未报送新目标。发现归属由 [Sungrazer 项目](https://sungrazer.nrl.navy.mil/)认定。

## 12 月 15 日的两段轨迹

C3 暗弱搜索的第一条轨迹与[已报目标](https://sungrazer.nrl.navy.mil/index.php/report/reportwb20261215030606)在三个共同时间点全部落入 5 像素内，中位偏差为 2.016 像素。1.9 小时后出现的 C2 轨迹与其相容。先按历史标定映射，再按当天图像上的太阳圆圈中心独立估计平移量，两者共享尺度。C3 预测坐标与映射后的 C2 起点分别相差 2.69 和 3.25 个 C3 像素，速度差 1.07 个 C3 像素/小时。间隔中七帧有三帧支持插值路径，平移对照排名 2/334。原曲线版本也通过了两种标定。按疑似重复处理，仍缺轨道定解和官方身份确认。

[暗弱关联记录](bridge_faint.json) · [曲线关联记录](bridge.json) · [历史验证](dual.json)

### 标定可靠性

从 [2008 年](https://sungrazer.nrl.navy.mil/comets_table_2008)和 [2009 年](https://sungrazer.nrl.navy.mil/comets_table_2009)目录选出 102 个列为 C3、C2 的编号。5 个坐标文件不可用。用 2008 年 22 个时间差不超过 0.51 小时的目标估计共同尺度和两组偏移，得到每 C2 像素约 0.2123 个 C3 像素。2009 年验证要求至少 3 个 C2 和 5 个 C3 位置，交接时间差绝对值不超过 3 小时。位置差 ≤8 像素且速度差 ≤4 像素/小时算相容。

44 个同目标组合中 40 个通过，位置偏差中位数 1.59 像素。把不同目标的 C2 时间对齐到同一交接起点，1,892 个错配组合中 41 个也通过。历史评测取两种偏移中距离较小的一个，实测用太阳圆圈选择方向。错配共用轨迹，且并未模拟真实目标比例，不能将 41/1892 解释为某个候选的错误概率。

## 暗弱搜索

在 C3 内部环带寻找多个弱峰，限制单帧亮点的权重，累积沿三种加速假设的局部对比度。每个窗口最后四帧留作预测检验。目录时间已知，算法不读参考位置选轨迹。以下均为第一名在后四帧的中位误差，单位为像素。

|独立目录目标|原曲线方法|暗弱方法|
|---|---:|---:|
|1786|1.22|4.65|
|1787|1.07|219.20|
|1793|43.28|2.45|
|1795|621.15|2.06|
|1798|522.27|2.04|
|1799|725.54|86.98|

从 [2010 年目录](https://sungrazer.nrl.navy.mil/comets_table_2010)按清单顺序选前六个有至少 16 个 C3 时间点的目标。5 像素以内分别有 2/6 和 4/6；若同时保留两个首选，5/6 有一个命中。不能用这个数当单一模型的首选成绩。暗弱方法六次都没有通过原图像初筛门槛，说明继续沿用旧阈值会漏检。原方法在 1799 上通过初筛但未匹配指定目标。人工核验仍然必要。

[逐目标结果与排除清单](external.jsonl) · [光度诊断](sensitivity.jsonl) · [开发回放](faint_replay.jsonl)

用四个真实背景窗口，每次注入三条模拟点源轨迹，14 帧搜索，外推到接下来四个时刻。峰值为 8、16、32 个灰度单位时，前十名内分别找回 6/12、12/12、12/12。零振幅对照命中 0/12。各档共用位置，注入点源为高斯形状且未模拟彗尾，不代表星等极限或全天误报率。[注入结果](injection.jsonl)

### 异常亮轨迹的身份

在 SOHO-1793 回放里，原算法首选偏离指定目标约 43 像素。对照小行星中心 [MPEC 2010-R75](https://www.minorplanetcenter.net/mpec/K10/K10R75.html) 和 [R77](https://www.minorplanetcenter.net/mpec/K10/K10R77.html)，取观测站 249、C3 的同步记录。C/2010 B3 与 B6 天球角距按约 56 角秒/像素换算，与首选轨迹到 B6 目录坐标的距离比较。18 个共同时间点的中位绝对差 0.33 像素，最大 0.84 像素。结果支持亮目标为已知的 C/2010 B3。仅比较相对距离，未作完整天球坐标解算，原评分不改。[逐时刻核对](mpc_check.json)

## 近期扫描与首报判断

复用了前一批 445 帧，新增 67 帧，最新 C2 为 12 月 17 日 09:00，C3 为 08:54。增量扫描共 121 帧，其中 54 帧来自旧窗口，用来跨越时间边界。19 个短窗口和两种各 4 个长窗口共 9 条轨迹通过图像初筛。做固定轨迹的 999 次时间打乱对照并检查近期报告后，剩一条需跟踪。该轨迹随后十帧的平均亮度超额为负，608 次打乱结果达到或超过原序，最后四帧无有效支持。没有足够证据推荐首报。

[近期扫描与输入哈希](recent_scan.json) · [后十帧](follow.json) · [上一批暗弱筛查](faint_screen.jsonl)

只核查了[近期报告首页](https://sungrazer.nrl.navy.mil/plain-text-reports)、[确认记录](https://sungrazer.nrl.navy.mil/confirmation_lists)和相关公开目录。近期报告匹配依赖同相机与同分钟，可能错过跨日或异步报告。公开确认存在时滞。打乱分数没有校正多重搜索。工具不会自动申报，未匹配的坐标和图册请保存在本机。

## 本地运行

在本目录用 Python 3.12。使用空目录保存每轮的输入与结果，避免混入旧窗口。以下为历史复现实验和最近一次双相机案例。网络读取公开数据，报告首页会变化，复现时可能已无原报告。

~~~sh
python -m pip install -r requirements.txt
python -m unittest
D=/tmp/lasco-review
python dual.py "$D/archive"
python external.py "$D/archive"
python sensitivity.py "$D/archive"
python mpc_check.py "$D/archive"
python replay_day.py "$D/sky"
python inject.py "$D/sky"
python forward.py "$D/sky" "$D/short"
python point.py "$D/sky" "$D/curve" --refine
python faint.py "$D/sky" "$D/dim"
python shortlist.py "$D/sky" "$D/short" "$D/curve" "$D/dim"
python casebook.py "$D/sky" "$D/short/20261215_1624_c2_1024.json" 1 "$D/dim/20261215_1218_c3_1024.json" 1 "$D/dual.html"
~~~

直接打开 dual.html 可在两个相机之间切换。对新观测，改用 `python collect.py "$D/sky" YYYYMMDD` 收集数据，再运行三种扫描和 shortlist.py。目录中至少需有 12 帧才能运行短窗口，长窗口需 28 帧。末端信号不足、重复和需要更多图像的情况会分开列出。casebook.py 参数依次为图像根目录、C2 扫描结果与排名、C3 扫描结果与排名、输出文件，排名从 1 起。
