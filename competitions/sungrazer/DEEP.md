# 暗弱彗星搜索 / Faint comet search

[输入与星场模型 / Inputs](field_audit.json) · [反投影 / Projection](curve_audit.json) · [注入和续查 / Trials](stack_trials.json)

## 中文

2026-12-17 的实时 C2 JPEG 与 09:36 UTC 文件 SHA-256 一致，尚无新帧验证原候选。NRL 查询返回 503。保留本地预测，不报送。

以 C2 前十二帧线性拟合中点为参考，测试 0 至 0.6 C3 像素/小时² 的五种向日加速度。所有路径使用相同十帧，并在 72 个角度分别取最优加速度。原方向在原始对比度图中排第 2，减去随星场移动的时间中位模板后排第 54。排名不能证明身份。该近似不等同于轨道拟合。时段比上轮四帧更长，不能直接对比。

两个不重叠的十二帧 C3 窗口各取 35 块相同位置的真实背景。注入高斯点源，宽度 σ=1 像素，速度偏离搜索网格，每档重复同一随机布局。每块仅取全速度网格最高峰，距真值三像素内计命中。下表每格分母为 70，零强度为随机位置巧合。第二种去星方案额外收紧截断范围。

|峰值增量 / Peak increment|原始 / Raw|去星 / Subtracted|去星加截断 / Tighter clip|
|---|---:|---:|---:|
|0|0|0|2|
|2|0|1|1|
|4|0|2|3|
|6|3|13|18|

最弱两档提升有限。更强截断增加随机巧合，实际搜索仍用普通去星。前一窗口最高的 20 个局部峰中，6 条在后四帧至少命中三次，1 条在再后八帧至少命中六次。该轨迹共命中 10/12，亮峰拟合速度偏差 0.64 像素/小时，但去星后在 81 条邻近平移路径中仅排第 37。两窗前二十名无符合位置和速度条件的关联。没有足够证据认定新彗星。两窗都使用同一批影像估得的背景速度，属于回放测试。

## English

The latest C2 image matched the 09:36 UTC exposure byte for byte. No independent follow-up was available. NRL returned 503. No claim was submitted.

Using the midpoint of the first twelve C2 exposures, we tested five inward accelerations from 0 to 0.6 C3 px/h² over ten shared C3 images. Each of 72 rotation angles received the same acceleration search. The candidate ranked second before subtraction and 54th after subtracting a moving temporal median. This is a local approximation, not an orbit solution. The previous four-frame run covered a different interval.

The table counts recoveries within three pixels of the strongest grid-search peak per patch. Two disjoint twelve-frame windows reuse 35 patch locations and the same off-grid simulated Gaussian sources (σ=1 px). Zero amplitude measures chance alignment. Strong clipping increases chance matches, so the real search uses ordinary subtraction. The weakest injections remain difficult.

Six of the first window's top twenty peaks received support in at least three of the following four frames. One also passed six of the next eight. It scored 10/12 with a velocity discrepancy of 0.64 px/h but ranked only 37th among 81 translated paths after subtraction. No top-twenty pair matched across windows. The drift estimate uses the shared archive. This replay does not establish discovery.

## 复现 / Replay

Use the frozen FIELD snapshot in D, with private outputs outside the repository. Append new C2 frames only for subsequent stack_follow runs. The last eight saved C2 positions define the forecast.

~~~sh
python -m unittest
python camera_scan.py "$D/c2" > /tmp/private2.json
python curved_check.py "$D" /tmp/private2.json
python deep_stack.py "$D" /tmp/early.json -12
python deep_stack.py "$D" /tmp/late.json
python stack_follow.py "$D" /tmp/early.json /tmp/late.json /tmp/private2.json
python motion_test.py "$D" /tmp/early.json
~~~
