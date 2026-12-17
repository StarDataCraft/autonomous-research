# 暗弱彗星连续跟踪与背景校准

用前 12 帧生成最多十条轨迹。每一步先把上一帧的位置、速度修正量叠加到初始轨迹，保存预测，才读取当前图像。在预测点附近寻找对比度峰，按距离惩罚，信号足够强时更新下一步的位置和速度。位置修正使用残差的 65%，速度修正受限，信号不足时速度修正衰减。所有位置误差均按读图前的预测计算。

## 已知目标

同一批六个 C3 历史窗口用于开发，目录提供时刻，坐标仅用于计分。以下为初始排名第一的轨迹，误差为所有后续帧的中位距离（像素）。改变了初始窗口长度，不直接与此前的后四帧实验比较。

|SOHO|预测帧数|固定外推|在线更新|5 px 内帧数变化|
|---|---:|---:|---:|---:|
|1786|16|328.95|325.58|0 → 0|
|1787|16|189.88|196.29|0 → 0|
|1793|8|3.77|1.60|5 → 8|
|1795|6|3.57|2.08|4 → 6|
|1798|16|4.72|1.48|9 → 16|
|1799|7|82.15|84.48|0 → 0|

总体 18/69 → 30/69 帧。三条初始选对的轨迹改善，另外三条未能重新捕获目标。使用下述背景筛选后，只有 1793 和 1798 保留了匹配的首选轨迹；1795 被漏掉。筛选也会放行其他位置的候选，不能直接用于报送。

## 真实背景对照

从 [SOHO 确认记录](https://sungrazer.nrl.navy.mil/sites/sungrazer/files/confs/all_confirmations.txt) 和 [STEREO 记录](https://sungrazer.nrl.navy.mil/sites/sungrazer/files/confs/STEREO_Confs.txt) 未见对应 C3 确认观测的日期中选取 2010 年 2 月与 3 月时段。每个日期只取最早 18 张 1024 像素 C3 JPEG。2 月 3 日目录返回 404，4 日只有 4 帧，均排除。最终 18 个不重叠窗口共 324 帧。未确认记录可能不完整，恒星、行星、未标注目标及仪器伪影均可能存在，因此报告的是窗口触发率，不能视为已知纯空场的绝对误报率。

每个窗口任一候选过关即计一次。前四个预测时刻至少三次出现近邻亮峰，再要求接下来两次都有支持。新增背景筛选把六帧依次放在每个预测位置上比较，扣除同位置时间中位数，要求至少四帧超额大于 1、平均超额至少 1.2。背景筛选在第六次预测后执行，不反馈到前面的位置预测。

|窗口组|四帧初筛|六帧连续支持|再扣背景|
|---|---:|---:|---:|
|2 月开发|7/8|6/8|0/8|
|3 月固定阈值复测|10/10|7/10|2/10|

3 月触发率从 70% 降至 20%，样本较少，2/10 的 Wilson 95% 区间约 5.7%–51.0%，且相邻日期可能相关。3 月 1 日和 3 日的两条轨迹再向后直线外推十帧，最后四帧分别仅有一帧和零帧达到对比度要求。两者都不推荐报送，不能据此推断误报率为零。

同一规则重扫已有 2026 年 12 月 16–17 日 C3 缓存的最近 60 张图像，5 个重叠窗口均未通过最终筛选，末帧为 17 日 08:54 UTC。没有新增观测或新发现声明。

[分窗口证据](persistence.jsonl) · [续查结果](continued.jsonl) · [近期回放](watch.jsonl) · [对照及续查图像 SHA-256](quiet_hashes.json)

## 本地运行

在本目录安装 requirements.txt，使用 Python 3.12。外部目录包含历史图像与未公开候选，保留在本机。下载失败会导致窗口缺失，请核对下载日志和结果行数。

~~~sh
D=/tmp/lasco-track
mkdir -p "$D"
python external.py "$D/archive" > "$D/external.jsonl"
python quiet.py "$D/quiet"
python seeds.py "$D/archive" "$D/quiet" > "$D/seeds.jsonl"
python persistence.py "$D/archive" "$D/quiet" "$D/seeds.jsonl" > "$D/results.jsonl"
python extend_check.py "$D/quiet" "$D/seeds.jsonl"
python tracking_demo.py "$D/archive" "$D/1798.html"
python -m unittest
~~~

使用 collect.py 下载其他日期后，运行 `python monitor.py 图像根目录 新输出目录`。输入根目录下需要 c3 子目录。程序按 18 帧窗口、9 帧步长输出统计和通过筛选的本地图册，跳过相邻间隔超过一小时的窗口。报告查重和跨相机核对仍需另做。

## 六小时续查 / Six-hour follow-up

`follow.py` 只使用锁定轨迹末帧之后六小时内的观测（含六小时边界）。若该窗口内不足十帧且后续观测已超过六小时，返回 `expired`；没有足够后续数据时返回 `waiting`，不能将缺测解读为不支持。该限制只约束此脚本，不保证其他扫描器自动继承，也不代表天体确认。

`follow.py` limits the next ten exposures to six hours after the locked track, inclusive. It returns `expired` if later observations extend beyond that window but fewer than ten fall inside it; otherwise insufficient observations remain `waiting`. This does not establish an object identity, and other scanners must enforce their own time bounds.
