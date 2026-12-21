# Sungrazer | 彗星轨迹复核工具

[多源监测、重捕获与历史补查 / Recovery and replay](RECOVERY.md)

[监测可靠性与独立盲测 / Reliability and holdouts](RELIABILITY.md)

[恒星运动复核 / Stellar motion review](STELLAR.md)

[暗弱目标连续检出 / Faint target continuity](CONTINUITY.md)

[Telegram 私人提醒 / Private alerts](PRIVATE.md)

[十帧复核与在线监测 / Ten-frame audit and monitoring](SENTINEL.md)

[优先续查与运动复核 / Priority checks and motion review](WATCH.md)

[五帧预警与补帧检查 / Five-frame alerts](FIVE.md)

[双区域提前筛查 / Early two-zone screening](ANNULUS.md)

[低对比度彗星与跨日搜索 / Dim targets and overnight search](DIM.md)

[坐标盲测与续查 / Blind replay and follow-up](FINE.md)

[去星与暗弱彗星搜索 / Faint comet search](DEEP.md)

[星场与双相机复核 / Star field and camera matching](FIELD.md)

[轨迹可信度与自动重捕获 / Track ranking and recovery](TRUST.md)

[多目标追踪与重捕获实验 / Parallel tracking and reacquisition](BANK.md)

**Sungrazer v4 · 第四代下载 / Downloads**

| 语言 / Language | 完整研究工具包 / Research kit | 双相机交互报告 / Dual-camera review |
|---|---|---|
| 中文 | [下载 ZIP](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/sungrazer-v4/sungrazer-discovery.zip) | [下载 HTML](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/sungrazer-v4/dual-review.html) |
| English | [Download ZIP](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/sungrazer-v4/sungrazer-discovery-en.zip) | [Download HTML](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/downloads/sungrazer-v4/dual-review-en.html) |

保存 HTML 后用浏览器离线打开。Save the HTML and open it offline in a browser.

**[连续跟踪与真实背景校准](TRACKING.md)** · 逐帧预测、独立日期复测和本地监测工具。

**[双相机复核与暗弱搜索](DISCOVERY.md)** · 两种方法各保留一条候选，支持报告查重、后续帧复核与离线图册。

**[第三版 · 轨迹预测与独立时间窗验证](FORECAST.md)** — 445 帧近期扫描，附历史对照、局部图册生成器和可复现记录。

**[下载中文离线查看器](https://raw.githubusercontent.com/StarDataCraft/autonomous-research/main/competitions/sungrazer/viewer.html)** · 保存为 viewer.html 后打开。内置 SOHO-1562，可切换排名、逐帧播放或读取本机扫描结果。仅显示轨迹示意，原图复核见下方。不会报送或上传文件。

## 第二版 · 2026-12-17

在相同的 136 帧上，指定彗星第一名由 1/6 提升至 4/6，前五名由 3/6 提升至 5/6。六组均已用于开发，不能据此估计发现率。命中仍要求全序列位置误差中位数不超过 5 px。[逐组证据](results_v2.jsonl)

|目标|第一版排名|第二版排名|第二版首选误差 px|
|---|---:|---:|---:|
|732|5|1|2.154|
|1264|未命中|1|3.642|
|1312|5|1|1.466|
|1469|1|1|2.000|
|1510|未命中|2|40.392|
|1561|未命中|未命中|6.083|

1510 的第 2 名误差 1.25 px。第一名与[另一颗彗星 1509](https://sungrazer.nrl.navy.mil/sites/sungrazer/files/comet_txts/soho1509_xy.txt) 的 14 个共同时间点吻合，中位误差 0.803 px。这是事后交叉核对，不改变指定目标成绩。1264 混有 55 张 C3 与 7 张 C2，按旧 GIF 平均灰度 50 区分相机，排序后用官方标记逐帧验证。两台相机同排名的轨迹按原时间合回评分，不代表自动跨相机识别身份。

算法先减时间背景，局部归一化双尺度滤波响应，抑制重复亮点和邻近区域共同运动。七对时间锚点提出向日直线，按全序列支持度排序。11 月上半月 C2 另用 12 颗 2009–2010 年彗星的位移约束速度。该约束有利于部分 Kreutz 彗星，也可能错过其他轨道。长期直线外推会产生较大的末端误差。

### 额外验证

固定第二版后，用官方观测时间选取另外四组 2008 年 C2 图像。只统计有参考坐标的时刻，属于已知时间窗的回放。另取 2026-12-16 01:26–03:48 UTC 的 12 帧作为开发检查，只核对[报告](https://sungrazer.nrl.navy.mil/plain-text-reports)中前三个位置。参考坐标统一到左上原点，NRL 历史表用 1024 − ROW。每组随机重排 9 次帧序，保留时间网格重新搜索。[输入哈希、逐帧误差及对照分数](audit.json)

|窗口|对照位置数|首选命中|乱序得分不低于原序|
|---|---:|---|---:|
|1559|9|是，1.858 px|0/9|
|1562|7|是，1.148 px|2/9|
|1563|9|否，非 Kreutz|6/9|
|1565|12|否|7/9|
|12 月 16 日已报目标|3|是，1.315 px|0/9|

另扫描 12 月 16 日 23:00 至 17 日 01:36 UTC 共 12 帧，6/9 次乱序达到或超过实际最高分，暂不推荐报送。乱序检验不能代替真实空场误报率。后续应增加非 Kreutz 搜索、曲线拟合及按观测日隔离的空场评测。

### 复现

在本目录执行，Python 3.12。数据来自 [NRL](https://sungrazer.nrl.navy.mil/soho_guide) 与 [SOHO](https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/)。下载目录放在仓库外，原始图像不随代码发布。输出重跑文件与仓库证据对照。

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
D=/tmp/sungrazer-data
python fetch.py "$D"
python evaluate.py "$D/prior" "$D"/soho*.zip > /tmp/replay-v2.jsonl
python review.py "$D/soho1264.zip" /tmp/replay-v2.jsonl /tmp/contact.png
python audit.py "$D" > /tmp/audit.json
python scan.py "$D/recent" --prior "$D/prior" --controls 9 > /tmp/window.json
~~~

audit.py 重新扫描额外窗口，1509 交叉核对读取已保存的 results_v2.jsonl。将 window.json 拖入查看器的文件选择框。新窗口请另建目录，放入 7–24 帧 YYYYMMDD_HHMM_c2_1024.jpg，时间间隔不超过一小时。未报候选请保留在本机。

## 第一版历史基线


从 [NRL 官方练习包](https://sungrazer.nrl.navy.mil/soho_guide) 的 LASCO 图像中寻找向日移动的亮点。目标是减少人工逐帧搜索的范围。仅用于离线历史回放，无报送功能。真实发现以[项目方确认](https://sungrazer.nrl.navy.mil/confirmation_lists)为准。

## 本地试用

Python 3.12，进入本目录执行。可把 1469 换成下表其他编号。直接使用随附结果生成复核图时，可跳过 hunt.py 并将 replay.jsonl 换成 results.jsonl。

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
curl -fLO https://sungrazer.nrl.navy.mil/sites/sungrazer/files/images/sets/soho1469.zip
python hunt.py soho1469.zip > replay.jsonl
python review.py soho1469.zip replay.jsonl review.png
~~~

复核图按时间排列，青圈中心为排名第一的轨迹预测位置，每格显示原图 57×57 像素区域，放大三倍。坐标从左上角起算。即使没有彗星，算法也可能输出轨迹。

## 实验

按文件名的分钟时间排序，减去逐像素时间中位数，用两种尺度的高斯滤波之差突出点源。每个 64×64 分区最多保留四个峰。从第 1、2 帧和约四分之一处出发，与末两帧的候选构成匀速直线。限制速度 5–90 像素/小时、纵向分量绝对值超过 2、向图心净靠近超过 12 像素。按各帧最近峰的距离与强度排名投票，合并近似轨迹后取前 20。

排序完成后才读取官方位置。命中定义为各匹配帧欧氏距离的中位数不超过 5 像素，这是本项目自定标准。表中误差为前 20 条中最小的中位数，需借助标签计算，不能用来自动挑选轨迹。[逐组证据](results.jsonl) 含原包 SHA-256、逐名误差及首选轨迹。

|SOHO|帧数|首个命中排名|最小中位误差 px|
|---|---:|---:|---:|
|732|23|5|2.83|
|1312|17|5|1.75|
|1469|11|1|1.29|
|1510|16|未命中|40.33|
|1561|7|未命中|206.08|
|1264|62|未命中|12.22|

开发时查看过前五组数据。732 的早期帧漏检，加入较晚起点后从前 20 未命中改善到第 5。最后单独运行的 1264 也未达标。合计 136 帧，按整颗彗星计前五命中 3/6，第一名命中 1/6。样例均含已知目标，没有空场误报率，不能推断实际发现概率。下一步应做短窗口轨迹拼接、空场对照、已报目标去重和新数据可得性检验。

[全球参与说明](https://sungrazer.nrl.navy.mil/) · [新贡献者实名登记](https://sungrazer.nrl.navy.mil/contributors/request_form) · [首报规则](https://sungrazer.nrl.navy.mil/form_instructions) · [近期报告](https://sungrazer.nrl.navy.mil/plain-text-reports)
