# Sungrazer | 彗星轨迹复核工具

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
