# 低对比度彗星与跨日搜索 / Dim targets and overnight search

[历史结果 / Historical results](dim_results.json) · [观测复核 / Window audit](rapid_results.json) · [NASA](https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/)

## 中文

旧整数网格的速度上限是每小时 14 像素。1813 的目录直线拟合速度约 14.8，1881 约 9.5。扩大速度范围本身不能解释全部漏检。本轮先按每小时 2.778 像素水平漂移减去星场模板，在距图心 110–325 像素区域把初始配对从三组扩展至八组。速度范围 4–17 像素/小时，保留原有向内运动限制。三项改动一起测试，单独贡献尚不清楚。

沿用前十二帧、轨迹位置误差中位数不超过五像素的标准。15 例开发集前十从 13 提至 15，首位从 11 提至 12。1813 和 1881 排第 2、7。冻结版本 a55a154 后，用原定 14 个新编号独立复测，1908、1913、1917、1918 下载出现 404，1930 仅八帧。其余九个窗口前十命中 5 个，首位命中 3 个。按原定义对比度低于 3 的三颗中，仅 1909 命中，1911、1916 漏掉。目录提供时间，坐标仅评分时使用。窗口可能重叠，不能外推为天空发现率。

根据 12 月 19 日归档原有 103 个 C3 文件重建截至 23:06 UTC 的窗口，初筛复现一条候选。后续六帧仅两帧支持，平移对照排名从 1/334 降至 67/334。缓存中 18 条报告无同刻近邻，覆盖不完整，不能认定首次发现。跨午夜截至 12 月 20 日 C3 00:18、C2 00:24 的完整窗口均未触发。之后有超过四小时的缺口（C2 恰好四小时），截至 C3 04:30、C2 05:00 分别只有 1 和 4 帧。独立分段等待，未报送。

## English

The revised search subtracts a moving stellar template, uses eight instead of three peak pairs and searches radii 110–325 px. These changes were tested jointly. With a 12-frame median error threshold of 5 px, top-ten recovery rose from 13 to 15 on 15 development objects. First place rose from 11 to 12. Previously missed 1813 and 1881 ranked second and seventh.

After freezing a55a154, 9 of 14 new catalog IDs yielded usable windows. IDs 1908, 1913, 1917 and 1918 encountered HTTP 404. ID 1930 had eight frames. Top ten recovered 5/9 and first place 3/9. Only 1909 of three low-contrast objects passed. Times select windows, coordinates only score them. These are historical retrieval results with potential overlap.

The reconstructed December 19 C3 screen ending at 23:06 UTC produced one flag. Support fell to 2/6 on later frames and the translated-path rank dropped from 1/334 to 67/334. No matching entry in 18 cached reports establishes no priority. Both complete overnight windows were negative. A four-hour or longer gap leaves only one C3 and four C2 exposures in the latest segments. No submission.

## 本地运行 / Local use

Run from this directory. Keep images, predictions and reports in private storage. Use a dedicated cache for each observing day. The scanner checks the latest complete segment first, reuses matching input hashes and splits gaps over one hour. The scheduled cadence is unchanged.

~~~sh
python -m unittest
python rapid.py /tmp/private-lascolive
python window_check.py /tmp/private-lascolive /path/to/current-nrl-report-page.html
python dim_holdout.py /tmp/new-ids
python dim_score.py /tmp/new-ids /tmp/scored-ids
~~~
