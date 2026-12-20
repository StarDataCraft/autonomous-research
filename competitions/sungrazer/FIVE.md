# 五帧预警与补帧检查 / Five-frame alerts and late arrivals

[SOHO 指南 / Guide](https://sungrazer.nrl.navy.mil/soho_guide) · [历史评分 / Replay](five_results.json) · [匿名筛查 / Screen](five_live.json)

## 中文

目标是缩短目标首次可见到人工核实之间的时间。官方要求至少连续五帧可见，仍需判断真实运动和排除恒星等干扰。自动入选不能证明可见性、优先权或身份。旧实验的 114 分钟只反映曝光间隔。历史报告的时钟基准和图像实际可下载时间没有核实，不能据此估算抢先时间。

对上轮 16 个已知窗口做探索性回放。双区各用四组峰值配对，前五帧最多选十条。轨迹中位误差不超过 5 像素命中 9 个窗口，其中 7 个对后续三帧的预测全部在 5 像素内。另按三帧全部有亮峰筛选，15 条提醒中 5 条同时符合上述两项位置标准。其余轨迹不能直接定性为误报。目录选择了时段，未做独立盲测。

2026-12-20 首次扫描最近六小时内的 22 个重叠窗口，截至 05:42 UTC。19 个有三帧续查，另 3 个等待。51 条亮峰支持记录中 7 条通过平移对照（位列前 1%，且三帧信号均达标）。其中 5 条具备再后四帧，均未继续通过，另 2 条待查。18 条缓存报告的最新编号日期为 12 月 19 日，无法确认当日首报。未提交。

## English

The guide requires visibility in at least five consecutive images. A shortlist alone cannot establish visibility or priority. The earlier 114 minutes measured exposure spacing. First observed availability is an upper bound on initial publication time, not an exact release timestamp.

Of 16 reused catalog windows, nine contained a top-ten track within 5 px median error on five frames. Seven also stayed within 5 px on all three forecasts. Of 15 tracks supported by peaks on all three, five met both position criteria. Other trajectories are unlabeled.

On December 20 through 05:42 UTC, 19 of 22 overlapping C3 windows had three later observations. Of 51 peak-supported tracks, seven passed translation controls. Five failed an additional four-frame check and two lacked sufficient data. The cached report feed predates the screen. No submission.

## 私有运行 / Private use

Run from this folder with a persistent private directory. First run is a snapshot. Later runs record older filenames added after newer ones, recompute changed windows in the last six hours, and skip unchanged inputs. No scheduling or automatic submission is performed by these commands. A twice-daily launch leaves observation gaps. Keep the standard rapid.py replay for broader coverage.

~~~sh
python first_seen.py /tmp/private-c3-watch
python alert_check.py /tmp/private-c3-watch /path/to/report-page.html
python five.py /tmp/five-replay
python score_five.py /tmp/radial /tmp/five-replay
python -m unittest
~~~
