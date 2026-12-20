# 优先续查与运动复核 / Priority checks and motion review

> [后续十帧复核已完成，A 与 B 均未通过。Follow-up complete. Neither track passed.](SENTINEL.md)

[测试记录 / Evidence](watch_audit.json) · [历史运动 / Catalog motion](physics_results.json)

## 中文

12 月 20 日 05:42 UTC 截止的两条原候选，沿前五帧预测外推。唯一新增的 05:54 图像中，A 未命中、B 命中。18 条可解析报告未匹配，覆盖不足以判断首报。尚待各三帧，未提交。原始坐标和续查轨迹保存在私有目录。

把局部复核移到全场搜索之前。三次同一缓存帧的复核中位耗时 0.0894 秒，减少前置搜索等待约 1.767 秒。一次含本地缓存检查、落盘的运行耗时 0.149 秒。未测得实际发布到通知时延。五分钟轮询模式仅在进程存活时运行，定时任务保持东京时间 00:00、09:00，提醒输出到本地文件及终端。

近太阳近抛物线模型采用每像素 40500 公里，投影日心距给出保守逃逸速度，留 15% 余量和每秒 32 公里观测者速度。再以太阳引力加速度估算轨迹相对端点连线的最大偏离，加入每点 2 像素定位余量。只作复核排序，不作轨道确认。31 颗已知彗星前八个目录点均未触发速度上限，弦偏离规则标记 2 颗，同时标记全部 31 个中段逆序的人工对照。目录点与实测亮峰噪声不同。200 条真实搜索轨迹均未触发速度或星场共移标记，未证实降低实际误报率。

## English

Of the two original tracks ending 05:42 UTC on December 20, only B had peak support at 05:54. Three more exposures are needed for the four-frame control test. No match in 18 parsed reports establishes no priority. No submission.

Priority evaluation now precedes the wide search. Three cached replays gave a median 0.0894 s for both tracks and avoided a median 1.767 s preview delay. These exclude archive publication and polling delays. Alerts are local. Optional five-minute checks run only while the process is alive.

The near-Sun screen uses a projected parabolic speed bound at 40,500 km/px, 15% margin and 32 km/s observer allowance. A second diagnostic bounds chord deviation with solar gravity and 2 px per-point tolerance. Of 31 catalog tracks none exceeded the speed limit, two exceeded the chord tolerance, and all 31 synthetic middle-order reversals were flagged. None of 200 real shortlist entries triggered the speed or shared-motion gates. These flags do not establish orbits or a real-world false-alarm reduction.

## 私有运行 / Private workflow

From this folder, use persistent private storage. Check existing locked batches before new searches. A five-minute polling example is optional. Do not run concurrent writers on the same cache.

~~~sh
D=/tmp/first20
python first_seen.py "$D"
python lock_watch.py "$D" /tmp/locks20
for batch in /tmp/locks20/*.json; do
  [ -f "$batch" ] && python fast_watch.py "$D" "$batch"
done
python -m unittest
~~~

To recheck a single batch, use fast_watch.py with the same arguments and optionally --checks 12. The first check is immediate. Checkpoints suppress repeat processing. No automated external delivery. If missing, reconstruct the original batch with the eight C3 frames from 04:18 through 05:42 UTC on 2026-12-20 in an isolated directory, use five.preview on the first five and five.extend on all eight, save inputs and verified rows as a first_seen window, then run lock_watch before adding later frames. Reject a reconstruction unless it returns the same two control ranks 1 and 3. After the six-hour horizon, stop extrapolating.
