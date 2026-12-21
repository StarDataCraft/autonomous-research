# C3 断档重捕获与补查 / C3 recovery and replay

[定时扫描 / Scheduled](https://github.com/StarDataCraft/autonomous-research/actions/runs/50737938634) · [补跑 / Dispatch](https://github.com/StarDataCraft/autonomous-research/actions/runs/50746151290) · [上线 / Deployment](https://github.com/StarDataCraft/autonomous-research/actions/runs/50749189605)

## 2026-12-21 UTC

05:48 定时扫描与 06:50 补跑均成功。后者严格提醒的轨迹在 22 帧中命中 10 帧，恒星运动模型命中 22 帧，后续一帧原预测未命中。按疑似恒星降级。20 条报告中无近邻，不能确认首报。

Scheduled scan at 05:48 and dispatch at 06:50 succeeded. The latter's strict alert fit 10/22 frames versus 22/22 under local drift, with a miss on the next exposure. Deprioritized as likely stellar. No close match in 20 reports establishes no priority.

## 数据源 / Sources

主源 [NASA JPEG](https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/2026/c3/20261221/) 缺帧或扫描失败时，独立检查 [Helioviewer JP2](https://api.helioviewer.org/) 的 C3 图像。核对相机、时间、尺寸，去重并拒绝过期数据。两者来自同一台相机，处理方式不同。备用数据单独计算，不触发 Telegram。实测截至 06:42:10 的 12 帧，严格 0、辅助 0、八帧法 2 次标记。

On insufficient primary data or scan failure, Helioviewer source 5 is checked separately. Camera, time, dimensions, duplicates and freshness are checked. The same instrument underlies both feeds. The backup is review-only. A local 12-frame JP2 run ending 06:42:10 produced zero strict, zero secondary and two longer flags.

## 验证 / Validation

[迟到帧 / Late frames](late_frames.jsonl) · [重捕获 / Recovery](gap_eval.jsonl)

每次最多补查过去八小时的六个窗口，优先最近窗口。用文件名序列摘要在工作流注释中记录进度，迟到插帧会改变摘要。同名图像内容修订无法识别。历史记录读不到时可能重复，超时积压可能漏检。补查排在实时通知之后。此次本地补查 16 个窗口，严格标记 0。

Up to six recent windows in an eight-hour horizon per poll, newest first. Workflow annotations checkpoint filename sequences. Late insertions change the key. Same-name replacements escape detection. Missing history can repeat work and backlog may expire. Replay follows live notification. Local replay covered 16 windows with zero strict flags.

断档前五帧拟合直线，断档后两帧寻找共同偏移，再用四帧独立核验。历史目录给定起点、隐藏一帧形成 84–120 分钟间隔的七例，直接外推 4/7，重捕获 5/7，两种方法在 168 个平移对照中均为零。原 192 分钟断档用自动起点重放，10 条轨迹均未通过。

Fit five frames, search a shared offset on two later frames, then test four withheld frames. With catalog seeds and one removed image, seven 84–120 minute gaps yielded 4/7 direct and 5/7 shifted recoveries. Both had 0/168 translated triggers. Replaying the original 192-minute gap with automatic seeds yielded 0/10.

    python hv_backup.py
    python reacquire.py /tmp/archive /tmp/fresh
    python gap_replay.py 2026-12-21T00:42 2026-12-21T04:18
    python -m unittest

07:12 UTC 首轮线上补查完成六个窗口，回读六个进度摘要成功。历史窗口中一次严格标记与实时窗口重叠，不能按次数认定不同天体。尚余 27 个历史窗口待轮转。

The first deployed replay processed six windows at 07:12 UTC. All six checkpoint keys were read back. One historical strict flag came from a window also covered live. Window counts do not identify unique objects. The initial backlog had 27 more windows.
