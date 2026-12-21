# C3 监测与盲测 / Monitoring and holdouts

[运行记录 / Runs](https://github.com/StarDataCraft/autonomous-research/actions/workflows/soho.yml) · [计时 / Timing](priority_timing.json) · [统计 / Results](holdout_summary.json) · [背景 / Background](control_windows.jsonl)

## 监测 / Monitoring

计划在每小时第 13、28、43、58 分钟运行。扫描失败后等待 20 秒再试一次。先查三个十二帧窗口，若有严格标记且全部窗口完整，立即进入提醒步骤。其他情况下继续辅助搜索。健康检查核对实际扫描步骤是否在 45 分钟内成功，跳过单纯的 Telegram 测试。计划间隔不能保证实际触发频率。

Scheduled for minutes 13, 28, 43 and 58. Failed scans get one retry after 20 s. Three complete 12-frame windows with any strict flag proceed directly to notification. Other runs continue research scans. The health check verifies a successful scan step in the last 45 minutes, excluding Telegram-only tests. Scheduling can slip.

SOHO-2005 同一批 14 张缓存图像单次顺序回放，优先模式 17.67 秒，完整模式 37.11 秒，均得到两次严格标记。计时不含排队、归档、下载和消息传输。并行任务可能影响耗时。

Single sequential SOHO-2005 replay on 14 cached images with concurrent system load. Priority took 17.67 s and full processing 37.11 s. Both produced two strict flags. Queueing, archive delay, downloads and delivery are excluded.

## 评估方法 / Evaluation

与前次 26 颗彗星分离。目录仅用来选择时段，预测保存后才读取真值坐标。前八帧、末四帧各自位置误差中位数都要在 5 像素内。2001–2024 取首个合格的十二帧目录窗口，6 例缺窗口，2009 与 2010 目录返回 404。2025–2040 从首个目录时刻起顺序取十二张归档图像，前后段分别需至少 4、2 个时间完全相同的参考点。未匹配标记可能来自其他天体。十个历史背景窗口没有触发，样本不足以估计长期误报率。

Separate from the prior 26 comets. Catalog times select the windows. Predictions are saved before reading reference positions. Median error must be at most 5 px in both frames 1–8 and 9–12. IDs 2001–2024 use the first eligible catalog window. Six lacked a window and catalogs 2009 and 2010 returned 404. IDs 2025–2040 use 12 consecutive archive images from the first reference time, requiring at least four early and two late exact time matches. Unmatched tracks may include other objects. Ten historical background windows yielded no flags, too few to estimate long-run false alarms.

## 复验 / Reproduce

Run from this directory with Bash and installed requirements. 本地准备依赖后运行。

    python monitor_health.py
    python catalog_holdout.py /tmp/held21 {2001..2024}
    python consecutive.py /tmp/held21 {2025..2040}
    python timing_replay.py /tmp/held21/2005.json
    python holdout_report.py
    python -m unittest

本地输出含历史轨迹。公开结果只列清单、校验值与汇总。统计脚本读取已提交的两份 JSONL。Local predictions include historical tracks. Public files contain manifests, checksums and scores. The summary reads the two committed JSONL files.

## 提醒决策 / Alert decision

| 规则 / Rule | 目录命中 / Catalog | 连续命中 / Consecutive | 标记窗口 / Flagged windows | 未匹配轨迹 / Unmatched tracks |
|---|---:|---:|---:|---:|
| 严格 / Strict |4/16|2/12|7|1|
| 全部 / All |5/16|3/12|22|28|
| 严格加移动 / Strict plus moving |5/16|3/12|10|3|

两组的取帧不同，分别报告检出。严格加移动是探索性筛选，保留所有严格标记，再纳入判为 moving 的辅助标记。新增三次窗口提醒中两次匹配指定彗星，一次未匹配。每窗口计一次，不等同于全天消息量。Telegram 继续使用严格规则。

The two sampling methods are reported separately. The exploratory moving extension keeps all strict flags and adds auxiliary tracks labeled moving. Two of three extra windows matched their catalog targets. One did not. Window counts do not estimate messages per day. Telegram remains strict.

[目录结果 / Catalog rows](catalog_holdout.jsonl) · [连续观测 / Consecutive rows](consecutive.jsonl) · [输入 / Inputs](holdout_inputs.json)

## 2026-12-21 UTC · 观测断档 / Archive gap

C3 在 00:42 至 03:54 出现 192 分钟空档。C2 也有同长度空档。按事后归档回放，五个可补窗口中一条严格标记符合恒星运动。历史补查仅输出统计。原失败运行未保留具体原因，无法确定当时的归档状态。

C3 had a 192-minute gap from 00:42 to 03:54. C2 showed the same duration. Five eligible retrospective windows produced one strict flag consistent with stellar drift. The original failure lacked a detailed diagnostic, so the archive state at that instant remains unknown.

[补查 / Replay](gap_replay.jsonl) · [云端等待记录 / Waiting run](https://github.com/StarDataCraft/autonomous-research/actions/runs/50730759874)

工作流锁定当轮图像清单。间隔超过 60 分钟后重新计数。低于 8 帧等待，8–11 帧仅预览，12 帧开始正式扫描，14 帧才有三个完整窗口可推送。超过 180 分钟的图像视为过期。健康检查只认可正式扫描步骤成功。

Each poll freezes its image list. After a gap over 60 minutes, wait for eight frames, preview at 8–11, scan at 12, and require 14 for three alert windows. Data older than 180 minutes are stale. Only a successful scan step refreshes scan health.

    python gap_replay.py 2026-12-20T23:42 2026-12-21T04:47
