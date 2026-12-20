# LASCO C3 · 2026-12-20 UTC

## 候选 B 复核

冻结截至 05:42 的轨迹。预设四帧仅 05:54 命中，06:30、06:42、06:54 均未命中。平移背景检验排 42/334，未达到至少三帧命中且排名在前 1% 的门槛。追加六帧截至 08:06 全部未命中。A 为 0/10。两条都降级，不申报。后续帧来自同一台相机，不能替代独立仪器确认。未命中也可能来自变暗或外推偏差。

## Candidate B review

Frozen through 05:42. Only 05:54 passed among four withheld C3 images. The translated-track test ranked 42/334, failing the three-hit and top 1% rule. Six exploratory frames through 08:06 added no hits. A scored 0/10. Deprioritize both. No submission. This is temporal validation within one instrument. Fading or prediction error remains possible.

[汇总及图像校验值 / Aggregates and image hashes](ten_results.json) · [NASA archive](https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/2026/c3/20261220/)

## 运行 / Run

    python -m pip install -r requirements.txt
    python -m unittest
    python sentinel.py
    python sentinel.py --loop
    python ten_check.py PRIVATE_IMAGE_ROOT PRIVATE_BATCH_JSON NRL_REPORTS_TEXT

最后一条需私有轨迹，公开文件省略坐标。默认单次，--loop 在现有电脑每次结束后等待半小时。每轮最多取最新 14 帧，分别检查最近三个八帧、十二帧窗口。前五帧拟合，接着三帧初筛，最后四帧独立复核。两组窗口起点不同，计数可能重复，不能算转化率。延迟超过三小时或数据不全会标记异常。只输出汇总，不自动申报。长期断档可能漏检。

The audit requires private tracks. Run once or use --loop on an existing host with a 30-minute pause. Each poll takes up to 14 recent images. For each of the last three endpoints, test 5+3 and 5+3+4 windows separately without refitting. Counts overlap and refer to different cohorts. Stale data (>180 min), incomplete coverage and errors yield nonzero single-run exits. No catch-up guarantee, coordinates or automatic submissions.

本地实测 / Local live run 22:38 UTC · newest observation age 32 min · 8-frame flags 3 across 3 windows · 12-frame flags 0 across 3 windows.

[GitHub Actions billing / 计费规则](https://docs.github.com/en/billing/concepts/product-billing/github-actions)

## 在线监测 / Online monitoring

[运行记录 / Runs](https://github.com/StarDataCraft/autonomous-research/actions/workflows/soho.yml) · [配置 / Configuration](../../.github/workflows/soho.yml)

每小时第 17、47 分钟计划运行，可能延迟、跳过或因公开仓库长期不活跃而被停用。仅在指定公开仓库使用标准 Ubuntu 运行器，无付费服务、密钥或上传附件。十二帧标记会在运行页产生警告，需人工查看，不推送私人消息。图像年龄含观测至归档时间，不能视为发布到告警的耗时。

Scheduled at minutes 17 and 47. Runs may be delayed, dropped or disabled after prolonged inactivity. Public repository guard, standard Ubuntu runner, no paid services, secret configuration or uploaded artifacts. Twelve-frame flags produce a workflow warning for manual inspection, without direct messages. Image age includes archive latency.
