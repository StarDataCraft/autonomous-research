# C3 连续检出实验 / C3 continuity study

[逐目标结果 / Per target](continuity.jsonl) · [八帧法 / Longer fit](longer.jsonl) · [统计 / Summary](continuity_summary.json) · [校验值 / Checksums](continuity_inputs.json)

每颗历史彗星取缓存中首个符合间隔要求的十二帧目录窗口。目标日期来自目录，自动搜索时不提供位置。前八帧和末四帧各自位置误差的中位数都要在 5 像素内才计入持续检出。低对比度组按真实位置附近 3×3 峰值的时间中位数取较低的一半，未测定星等。平移对照来自已知轨迹附近，不代表全场误报率。其他标记可能是邻近天体。探索性结果仍需独立样本。

One historical window per comet, using the first eligible cached sequence of 12 catalog observations. Dates are catalog-selected. Automated searches do not receive positions. Sustained matches require median errors at most 5 px in both the first eight and final four frames. The lower half by median local 3×3 peak at the reference positions is a contrast proxy. Translated controls around known tracks do not estimate survey-wide false alarms. Unmatched flags may include other objects. The sample is exploratory.

- **Strict** · 五帧建轨，三帧和四帧分别验证。Fit five, check three and four separately.
- **Combined** · 严格通过或七帧联合排名第一、至少五次命中、两段各两次以上且均在前 5%，前三帧局部支持至少两次。Strict or first-ranked across seven, at least five hits, at least two and top 5% per segment, and two local supports in the first verification segment.
- **Longer** · 前八帧建轨，保留曲率，后四帧验证。Fit eight, preserve curvature, validate four.
- **Seeded** · 另行提供前五帧目录位置，单独测量续查。Separate diagnostic given five catalog positions.

## 复验 / Reproduction

Run from this directory with requirements.txt installed. Use an empty cache directory. 使用空缓存目录，先安装依赖。

```sh
python replay_inputs.py restore /tmp/soho-replay
python continuity_eval.py /tmp/soho-replay > /tmp/replay.jsonl
python longer.py /tmp/replay.jsonl /tmp/soho-replay > /tmp/long.jsonl
diff continuity.jsonl /tmp/replay.jsonl
diff longer.jsonl /tmp/long.jsonl
python continuity_summary.py
```

## 结果 / Results

| 方法 / Method | 持续检出 / Sustained | 低对比度 / Lower contrast | 未匹配标记 / Unmatched flags |
|---|---:|---:|---:|
| Strict | 8/26 | 0/13 | 2/10 |
| Combined | 11/26 | 2/13 | 3/14 |
| Longer | 11/26 | 4/13 | 6/17 |
| Combined ∪ Longer | 15/26 | 5/13 | — |

并集按目录目标去重，线上计数尚未跨窗口或方法去重。仅严格标记可触发私人提醒。两种辅助方法仅观察。平移对照触发由 0/2080 增至 1/2080，不能据此估计发现概率。
The union counts distinct catalog targets. Live counts can repeat across windows and methods. Only strict flags can trigger private notifications. Secondary and longer checks run in observation mode. Translated triggers rose from 0/2080 to 1/2080. These data do not estimate discovery probability.

## 实时复核 / Live review · 2026-12-20 UTC

八帧法的一条标记通过后四帧与一帧追加观测。扩至 27 帧后，以附近 44 对亮点估计背景漂移，在第五个建轨帧锚定亮点。恒星模型命中 27/27，平均命中偏差 0.223 像素。原外推仅 17/27，平均命中偏差 0.997 像素。疑似恒星，降级。仅为单例诊断，未作为自动剔除条件。

One longer-fit flag passed four held frames and one later observation. Across 27 images, local drift from 44 peak pairs anchored at training frame five gave 27/27 hits (mean hit offset 0.223 px), versus 17/27 (0.997 px) for the original extrapolation. Likely a field star. This retrospective diagnostic is not an automatic veto. No submission.

[复核程序 / Diagnostic](star_check.py) · python star_check.py PRIVATE_ROOT PRIVATE_JSON · c3/ images and private files list plus two quadratic coefficient columns (hours from first seed).
