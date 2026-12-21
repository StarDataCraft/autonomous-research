# 恒星运动复核 / Stellar motion review

[原始规则 / Initial](stellar_initial.jsonl) · [目录与八帧搜索 / Catalog and longer](stellar.jsonl) · [五帧搜索 / Strict and secondary](strict.jsonl) · [后续帧 / Follow-up](stellar_follow.json)

三条十二帧搜索路径都在第 5 帧锚定附近亮点，用首尾帧局部亮点配对估算恒星漂移。至少需要 12 个不同的末帧匹配点。恒星预测命中至少 11 帧，平均偏差至多 0.8 像素，且多命中至少两帧或命中不少于原轨迹并改善至少 0.3 像素，才进行位移检查。总位移差超过两个 2.5 像素搜索半径加像素取整余量时，标为可能重叠。严格提醒保留，遇到疑似恒星或重叠时给 Telegram 添加提示。

All three 12-frame paths anchor a nearby peak at frame five and estimate local drift from endpoint pairs with at least 12 distinct final peaks. A stellar fit needs 11 hits, mean hit offset at most 0.8 px and either two extra hits or at least the forecast hit count with 0.3 px improvement. Displacement disagreement above 5 + √2 px suggests overlap, allowing two search radii and rounding. Strict alerts include a caution for stellar or overlapping fits.

| 回放 / Replay | 移动 / Moving | 不明确 / Ambiguous | 重叠 / Overlap | 疑似恒星 / Stellar |
|---|---:|---:|---:|---:|
| 目录 / Catalog |22|2|2|0|
| 严格 / Strict |10|0|0|0|
| 辅助 / Secondary only |0|4|0|0|
| 八帧 / Longer |15|0|2|0|

初版误标两条目录轨迹。依据同一批样本增加位移检查后，重新运行所有初版疑似恒星案例。两条未匹配严格标记仍属移动，未证明实际误报率下降。手动复核的实时案例以 41 对亮点估计漂移，随后五帧恒星预测命中五次，曲线预测命中一次。仅最后四帧在前次分析时尚未使用。

Two catalog tracks initially looked stellar. The displacement rule was developed on this sample and all initial stellar cases were rerun. Both unmatched strict flags still look moving. A lower operational false alarm rate remains unproven. In the private live case, 41 local pairs gave five subsequent stellar hits versus one curved hit. Only the last four frames were new since the prior review.

按 [复验说明 / Replay setup](CONTINUITY.md) 准备缓存后运行 / After cache setup run

    python strict_eval.py /tmp/soho-replay
    python stellar_eval.py /tmp/soho-replay
    python stellar_follow.py PRIVATE_ROOT PRIVATE_JSON
