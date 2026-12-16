# SplitCheck · 分组交叉验证检查工具

**[下载单文件应用](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/splitcheck/index.html)** · [示例分组表](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/splitcheck/example.csv) · [测试记录](checks.txt)

同一台设备的多次读数如果同时出现在训练和验证阶段，模型可能只学会了熟悉的设备。要预测一台全新设备，先确认设备编号在训练和验证集之间没有重叠。

1. 保存 HTML 并用浏览器打开。把各行的折号和匿名组号放入两列，表头为 `fold,group`。不要放入姓名或原始特征。
2. 点击检查。只要某组出现在多个折，该组的每一行都会标记为跨折样本。遇到组数少于折数时，可下载诊断报告，无法生成完整分组。
3. 用导出 CSV 的 `row`（从 1 开始）核对原始行序，再按 `group_fold` 重新拟合模型和预处理器。原有预测不能通过直接替换折号重新利用。
4. 需要嵌套验证时，在各外折训练集内也要整组划分。用 [Foldwise 2](../blend/) 检查新预测。参见 [完整训练流程](../WORKFLOW.md)。

## What the check means

The share is the fraction of rows whose group also occurs in at least one other fold. This matters when evaluating a model on unseen groups. It cannot identify unrecorded relationships or prove every other source of leakage is absent.

The suggested partition places whole groups in descending size order into the lightest fold. Ties use first row position for groups and numeric label for folds. Given the same ordered input the result is deterministic. It aims for comparable sizes without optimizing class balance, temporal order, or the number of reassigned rows. Validate these separately. Do not use these folds for forward-looking time series.

Input accepts simple UTF-8 CSV or TSV, with no quotes. Group IDs are case-sensitive strings after trimming. Use 2–100 folds with canonical nonnegative integer labels and up to 250,000 rows. The file picker accepts up to 16 MiB. Neither the summary nor the row-wise numeric export contains the original group identifiers.

## Empirical checks

We assigned rows to five folds at random with three seeds per dataset. An independent Python grouping check measured overlap before and after reconstruction and verified row order. The same groups and row order produce one reconstructed split per dataset. Only that single split was used to retrain each model.

| Dataset | Rows affected before | Rows affected after | Smallest–largest new fold |
|---|---:|---:|---:|
| Yacht | 308 of 308 | 0 | 56–70 |
| Airfoil | 1,503 of 1,503 | 0 | 299–306 |
| Wine Quality Red | 367–408 of 1,599 | 0 | 319–320 |

[Measurements per seed](evaluation.csv) · [Retrained RMSE](measurements.txt) · [Group definitions and attribution](../blend/study/)

The example contains derived group IDs for rows sharing non-frequency settings, with seed-7 fold assignments. Source data by Thomas Brooks, D. Pope and Michael Marcolini, [Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No target values are included.

## Reproduce

The downloadable page needs no server. To modify it, edit engine.js and template.html, then run `node build.cjs`. Use Node, the [study dependencies](../blend/study/), and Python Playwright with /usr/bin/chromium for the checks.

```sh
node build.cjs --check
node test.cjs
python evaluate.py
python smoke.py
```
