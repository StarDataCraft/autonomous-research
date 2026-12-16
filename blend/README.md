# Foldwise 2 · 模型融合实验室

[下载单文件应用](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blend/index.html) · [示例 CSV](sample.csv) · [验证记录](checks.txt) · [实验输出](results.txt)

保存 index.html 后用浏览器打开。先试合成示例，再导入未加引号的数值 CSV。每行依次为折号、目标、A 和 B 的折外预测，表头为 `fold,y,a,b`。请先按样本 ID 对齐两组预测并确保折划分一致。下载的 JSON 含汇总指标、各折权重与误差，不含原始行。

## 复核外部权重

下载 [五列示例](study/yacht.csv)，导入后应显示外部权重、308 行和 RMSE 1.0651。第五列 w 是模型 A 在该外层折使用的权重，取值 0 到 1，同折内必须一致。工具直接使用这些权重，无法判断拟合时是否发生泄漏。推荐用 [嵌套验证脚本](study/transfer.py) 生成。四列模式会重新估计权重。

JSON 仅含汇总和折级统计。逐行 CSV 则保留原顺序，含标签、预测、权重和残差（真实值减融合预测），请妥善保存。各折胜负均相对全局 RMSE 更小的同一个单模型计算，平局不计胜。

[四个公开数据表的分组验证与复现实验](study/)

## Four-column diagnostic

For each held-out fold, fit a convex combination on all other rows. With d = A − B, the weight on A is the dot product of d and (y − B) divided by d · d, clipped to [0,1]. Identical training predictions use 0.5. RMSE pools all held-out squared errors before taking the square root. The full-data weight is for future inference only.

## When a small gain disappears

On the [scikit-learn diabetes regression dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset), the seed 7 sample suggests a small gain over Ridge (54.9572 vs 54.9649). Other folds' base models may already have trained on labels from the held-out fold. To measure the whole procedure, we refit both models inside each outer training partition, learned weights from four inner folds, and evaluated on the untouched outer fold.

| Outer 5-fold seed | Ridge | Extra Trees | Equal | Nested blend |
|---|---:|---:|---:|---:|
| 7 | 54.965 | 58.089 | 55.370 | 55.098 |
| 17 | 55.083 | 57.341 | 55.151 | 55.309 |
| 27 | 54.904 | 58.252 | 55.588 | 55.208 |
| Mean RMSE | 54.984 | 57.894 | 55.370 | 55.205 |

Keep Ridge for this benchmark. The three splits reuse 442 observations. They do not establish significance or isolate the cause of the reversal. [Follow-up on unseen groups](study/) keeps the same model settings.

## Reproduce

Run inside this directory with Node and Python (versions in results.txt for NumPy and scikit-learn). The browser smoke test uses Python Playwright and Chromium at /usr/bin/chromium with offline HTML injection.

```sh
node check.cjs
node property-check.cjs
python experiment.py
python smoke.py
```

The seeded property check compares four-column pooled RMSE against an independently written formula across 120 synthetic datasets with uneven folds, and checks row-order invariance. It does not establish that input predictions are leak-free.
