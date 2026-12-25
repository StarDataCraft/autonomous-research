# Shuffle check · 洗牌检查

一条命令，看你的相关是真的，还是公式自带的。/ One command that tells you whether a correlation is real or built into the formula.

![真实数据 0.774，打乱后 0.772，去掉共有部分 −0.062](example.zh.svg)

## 中文

如果“得分”和“结果”里含有同一个量，它们天然就会相关，哪怕你真正关心的那部分完全是随机的。比如：

| 得分 | 结果 | 两边共有 | 应该打乱 |
|---|---|---|---|
| 证明长度 ÷ 陈述长度 | 引用数 × 证明长度 | 证明长度 | 引用数 |
| 单价 | 单价 × 销量 | 单价 | 销量 |
| 人均论文数 = 论文 ÷ 人数 | 论文 × 篇均引用 | 论文 | 篇均引用 |

```sh
pip install numpy
python shuffle_check.py ../results/viz_mathlib.csv.gz --score "P/S" --outcome "n*P" --shuffle n --lang zh --svg out.svg
```

换成你自己的 CSV 和列名即可。表达式支持 `+ - * / **`、括号和 `log()`。数据不会离开你的电脑。

**怎么读：** 看“超出部分”，不要看原始相关。样本很大时，微小的差别也会有很小的 p 值，所以还要看大小。“打乱后也能得到同样的相关”只表示没有看到证据，不等于证明没有关系。

**不适用：** 各行互相不独立（时间序列、同一人多次测量），或者要打乱的量本来就受共有量影响，需要另外设计检验。

## English

If a score and an outcome contain the same ingredient, they correlate even when the part you care about is random. Examples:

| Score | Outcome | On both sides | Shuffle |
|---|---|---|---|
| proof length ÷ statement length | citations × proof length | proof length | citations |
| price | price × units sold | price | units sold |
| papers ÷ staff | papers × citations per paper | papers | citations per paper |

```sh
pip install numpy
python shuffle_check.py ../results/viz_mathlib.csv.gz --score "P/S" --outcome "n*P" --shuffle n --svg out.svg
```

Swap in your own CSV and column names. Expressions accept `+ - * / **`, parentheses and `log()`. Your data stay on your machine.

**Reading it:** judge by the excess, not the raw correlation. In large samples tiny differences get small p-values, so look at the size too. "Shuffled data give the same correlation" means no evidence was seen, not proof that no relation exists.

**Not suited to** rows that depend on each other (time series, repeated measurements), or cases where the shuffled quantity is itself driven by the shared one. Those need a different test.

## 测试 / Tests

`pip install pytest scipy && python -m pytest`：公式自带的相关能被识别；正向和反向的真实关系都能查出；200 组无关数据的误报率约为设定的 5%。 / Built-in correlations are flagged, real links of either sign are found, and the false-alarm rate on 200 unrelated datasets is consistent with the nominal 5%.
