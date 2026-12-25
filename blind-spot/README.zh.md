# 当所有假设都错了

[English](README.md) · **中文** · [研究简报（英文）](reports/briefing.md) · [交互网页](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/blind-spot/interactive.html)（保存文件后用浏览器打开）

研究者常挑“最能区分各个假设”的实验来做。在我们的模拟中，这样做更容易选出对的假设，却**更难发现“没有一个是对的”**。结果仅来自模拟，由 AI（Claude）完成，未经同行评审，新颖性评估也不完整。

![总览：试验堆在少数条件上，偏差没有被发现](figures/zh/01_overview.png)

![检出率从 31% 降到 23%，自信而没有警报的误判从 20% 升到 36%](figures/zh/02_result.png)

![假设重新调参，贴合少数测过的条件，把错误吸收掉](figures/zh/03_cause.png)

![预留四分之一试验，可以补回部分损失](figures/zh/04_remedy.png)

![五步流程，以及批评程序对 11 次实验的判定](figures/zh/05_process.png)

## 复现

需要 Python 3.11 以上和 C 编译器（gcc 或 clang）。在本文件夹中运行：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock && pip install -e '.[test]'
pytest              # 约 30 秒
prl verify          # 核对记录链和证据文件
prl demo            # 几秒钟看到主要现象
prl reproduce c5b   # 重新模拟一次实验并比对，双核约 2 分钟
```

实验配置在 `configs/`，原始结果在 `results/`，知识库在 `knowledge/records.jsonl`。实验室的组成、使用方法和已知局限见 [README.md](README.md)。
