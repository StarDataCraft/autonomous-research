StarDataCraft | Offline regression tools

解压后双击 HTML 文件。两个示例来自不同的数据集，请分开试用。

1. 用 SplitCheck.html 导入 split-input.csv。预期 1,503 行，106 个组全部跨折。
   下载的 CSV 不含组名。用新折号重新训练，不能直接替换旧预测的折号。
2. 用 Foldwise.html 导入 blend-input.csv。预期 308 行，外部权重模式，RMSE 1.0651。
   第五列是外层验证折对应的 A 权重。工具直接使用这些值，无法检查其拟合过程。
3. 连接两个工具的 Python 训练方法和源码
   https://github.com/StarDataCraft/autonomous-research/blob/main/WORKFLOW.md

Extract the ZIP and open either HTML file locally. No installation is required.
The two examples are independent. Use split-input.csv with SplitCheck and
blend-input.csv with Foldwise. Retrain your models on new folds before scoring.

Data attribution (UCI, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/)
- Airfoil Self-Noise, Thomas Brooks, D. Pope and Michael Marcolini
  https://doi.org/10.24432/C5VW2C
  Derived grouping IDs and folds, no original measurement values.
- Yacht Hydrodynamics, J. Gerritsma, R. Onnink and A. Versluis
  https://doi.org/10.24432/C5XG7R
  Targets with added fold IDs, predictions and weights.
