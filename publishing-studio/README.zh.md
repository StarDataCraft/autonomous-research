# 教材里的公式错了，校样会告诉你错在哪、凭什么

**[上传你自己的稿子，让它批改](https://stardatacraft.github.io/autonomous-research/redpen/check/#zh)**：支持 Word、PDF、扫描件、书页照片、Markdown、LaTeX、文本和 Notebook，PDF 里的公式也会认出来核对。批改在浏览器里运行，稿子不上传。还可以再请免费模型审事实、矛盾、论证和文笔：用自己的 Gemini 免费密钥（文字会发给 Google），或者在自己电脑上跑 Qwen3.5-4B（不外传）。规则和模型都会漏，也都会误报。

[English](README.md) · **中文** · [红字校样 PDF](proof/proof-zh.pdf) · [可在 Word 里审的修订稿](proof/proof-zh.docx)

**[打开就能玩：你能找出教科书里的错吗？](https://stardatacraft.github.io/autonomous-research/redpen/#zh)**

[![红笔找错游戏](figures/play_zh.png)](https://stardatacraft.github.io/autonomous-research/redpen/#zh)

书稿的问题，最好就标在书页上：划掉错的，补上对的，旁边写明理由和依据。

![扩散模型一章的校样：协方差的根号被划掉，连乘上限由 T 改为 t，页边写着推导依据](figures/01_diffusion.png)

这一页来自一份公开的中文扩散模型教程。它把协方差写成了 √(1−ᾱₜ)·I。程序把上一行的单步公式逐步复合，得到的是 (1−ᾱₜ)·I。根号里外之差，就是标准差与方差之差。

## 还找到了什么

![变分自编码器一章的校样：两节标题互换，解码器改为编码器](figures/02_vae.png)

变分自编码器一章，编码器和解码器两节的标题互换了，还两次把编码器的输出写成解码器的。三章合计标出 22 处：更正 20 处，请作者确认 2 处。

![全部 22 处改动的清单，附小节与页码](figures/03_list.png)

## 怎么用

1. **看：**打开[红字校样](proof/proof-zh.pdf)，只收有改动的页。
2. **审：**在 Microsoft Word 里打开[修订稿](proof/proof-zh.docx)，逐条接受或拒绝。每条批注都有理由和依据。
3. **收：**`sps proof --read 返回的稿子.docx --by "姓名"`，决定记在审稿人名下。作者原稿始终不动。

程序还能核对代码、术语与图表，管理中译日，并导出 Word、LaTeX 和 PDF。样例的[日文稿](proof/japanese-draft.pdf)是未经审定的草稿。

## 有多可信

公式错误由推导脚本判定，可以重跑。文字更正由 AI（Claude）提出，**没有专家审阅过**。Word 修订稿尚未在 Microsoft Word 中实测。[评测与误报](docs/EVALUATION.md)、[限制](docs/LIMITATIONS_AND_ROADMAP.md)都写明了。

**想自己跑？** [安装](docs/INSTALL.md) · [使用说明（英文）](docs/USER_GUIDE.md)。代码为 MIT 许可；样例文本为第三方作品，按 Apache-2.0 使用，见 [NOTICE](NOTICE)。
