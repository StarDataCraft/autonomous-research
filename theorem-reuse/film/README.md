# 洗牌 / The Shuffle

**在线观看 / Watch online**：[中文](https://stardatacraft.github.io/autonomous-research/shuffle/#zh) · [English](https://stardatacraft.github.io/autonomous-research/shuffle/#en) · 文件 / files: [zh](the_shuffle.zh.mp4), [en](the_shuffle.en.mp4) · 1 min 32 s · 1080p · 请打开声音 / sound on

相关系数就是音高。把上万个定理的引用数洗牌，音几乎不变；拿掉两边共有的证明长度，音掉下去。 / The correlation is a pitch. Shuffle the citations and the note hardly moves; remove the proof length shared by both sides and it falls.

| 片中 / In the film | 数据 / In the data |
|---|---|
| 每个点 / Each dot | 一个真实定理；`syl` 那一段里是一次引用 / One real theorem; in the `syl` scene, one citation |
| 持续的长音 / Sustained tone | 当前画面的 ρ，频率 = 110 × 2^(2ρ) Hz / Current ρ on screen |
| 83 声钟 / 83 bells | 83 个著名定理，引用越多音越高 / The celebrated theorems; more citations, higher pitch |
| 洗牌的沙沙声 / Shuffle rustle | 7,000 个抽样定理换引用数的时刻 / Moments when 7,000 sampled theorems swap counts |
| 十根柱子的音 / Ten column notes | 各组的复用比例 / Share reused in each group |

背景低音和开头结尾的和弦是配乐，不代表数据。洗牌过程中 ρ 会短暂升到约 0.78，因为点正在两个位置之间移动。/ The drone and the opening and closing chords are scored, not data. During a shuffle ρ briefly reads about 0.78 because dots are between two positions.

```sh
pip install numpy pandas scipy pillow opencv-python-headless   # also needs gcc, ffmpeg and the Noto Sans CJK fonts
python3 film.py sheet out                                      # preview
python3 film.py render out                                     # both languages, a few minutes on 2 cores
python3 check_sound.py the_shuffle.zh.mp4                      # reads ρ back from the finished soundtrack
```
