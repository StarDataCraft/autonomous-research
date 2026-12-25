# 满员 / Full House

[中文版](full_house.zh.mp4) · [English version](full_house.en.mp4) · 2 min 9 s

What you see and hear is one stored run (gifts worth 8 times their cost, young scattered, seed 5), recorded step by step.

| In the film | In the simulation |
|---|---|
| Dot | One creature, in its real cell |
| Gold to blue | How often its genome gives in the 16 standard test situations that include a neighbor |
| Bright lines | Gifts between neighbors, smoothed over a few frames |
| Bell density | Gifts per step. Pitch and position come from the cell of a real gift |
| Bass loudness | Number alive |
| Two worlds side by side | The same saved state at step 7,000, unchanged and with only the most generous quarter of genomes (mutation off). Left ear, left world; right ear, right world |

The opening rules animation, the thuds for the seven extinct worlds and the closing notes are composed. Playback speed varies: steps near the collapse are slowed down.

```sh
pip install numpy pillow opencv-python-headless      # also needs ffmpeg and the Noto Sans CJK fonts
python3 film/capture.py data.npz                     # about 1 minute
python3 film/render.py data.npz out sheet            # preview
python3 film/render.py data.npz out film             # 1080p, about 10 minutes on 2 cores
```
The files here are 720p copies.
