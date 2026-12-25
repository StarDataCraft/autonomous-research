# They kept changing, but stopped getting better

**English** · [中文](README.zh.md) · [Technical report](docs/REPORT.md) · [Interactive page](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/emergence-lab/interactive.html) (save the file, then open it in a browser; English and Chinese)

We built a small world, dropped in 1,500 randomly made creatures and let them feed, breed and mutate on their own for up to a million steps. Nobody told them what to do. Would they keep getting better? **They did not.** They quickly learned to make a living. After that their behavior kept changing, but their ability to compete stood still.

Simulation only, done by an AI (Claude), not peer reviewed.

## Start with the film: Full House

[![The film Full House, 2 min 9 s](figures/en/film.png)](film/full_house.en.mp4)

2 min 9 s, with sound on: more bells mean more gifts, a louder bass means more creatures alive. While the picture still looks full, you will already hear it thinning. [Watch](film/full_house.en.mp4) · [Download](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/emergence-lab/film/full_house.en.mp4)

The world, bells and bass are generated step by step from one recorded simulation ([source](film/)). The explanatory animation near the start and the closing music are not.

## The story in pictures

![The life of a creature: see, think, act, breed](figures/en/01_life.png)

There is no score, and no rule says that anything is good. So whenever a behavior looks clever, we have to ask whether it helps or just happened.

## Do they keep improving?

The direct test is to freeze early creatures and later let them compete with their own descendants.

![Ancestors and descendants share a new world; count who is left](figures/en/02_contest.png)

They improved fast at first, then the gap shrank. From step 100,000 to a million we could measure no advantage.

![Share won by descendants falls from 76% towards 50%](figures/en/03_prog.png)

## Does more variety mean better evolution?

We gave every world a shadow with as many births and deaths, but decided by lottery. The lottery had about four times as many ways of living, because without weeding useless things stay. So we never count variety as evidence, only contests.

![Natural selection 5.8, lottery 22.5](figures/en/04_shadow.png)

## Will anyone share in a selfish world?

At first, giving 1 meant that the other received 2, and sharing took over. But two creatures passing gifts back and forth created energy from nothing, like a perpetual motion machine.

![Two rules for gifts](figures/en/05_pump.png)

With the loophole closed, sharing never took hold.

![Gifts per 100 encounters: 62, 0, 0](figures/en/06_coop.png)

## How does a thriving world quietly die?

We did not expect this. With gifts multiplied by 8 and young scattered widely, the world fills with creatures living on each other's gifts. Those that give less leave more young, so gifts (yellow lines) thin out while the world still looks full, until it suddenly collapses.

![Animation: yellow lines thin out, and the world dies at step 10,324](figures/en/collapse.gif)

![Numbers stay flat while giving declines](figures/en/07_collapse.png)

Of 24 such worlds, 7 died out. We rewound 14 and replayed them. Only keeping the most generous creatures saved them.

![Societies that broke down: 8, 7 and 1 of 14](figures/en/08_branch.png)

One click in the interactive page replays this in your browser.

## Does needing something mean it helps?

Someone who always drives with a navigation app gets lost without it. Someone who never used it still arrives. Memory was like that: cut it out and creatures collapse, yet populations that never had it did no worse.

![Share won by the side with memory: 95%, 24%, 37%, 41%](figures/en/09_memory.png)

## What you can rely on, and how far

![Confidence in each finding](figures/en/13_verdict.png)

With 7 actions, 3 foods and a genome of fixed length, the possibilities were limited from the start. These experiments cannot resolve differences below about 10 percentage points.

<details><summary><b>Three more findings: soil, algorithms, sparing relatives</b></summary>

**Changing the environment opened a new way to live.** Creatures learned to build soil that speeds up food growth, and the ways of living nearly doubled. When the benefit landed elsewhere, building disappeared.

![Soil building and its three controls](figures/en/10_soil.png)

**An algorithm explored best, but its star pupils could not live with others.** MAP-Elites found 139 of 144 ways to survive. Released into the real world, its picks held less than 1%.

![Ways of surviving found by each algorithm](figures/en/11_algo.png)

**Attackers spare relatives**, in all 16 runs. We supplied the sense that tells them apart; evolution connected it to restraint.

![How often attack is chosen for strangers and relatives](figures/en/12_kin.png)

</details>

## Files and reproduction

| Path | What it is |
|---|---|
| [`interactive.html`](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/emergence-lab/interactive.html) | The lab: read the story, change the rules, run controlled comparisons. One file, works offline |
| [`docs/`](docs/) | Technical report with references, and roadmap |
| [`engine/engine.c`](engine/engine.c) | The whole world in one file. Compiled natively for experiments and to WebAssembly for the browser, with bit-identical results |
| [`emlab/`](emlab/) | Python binding, recording, metrics, contests, search algorithms |
| [`experiments/`](experiments/) | Every condition (`conditions.py`), resumable runner, assays, analysis, figures |
| [`results/`](results/) | Summaries, contest results, and `runs.csv` with the final state hash of all 356 runs |
| [`film/`](film/) | The film, subtitles, and the code that records and draws it |
| [`web/`](web/) · [`tests/`](tests/) | Page source (TypeScript) and automated tests |

Needs a C compiler and Python 3.11+. Run from this folder:

```sh
pip install -r requirements.txt
./build.sh                                   # native library and WebAssembly
python3 -m pytest -q tests                   # about 10 seconds
python3 experiments/verify.py main ALL 5     # rerun a stored run and compare, about 40 seconds
```

The raw runs take about 300 MB and are not in the repository. To rebuild everything (about 4 hours on 2 cores, resumable), delete `results/*.json` first, then:

```sh
python3 experiments/run.py main && python3 experiments/run.py algos --seeds 10 && python3 experiments/assays.py main
sh experiments/queue.sh                      # everything else
python3 experiments/analyze.py && python3 experiments/figures.py
python3 web/build.py && python3 web/readme_figures.py    # needs tsc, Playwright and Chrome
```

Ask your own question in code, or in the "What if" tab of the page:

```python
from emlab import World, Config
w = World(Config(env=2, mut=0.5), seed=7)
w.step(20000)
print(w.n, w.stats()[0]["births"])
```
