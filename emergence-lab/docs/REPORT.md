# Novelty without progress: what a small artificial world does and does not invent

*Emergence Lab research report, 25 December 2026. This is the technical report; the [README](../README.md) tells the same story in plain language with pictures. Written by an AI (Claude), simulation only, not peer reviewed. Every number comes from `results/summary.json`, which `experiments/analyze.py` rebuilds from stored runs.*

## Summary

We asked when a population of simple organisms keeps producing new adaptive behavior instead of settling. We built a two-dimensional world with evolvable neural controllers and ran 88 main runs, 60 search-algorithm runs, 144 cooperation runs, 56 follow-up runs and 8 runs of one million steps.

1. **None of our conditions was open-ended.** Later populations beat earlier ones at first, but the advantage faded in every condition. Between steps 100,000 and 1,000,000 we measured no improvement (win share 0.54, 95% interval 0.44–0.66 in the bare world; 0.52, 0.37–0.68 with every mechanism on), although new behaviors kept establishing themselves at more than ten times the neutral rate.
2. **Raw diversity and complexity rewarded noise.** A neutral shadow population, with the same births and deaths but no selection, was four times as diverse (22.5 against 5.8 effective strategies) and had twice as many working brain units (3.4 against 1.7).
3. **Search algorithms explored but did not prepare organisms for an ecology.** MAP-Elites found 139 of 144 niches and fitness selection 45. Finalists of all six algorithms held at most 1% of the world against populations that had evolved among competitors.
4. **Sustained sharing needed two things: a benefit that created energy, and offspring staying nearby.** Where the benefit had to come from local food, sharing never evolved. With scattered offspring, gift economies formed and then often destroyed themselves; 7 of 24 worlds went extinct.
5. **Changing one's surroundings opened a niche only when the change stayed local.** Soil building raised diversity beyond what a larger population explains. Leaving edible byproducts did no more than the same food supplied from outside.
6. **Depending on a capacity is not the same as gaining from it.** Removing memory crippled organisms, yet populations that never had memory did as well or better.

## 1. The world

**Programmed rules.** A 64 × 64 torus holds two foods, A and B, that regrow in patches of fixed average productivity. Temperature varies by latitude. Each organism pays for living, moving, sensing, weapons, armor, brain units and signaling. When its energy passes an inherited threshold and a free cell exists, it breeds. Nothing else is rewarded. Death comes from starvation, attack, age or chance.

**Genome.** 258 numbers: 13 used trait genes (diet split over three foods, sight range, speed, breeding threshold, share given to offspring, preferred temperature, weapon, armor, two tags, memory speed), 8 on/off switches for brain units, and the weights of a small neural network with 18 inputs, 7 actions, a signal output and two memory registers. Diet efficiency is the share to the power 1.5, so generalists pay a price. Founders are random genomes with two brain units on. There is no recombination, because nothing in the questions required it.

**Mechanisms, each with an off switch.** Attack, sharing, signals, memory, byproducts (eating leaves a third food), soil building (raises local regrowth), seasons, shifting food patches and climate, and offspring dispersal.

**One engine.** The same C file runs the experiments natively and the browser lab through WebAssembly. A test confirms bit-identical states.

## 2. Measurement

| Measure | Definition |
|---|---|
| Strategy | Seven-part code from a common-garden test: every genome answers the same 32 artificial situations. Diet class, roams, attacks, shares, builds, decisions change with memory, decisions change with signals |
| Strategy diversity | Exponential of the Shannon entropy of strategy codes, 400 organisms sampled |
| Behavior | The full 32-answer decision table plus diet class |
| Established | At least 5% of the population in two consecutive records, 1,000 steps apart |
| Working brain units | Active units whose removal changes at least one of the 32 decisions |
| Neutral shadow | For every birth in the world, a random shadow genome is copied and mutated; for every death, a random one is removed |
| Relatedness | Differences in a 64-bit neutral marker in which one random bit flips per birth |
| **Adaptive** | Decided only by competition: two genome pools share a fresh map with mutation off, and we record the final share. 0.5 means no advantage |

The shadow follows Bedau, Snyder and Packard [1], and the filtering of short-lived variants is in the spirit of the MODES toolbox [2]. Intervals are 95% bootstrap intervals over seeds. P values come from permutation tests with the seed as the unit; they are not corrected for multiple comparisons.

## 3. Results

### 3.1 Why evolution stagnated (Experiment 1)

![Diversity and complexity against the neutral shadow](../figures/fig1_shadow.png)

Selection made populations *less* diverse and controllers *simpler* than drift did. Any claim of emergence resting on rising diversity or complexity would have favored the population with no selection at all.

![Later against earlier populations](../figures/fig2_fossils.png)

In the fossil assay the later population usually won early (10,000→25,000 steps: 0.56–0.94 across conditions). From 75,000→100,000 steps the share was 0.36–0.60, and only two of eleven intervals lay above 0.5, both of them controls with a third food. The million-step runs show no further gain.

![Million-step runs](../figures/fig7_long.png)

New decision tables kept establishing at 21 per 100,000 steps in the bare world over the last 300,000 steps, against 1.8 in the shadow. New *strategies* did not: about 11 appeared in the first tenth of the run, then fewer than one per tenth. So turnover continued while competitive ability stood still.

**Changing environments did not prevent this.** Seasons increased turnover (0.63 against 0.36, p = 0.0002) but lowered diversity (4.0 against 5.8, p = 0.0006). Shifting worlds did not differ clearly from the fixed world on diversity (p = 0.10). Coevolution with attack started an arms race (weapon and armor genes 0.18 and 0.17, against 0.01 in the bare world) without raising diversity (p = 0.52).

*Interpretation, not proven:* the space of effective strategies is small and is filled early; afterwards selection mostly swaps variants that perform alike. A closed list of foods and actions would produce this. We did not enlarge that list, so this remains a hypothesis.

### 3.2 Novelty search and quality-diversity (Experiment 2)

![Search algorithms](../figures/fig3_algorithms.png)

Every algorithm received 50,000 evaluations of one organism living alone in the same two worlds, with the same genome and mutation. Ten seeds each.

| Algorithm | Viable niches of 144 | Best net energy | New niches in last quarter |
|---|---|---|---|
| MAP-Elites [4] | 139 | 99 | 1.2 |
| Novelty, viable only | 136 | 71 | 1.0 |
| Random genomes | 78 | 40 | 10.0 |
| Novelty search [3] | 59 | 39 | 14.2 |
| Fitness | 45 | 96 | 0.5 |
| Drift, no selection | 19 | 20 | 3.0 |

- Quality-diversity gave breadth and quality together. The best organisms from fitness selection were as good, but covered a third of the niches.
- Pure novelty search did no better than random genomes (59, 32–86, against 78, 77–80). Only 3% of its late offspring were viable: it was rewarded for dying in new ways. Requiring viability first repaired it.
- The successful algorithms stopped finding niches because the map was nearly full. That is a finite archive, not open-endedness.
- On a held-out descriptor that no algorithm selected on, the gap narrowed (94, 92 and 83 niches for viable novelty, MAP-Elites and fitness).

**Transplant test.** We put finalists into the shared world against populations that had evolved there. No algorithm exceeded 1% of the final population on average. Solo evaluation never tests breeding genes, so we grafted those genes from the ecological population and also used opponents with only 10,000 steps of history. The result did not change. The likely reason is that solo-evolved organisms have never met a neighbor, and sensing neighbors turned out to be essential (section 3.5).

### 3.3 Cooperation (Experiment 3)

Sharing moves 0.1 energy to the organism ahead, times a benefit factor. Our pilot showed that a factor above 1 lets two organisms create energy by passing it back and forth. We therefore added a version in which the extra energy must be taken from food in the recipient's cell.

![Cooperation](../figures/fig4_cooperation.png)

| Offspring | Benefit creates energy: ×1, ×2, ×4, ×8 | Benefit comes from local food: ×2, ×4, ×8 |
|---|---|---|
| Stay near parent | 0, **62, 51, 34** gifts per 100 encounters | 0, 0, 0.1 |
| Land anywhere | 0, 0, 0, 5 | 0, 0, 0 |

- **It was adaptive where it occurred.** Organisms with sharing removed lost to intact ones (intact share 1.00, 1.00 and 0.95 at ×2, ×4 and ×8). At ×1 removal made no difference (0.45, 0.36–0.54).
- **It went to relatives.** At ×2, recipients differed from givers by 6.0 marker bits, organisms encountered by 9.3, and random pairs by 32.
- **It rested on free energy.** With energy conserved, all 48 runs lacked sustained sharing. The conserving benefit is also smaller in practice, because the recipient's cell is often nearly empty. We can say sharing did not evolve there, not that it cannot.

Theory warns that keeping kin close also makes them competitors, which can cancel the benefit [5, 6]. In this model kin proximity was necessary but not sufficient.

**An unexpected result: gift economies that destroy themselves.** At ×8 with scattered offspring, some worlds filled completely with givers, giving then declined, and the whole population died. We repeated the condition on 24 seeds: 7 worlds went extinct, against 0 of 8 with offspring nearby. To test the cause, we took 14 gift economies at the moment giving fell below 25 per 100 encounters and continued the *same* state in four ways:

| Continuation, 15,000 steps | Gift economy broke down |
|---|---|
| Unchanged | 8 of 14 |
| Mutation off | 8 of 14 |
| All genomes replaced by a random quarter | 7 of 14 |
| All genomes replaced by the most generous quarter | **1 of 14** |

Removing the less generous genomes prevented breakdown (Fisher exact p = 0.013 against unchanged, 0.033 against random replacement). New mutations were not needed. This matches what the literature calls evolutionary suicide [7, 8]: selection within the population favors those who give less, until the shared good fails. Some worlds recovered through a few surviving foragers.

### 3.4 Niche construction (Experiment 4)

![Niche construction and controls](../figures/fig5_niche.png)

| Contrast | Strategy diversity | p |
|---|---|---|
| Soil building against bare world | 11.6 / 5.8 | 0.0002 |
| ... against more food, same population size | 11.6 / 7.5 | 0.0004 |
| ... against soil effect landing at random | 11.6 / 6.2 | 0.0001 |
| ... against more food, ignoring the build trait itself | 8.0 / 7.3 | 0.32 |
| Byproducts against bare world | 7.9 / 5.8 | 0.0008 |
| ... against the same third food from outside | 7.9 / 7.7 | 0.74 |
| ... against byproducts scattered at random | 7.9 / 8.2 | 0.71 |

- Building evolved (about 5% of actions) and disappeared when its effect landed elsewhere. Builders beat the same organisms unable to build (0.76, 0.72–0.80). It persisted in all eight seeds.
- Most of the added diversity is builders and non-builders living side by side. Byproducts and soil together did add diversity beyond that trait (9.2 against 7.3, p = 0.0008).
- Byproducts supported a third diet in all eight seeds, but where the food came from did not matter. A new resource made the opportunity, not the feedback between organism and environment.

Niche construction can reshape selection in theory [9]. Here one form did so and the other was equivalent to a richer supply.

### 3.5 Memory, signals and senses (Experiment 5)

![Knockouts](../figures/fig6_knockouts.png)

| Capacity removed | Bare | Seasons | Shifting | Everything on |
|---|---|---|---|---|
| Memory | 0.88 | 1.00 | 0.95 | 0.92 |
| Sensing neighbors | 0.98 | 1.00 | 1.00 | 1.00 |
| Hearing signals | off | off | off | 0.39 |
| Seeing food at a distance | 0.47 | 0.59 | 0.53 | 0.56 |

Memory looked vital everywhere. But a knockout also breaks whatever has grown around the missing part. So we evolved populations with no memory from the start and competed them against populations that had it:

| World | Share won by populations that evolved with memory |
|---|---|
| Fixed | 0.41 (0.30–0.52) |
| Seasons | 0.37 (0.24–0.49) |
| Shifting | 0.24 (0.17–0.32) |

**The conclusion reversed.** Memory gave no advantage and may have been a cost, even in changing worlds. Organisms wired it in and came to depend on it. This resembles constructive neutral evolution, in which dependence arises without benefit [10, 11]. We have not traced the individual steps, so the match is a hypothesis.

Signals showed no use: information shared between the heard signal and the action was about 0.01 bits, and deaf organisms did better than hearing ones with everything on (hearing share 0.39, 0.34–0.45). We found no evidence of communication. Long sight never evolved; the range gene fell to its minimum.

### 3.6 A candidate emergent behavior: attackers spare their kin

| Step | Evidence |
|---|---|
| Definition | Attack is chosen more often when a stranger is ahead than when kin is ahead, same food and energy |
| Who | Lineages carrying the attack trait, in both conditions with attack |
| Frequency | Attack chosen in 48% of stranger situations and 7% of kin situations |
| Control | Shadow populations: 12–14% for both |
| Real victims | 25–26 marker bits from the attacker, against 20 for organisms encountered |
| Adaptive? | Removing the ability to attack costs heavily (0.78 and 0.82). Removing the kin sense also costs (0.76 and 0.83), but it costs something without attack too, so this is supporting evidence only |
| Persistence | 16 of 16 runs |
| Hardcoded? | Partly enabled. We supplied a tag gene and a sensor for tag similarity. Nothing links the sensor to attack, and the shadow shows no such link |

## 4. Adversarial review

| Objection | What we did | Outcome |
|---|---|---|
| Novelty is random variation | Neutral shadow | Upheld for raw diversity and complexity; we stopped using them as evidence |
| The metric rewards noise | Competition decides what is adaptive | Establishment of new behaviors runs above neutral, yet does not improve competitive ability |
| Cooperation is an exploit | Energy-conserving version | **Upheld.** Sharing depends on created energy |
| Diversity follows from a larger population | Fed control worlds to equal size | Rejected for soil building; upheld for byproducts on the full code |
| Diversity gain is only the new trait | Masked that trait | Largely upheld for soil building alone |
| Algorithm comparison is unfair | Grafted breeding genes, younger opponents | Result unchanged |
| Knockouts overstate benefit | Evolved without memory | **Upheld.** Conclusion reversed |
| One lucky seed | 8–24 seeds; collapse repeated on fresh seeds | Holds |
| World too simple | Not resolved | Open; the likely main limit |

## 5. Answers to the questions

- **What separates open-ended evolution from optimization here?** We observed neither an end to change nor continued improvement. Change without progress was the steady state.
- **Does complexity imply adaptability?** No. Selection trimmed brain units, and memory brought dependence without advantage.
- **Can novelty be measured apart from fitness?** Yes, but it must then be compared with neutral drift, or it measures drift.
- **What makes a system capable of producing possibilities not designed into it?** This study can only say what was insufficient: changing environments, coevolution, a third food and memory did not sustain improvement. Of what we tested, only organisms altering their own surroundings, with effects they themselves inherit, added a lasting way of life beyond extra food.

## 6. Limits

- The genome length, action list and foods are fixed, so unbounded novelty was impossible in principle. The study tests slowdown inside a closed space.
- Eight seeds per main condition, four for long runs. Effects smaller than about 0.1 in win share are unresolved: a few of the null competitions deviated by up to 0.08.
- The fossil assay compares pairs on fresh maps. It cannot detect cyclic dominance, which could hide change in coevolving worlds.
- "Same number of steps" is not the same number of generations (about 800 to 5,300 across conditions in 100,000 steps).
- Founders are random genomes and sometimes all died at once. The 88 main runs needed 20 redraws in total, 7 of them with seasons. Counts are stored with each run.
- The 32 test situations are artificial. Their levels were set from pilot measurements of what organisms experience.
- We did not investigate migration, collective movement, territory or division of labor.
- Tierra [12], Avida [13], Lenia [14] and POET [15] informed the design. We did not run them.

## References

1. Bedau, Snyder, Packard (1998). A classification of long-term evolutionary dynamics. Artificial Life VI, 189–198. https://people.reed.edu/~mab/papers/alife6.pdf
2. Dolson, Vostinar, Wiser, Ofria (2019). The MODES toolbox. Artificial Life 25(1), 50–73. https://doi.org/10.1162/artl_a_00280
3. Lehman, Stanley (2011). Abandoning objectives. Evolutionary Computation 19(2), 189–223. https://www.cs.swarthmore.edu/~meeden/cs81/f17/papers/lehman_ecj11.pdf
4. Mouret, Clune (2015). Illuminating search spaces by mapping elites. https://arxiv.org/abs/1504.04909
5. Taylor (1992). Altruism in viscous populations: an inclusive fitness model. Evolutionary Ecology 6, 352–356. https://doi.org/10.1007/BF02270971
6. Wilson, Pollock, Dugatkin (1992). Can altruism evolve in purely viscous populations? Evolutionary Ecology 6, 331–341. https://doi.org/10.1007/BF02270969
7. Rankin (2007). Resolving the tragedy of the commons. Journal of Evolutionary Biology 20(1), 173–180. https://doi.org/10.1111/j.1420-9101.2006.01211.x
8. Schuster, Foxall, Finch, Smith, De Leenheer (2017). Tragedy of the commons in the chemostat. PLOS ONE 12(12), e0186119. https://doi.org/10.1371/journal.pone.0186119
9. Laland, Odling-Smee, Feldman (1999). Evolutionary consequences of niche construction. PNAS 96(18), 10242–10247. https://doi.org/10.1073/pnas.96.18.10242
10. Lukeš, Archibald, Keeling, Doolittle, Gray (2011). How a neutral evolutionary ratchet can build cellular complexity. IUBMB Life 63(7), 528–537. https://www3.botany.ubc.ca/keeling/PDF/11Lukes.pdf
11. Catherall-Ostler, Dixit (2025). The constructive neutral evolution of behaviour. Ecology and Evolution 15(7), e71736. https://doi.org/10.1002/ece3.71736
12. Ray (1991). An approach to the synthesis of life. Artificial Life II, 371–408. https://tomray.me/pubs/alife2/Ray1991AnApproachToTheSynthesisOfLife.pdf
13. Ofria, Wilke (2004). Avida. Artificial Life 10, 191–229; chapter version: https://link.springer.com/content/pdf/10.1007/1-84628-214-4_1.pdf
14. Chan (2019). Lenia: biology of artificial life. Complex Systems 28(3), 251–286. https://doi.org/10.25088/ComplexSystems.28.3.251
15. Wang, Lehman, Clune, Stanley (2019). Paired Open-Ended Trailblazer (POET). https://arxiv.org/abs/1901.01753

We located these through web search and read abstracts or excerpts, not every full text.
