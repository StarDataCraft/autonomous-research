# A. Research question portfolio

Scores are my own judgement, 1 (low) to 5 (high). Question 1 was chosen before any experiment, but this table was written up
afterwards, so the scores document the reasoning and are not a blind rating. Criteria: 1 importance, 2 originality, 3 tractability,
4 feasibility, 5 surprise, 6 cross-disciplinary reach, 7 public evidence, 8 result possible in one session.

| # | Question | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Sum |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Can the importance of a theorem be recognised at birth, before its applications exist? | 5 | 4 | 4 | 5 | 4 | 5 | 5 | 5 | 37 |
| 2 | Does novelty-seeking speed up or slow down long-run discovery when new ideas need old prerequisites (adjacent possible)? | 5 | 3 | 5 | 5 | 4 | 5 | 3 | 4 | 34 |
| 3 | Can question-asking ability be measured independently of answering ability? | 5 | 3 | 4 | 3 | 4 | 5 | 3 | 3 | 30 |
| 4 | Is curiosity distinguishable from randomness by its behaviour alone (without access to its objective)? | 4 | 3 | 4 | 4 | 3 | 4 | 2 | 4 | 28 |
| 5 | Do rarely combined concepts produce higher-variance outcomes when social citation effects are absent? | 4 | 4 | 3 | 4 | 3 | 4 | 4 | 3 | 29 |
| 6 | Why do some evolutionary systems keep generating novelty while others stagnate? | 5 | 2 | 2 | 3 | 3 | 5 | 2 | 2 | 24 |
| 7 | When can simple agents collectively hold a structure that none of them represents? | 4 | 2 | 4 | 4 | 2 | 5 | 2 | 4 | 27 |
| 8 | Is there an optimal rate of forgetting for open-ended discovery? | 3 | 3 | 4 | 4 | 3 | 4 | 2 | 4 | 27 |
| 9 | Do abstractions appear at a critical amount of repeated structure (a phase transition in library learning)? | 4 | 3 | 4 | 4 | 4 | 4 | 2 | 3 | 28 |
| 10 | Does surprise at first sight predict later compression gain? | 4 | 3 | 3 | 3 | 3 | 4 | 3 | 3 | 26 |
| 11 | Can a cellular automaton's long-run novelty be predicted from its local rule information? | 3 | 2 | 3 | 4 | 2 | 3 | 3 | 4 | 24 |
| 12 | Do shorter-lived research communities explore more widely? | 3 | 3 | 2 | 2 | 3 | 4 | 3 | 2 | 22 |

**Shortlist: 1, 2, 3.** Focused searches showed:

- **Q2** is crowded: urn models with triggering, time-dependent variants and higher-order novelty already cover most accessible regimes, and results would
  depend heavily on the chosen model.
- **Q3** already has information-gain benchmarks for language models. Separating asking from answering would need many model runs that were not available here.
- **Q1** has an active 2026 literature proposing compression as the answer. Its main supporting correlation has proof length on both sides, no null model,
  and no prospective test. Public data with dates and authors can supply both.

**Selected: Q1**, sharpened to: *does compression at birth foretell reuse, and if not, what does?* A negative answer is informative because systems are already
being trained on the compression objective.
