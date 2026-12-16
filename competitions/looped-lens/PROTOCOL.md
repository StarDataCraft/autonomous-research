# Public practice replay plan

Before inspecting lens scores, keep the existing candidate and its ten visits fixed. Use only the official ten public practice IDs matched to public CHARLIE cached states. Validate prompt string, read position, read token and model token IDs. Use the pinned checkpoint head and check whether its final-state predictions reproduce the cache's top token. Stop score interpretation if any top token differs. Report top-ten set overlap as an additional precision diagnostic.

Compare the plain logit lens on the official starter visits, then on the candidate visits. At the candidate visits compare pre-existing Agreement, an unconditional half-weight normalized block mean, and a contrastive variant that subtracts the Agreement support. These are fixed comparisons. Each readout uses the states passed at that one visit and position. No answer-conditioned filtering or tuning. Use the competition repository's string-match evaluator with no paid or remote judge.

The main endpoint is practice questions passed. Report individual paired changes and check sensitivity to output rounding. This tiny sample cannot justify selecting a winner on its own. Separate any later exploratory variants from these comparisons. Do not publish example texts, state caches, answer files or generated token lists.

## Transfer after the practice tie

Use four auxiliary public families by garipovroma (calendar, math_one, hop_landmark, hop_person). Remove exact practice inputs. Fit no weights. Compare the starter, Agreement, the same unmodified readout using Agreement's visits, a version omitting control tokens, coordinate clipping at 3 RMS with control tokens removed, and the model's native final block attention with controls removed. For the latter three use Agreement's ten visits. Also test a late plain lens on visits 38 through 47 with controls removed. The latter is a different visit schedule, so any improvement there is not evidence for a state transformation. No entry reads more than ten visits per input.

Primary endpoint is unweighted mean family accuracy using the organizer's string-match evaluator. Select the highest validation macro average with ties favoring the earlier method in the list. Evaluate only that method, the starter and Agreement on test. If the selected method does not beat both baselines on test, retain the initial candidate for further research. Report per-family effects and paired discordances. These public benchmark families may share templates and facts. They are not the competition's hidden evaluation.

## Exploratory follow-up after the transfer results

The original comparison changed both the readout and the visits. Cross the two existing schedules with both readouts. Keep all four cells on the full exported vocabulary. Compare paired question outcomes within each schedule and within each readout. Reproduce the cells already seen in the frozen results before interpreting any difference. Report both splits. Because this follow-up was designed after the first test results, treat all its comparisons as exploratory. Do not use this test split to select another entry.
