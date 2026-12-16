# Public practice replay plan

Before inspecting lens scores, keep the existing candidate and its ten visits fixed. Use only the official ten public practice IDs matched to public CHARLIE cached states. Validate prompt string, read position, read token and model token IDs. Use the pinned checkpoint head and check whether its final-state predictions reproduce the cache's top token. Stop score interpretation if any top token differs. Report top-ten set overlap as an additional precision diagnostic.

Compare the plain logit lens on the official starter visits, then on the candidate visits. At the candidate visits compare pre-existing Agreement, an unconditional half-weight normalized block mean, and a contrastive variant that subtracts the Agreement support. These are fixed comparisons. Each readout uses the states passed at that one visit and position. No answer-conditioned filtering or tuning. Use the competition repository's string-match evaluator with no paid or remote judge.

The main endpoint is practice questions passed. Report individual paired changes and check sensitivity to output rounding. This tiny sample cannot justify selecting a winner on its own. Separate any later exploratory variants from these comparisons. Do not publish example texts, state caches, answer files or generated token lists.
