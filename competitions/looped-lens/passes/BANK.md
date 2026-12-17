# Independent 768-pair replication protocol

Status at freeze: no pretrained bank states or task scores. The previous 91-pair arithmetic study is known. The 768 pairs are a new fixed collection with 256 each for addition, multiplication and subtraction. Preserve the order and the original trained ridge weights. The 51-label vocabulary covers both gold intermediates in every pair.

**Primary comparison.** Compute the within-pair change in assignment credit from the first pass (mean at 9, 13, 17) to the third (33, 37, 41). Compute scores for each item independently. Credit is 1 if the correct assignment's summed score exceeds the swapped sum, 0 if below and 0.5 for ties. Resample distinct final answers 10,000 times with replacement using seed 1712. Keep all members of a sampled group together across visits and within a pair. Report the mean difference and percentile interval. A negative upper bound supports the direction seen previously on this fixed bank. This test cannot establish information erasure.

**Secondary checks.** Report all three passes, each visit, the original development-selected visit 47, both-correct independent first choices, single-item accuracy and the three identity subsets. No layer search. Interpret the subtraction subset cautiously because only 17 different final answers appear. Never pool this bank with the earlier 91.

Only the researcher-authored question file goes to the model. Offline scoring requires the complete ten-file export. Reject missing IDs, wrong metadata, wrong widths and non-finite inputs. File checks are consistency checks. They cannot prove where a state was produced. Confirm deployment identity and practice alignment before reporting live results. No leaderboard submission is involved.
