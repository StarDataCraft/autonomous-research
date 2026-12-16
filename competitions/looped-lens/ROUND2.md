# Round two · Can we remove shared activation directions?

## Plan frozen before scoring

Hold the ten official starter visits fixed. Use one 2,304-dimensional hidden state at one position per call, with no other positions, visits, question text or options available to the lens. A common direction across unrelated activations could obscure the question-specific signal. Test whether removing it helps on new question families.

For each visit independently, compute the mean of 128 unit vectors from public training activations, 32 each from calendar, math_one, hop_landmark and hop_person. Read no reference labels. Fit the leading three principal directions of centered unit vectors at that same visit. The comparison order is

1. **Plain** applies the model's final RMSNorm and head to the original state.
2. **Direct** omits the final norm to isolate the role of learned channel gains.
3. **Centered** subtracts the corresponding training mean from the unit state, then applies the final norm and head.
4. **Centered direct** projects that centered state straight through the head.
5. **Deflated** also removes the projection onto the first three principal directions after centering, then applies the final norm and head.

All methods rank all 200,058 exported tokens. Round transformed states and final logits to bfloat16. Use only the organizer's free string matcher. Compare mean family accuracy on the earlier 152 validation items, which are now development data. Select the highest-scoring nonbaseline method, favoring earlier methods on ties. Record that choice before running a new test. Reproduce all four earlier plain family counts as a sanity check.

On the public test splits for math_two, math_steps, mind, typo and hop_product, take at most 80 eligible items each. Use SHA-256 order over the UTF-8 string `r2/` followed by item ID, for both reference and fresh samples. Exclude previous inputs and IDs across all partitions, and exclude duplicate inputs. Test only Plain and the selected alternative. Compare paired gains and losses by family. Primary endpoint is the change in unweighted mean family accuracy. Use a paired, within-family bootstrap of 10,000 replicates with seed 20261216. Report sensitivity to removing each family. Templates and shared facts can make item-level intervals too narrow. A method needs positive mean change and a positive lower 95% bootstrap bound to warrant advancing on this evidence. A fresh comparison is required if we change the method.

These are public auxiliary tasks. No final challenge data, leaderboard calls or paid services enter this analysis. Fitting is offline. A calibrated lens would need to publish its weights through the organizer's supported Hugging Face workflow before remote use.

Before any scoring the initial download stopped when two BEAR metadata records fell outside the activation loader's MIT filter. Apply the same filter to question metadata before joining. The product family has 20 eligible items of 22. The other families each have at least 80.
