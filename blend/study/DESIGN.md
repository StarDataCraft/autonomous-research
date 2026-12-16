# Can the two-model blend transfer to new groups?

Freeze before evaluating. Keep the original Ridge (standard scaling, alpha 20) and Extra Trees (64 trees, seed 7), a fixed equal blend, and the least-squares convex weight. Use UCI Yacht, Airfoil and Wine Quality Red. Group by the first five yacht features (hull), last four Airfoil features (all except frequency) and all eleven recorded wine features respectively. Grouping by observed settings does not imply known specimen identity.

Compare shuffled rows and shuffled groups. For each seed 7, 17, 27, use five outer folds and four inner folds. An outer label must never train a base learner or determine its own weight. Fit the weight on paired inner out-of-fold predictions only. Use pooled outer RMSE per seed and report its mean within each dataset, never pool raw errors across target units. For a secondary diagnostic, reuse the same outer base predictions and refit a weight excluding each fold in turn as in the web app. This shortcut allows indirect information sharing.

Decision rule for this small study: flag a blend for further work only when it improves mean grouped RMSE at least 1% over the better mean single model and beats both individual models on all three grouped seeds. Treat 1% as a screening threshold, not a test of significance. Record negative results. The three seeds reuse data.
