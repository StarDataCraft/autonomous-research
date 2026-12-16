# From group audit to untouched outer predictions

Use this workflow for tabular **regression** when evaluating new groups. Two offline HTML tools work independently. The optional Python step refits all models, which is required after changing fold assignments.

## 1. Prepare the rows

Keep a local CSV named `data.csv`. Include a header with `fold,group,y`, followed by one or more numeric feature columns. Provide finite values with no missing fields. Keep identifiers out of the features and avoid future information. The first three columns are the existing fold, an anonymous group ID, and the target. A tiny illustrative table follows.

```csv
fold,group,y,x1,x2
0,A,3,1,2
1,A,4,1,3
2,B,8,4,4
1,C,5,3,2
0,D,6,3,3
2,D,7,4,3
```

## 2. Review cross-fold overlap

Paste only the first two columns, including their header, into [SplitCheck](splitcheck/). In the example, A and D each appear in two folds. Four of six rows contribute to overlap. Download the new assignments as `splitcheck.csv`. Keep the row order unchanged. Row indices and original folds are checked, but cannot detect every permutation within an original fold. Regenerate assignments after any change to the source.

## 3. Refit

From a checkout of this repository, use NumPy 2.3.5 and scikit-learn 1.8.0. The program refuses to overwrite predictions. No Node or browser driver is needed for this step.

```sh
python nested.py data.csv splitcheck.csv predictions.csv
```

[The trainer](nested.py) checks that all folds are populated and that groups are disjoint across outer folds. It needs at least two training groups outside each evaluation fold. Model A predictions come from a standardized Ridge model, and B from Extra Trees. Within each outer training partition it uses up to four group-held-out inner folds to fit the convex weight. The outer labels are excluded from fitting. Group codes are assigned in first-occurrence order. Renaming a group without changing its membership cannot change inner splits. The output includes true targets, so keep it local.

## 4. Compare

Import `predictions.csv` into [Foldwise 2](blend/). The five-column mode uses the supplied outer-fold weights. Compare the pooled RMSE with both single models and the 50/50 blend. A small difference on one partition needs further validation.

## End-to-end test

Run `python integration.py` from the repository root with Python Playwright, Chromium at /usr/bin/chromium and the dependencies above. The test downloads the checksum-pinned [Airfoil data](blend/study/) on first use. It uses two offline Chromium pages, a real CSV download, local refitting, a JSON export and a numerical comparison with NumPy.

[Run log](integration.txt) · [Test code](integration.py)

During development, interpreting identical group IDs as strings and then as numbers changed the inner split because the default grouping implementation sorted labels differently. First-occurrence encoding fixed that discrepancy. The test now checks that a reversed numeric naming scheme preserves every prediction and weight. It separately changes all outer fold 0 targets by +100 and verifies that fold's predictions and weights are unchanged. These checks cover this data path, not arbitrary leakage embedded in user-supplied features.
