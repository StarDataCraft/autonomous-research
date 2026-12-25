# Analysis protocol (written before any outcome variable was computed)

Written after: literature search, download, inspection of file format, authors, dates and yearly counts of births.
Not yet computed: any reuse count, any relation between a feature and reuse.
This is a self-imposed, locally committed protocol, not a public pre-registration.

## Question
Can the future reuse of a theorem be recognised when it is born? In particular, does *compression*
(proof length relative to statement length), recently proposed as "intrinsic interestingness"
(Patel et al. arXiv:2609.28603; Aksenov et al. arXiv:2603.20396), foretell reuse, or is its reported
retrospective correlation with utility (rho = 0.756) produced by proof length being in both quantities?

## Definitions
t theorem; S(t) tokens of hypotheses+assertion; P(t) essential (|-) steps of its written proof; U(t) steps after
recursive unfolding to axioms; Su(t) definition-weighted statement size; n(t) number of theorems citing t.
I = P/S (wrapped ratio), I0 = U/Su (unfolded ratio), T0 = (Su+U)/(S+P). Retrospective utility V = n*P (Patel form).
External future reuse: n_ext(t) = number of theorems contributed AFTER the snapshot date T, by a DIFFERENT contributor,
within 3 years, that cite t. Y = 1[n_ext>0].

## Data
set.mm (Metamath) year-end snapshots 2016..2026. Cohort T = theorems contributed during calendar year T and present in snapshot T.
Features from snapshot T only. Outcome from snapshot T+3. T = 2016..2023.
Exclusions: labels ending OLD/ALT(V), "New usage is discouraged". Missing at T+3 => Y=0 (sensitivity: drop).

## Hypotheses and predictions
H1 Compression-value. Use is worthwhile in proportion to proof work saved. => d log E[n]/d log P > 0 at fixed S; AUC(I) > 0.5 clearly (>=0.60).
H2 Applicability. Use rate = probability that a random future goal matches the statement; proof is hidden from the user.
   => d log E[n]/d log S < 0; slope on P is ~0 once S (and author, area) are controlled.
H3 Library economy (selection). A lemma is stored only if n*(P-1) > S-type cost. Among stored lemmas n and P trade off.
   => slope on P < 0, concentrated at the LOWER quantiles of n / weaker or null where selection is absent.
H4 Frontier/context. Reuse is set by where and by whom work goes on later, not by the theorem.
   => author/area/frontier features dominate; intrinsic features add <0.02 AUC beyond them.
H5 Hindsight only. Birth features near chance (AUC<0.6); early uses carry the information.
Falsifiers: sign opposite to prediction with 95% CI (bootstrap clustered by contributor) excluding 0.

## Tests
E1 Retrospective replication: Spearman(V, P/S) among n>0, and permutation null shuffling n across theorems (V recomputed). Same for unfolded version.
E2 Prospective: AUC of each single feature by cohort; regression slopes of n_ext on log P, log S with controls.
E3 Forward-chained prediction: train cohorts c with c+3 <= c', test cohort c'. Nested feature sets: compression; statement; proof; context; all; early-use.
E4 Scaling: beta in E[n] ~ P^-beta and future value E[n*(P-1)] by P-bin.
E5 Hindsight equivalence: months of early-use observation whose AUC equals the birth-only model.
E6 Replication in a second library (Mathlib, Lean 4) with the same primary sign tests.
Primary claims rest on E1 (null comparison) and E2 (sign of slopes on P and S).

## Addendum 1 (after E1/E2, before the tests below; exploratory-turned-directed)
E1/E2 gave slopes on P opposite to H1. New tests aimed at killing that finding:
A1 transitive reach as outcome; A2 drop missing / label-matched theorems; A3 per-contributor slopes; A4 non-lemma subset;
A5 "celebrated" outcome (Metamath-100 / textbook citation) - does compression predict fame while anti-predicting reuse?
A6 (key, H3) Selection test: random proof fragments that nobody named ("virtual lemmas" of size k). If the P-reuse trade-off is
   created by selective storage, it should be absent or weaker in unnamed fragments. If unnamed fragments show an equal or steeper decline,
   selection is not needed to explain it.
A7 value: does E[n_ext*(P-1)] rise or fall with P?

## Addendum 2 (after first A6 run)
A6 flaw found: unnamed fragments are not selection-free. Fragments that recur get factored into named lemmas and vanish from the unnamed pool
("depletion"), which would steepen the unnamed decline. A6b: undo naming by inlining, in source and target proofs, every citation of a lemma born
after t0 (one level), then sample fragments and count recurrences there.
E6 (Mathlib): births = declarations absent from the previous half-yearly snapshot; reuse = textual mention in a declaration that is new after T
in a different file, 2-year horizon; only theorems whose last name component is unique, contains '_' and has >=10 characters. No outcome seen at time of writing.
Predictions carried over from set.mm: AUC(I)<0.5, AUC(log P)<0.5, slopes on P and S both negative.
