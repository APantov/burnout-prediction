# Predicting medical-student burnout and finding the ceiling

Can burnout be predicted from a student wellbeing survey? This project models the three
Maslach Burnout Inventory subscales: emotional exhaustion, cynicism and academic
efficacy from empathy, depression, anxiety and demographic measures collected from 886
Swiss medical students.

The short answer is: only just, and not in a way that would support the early warning tool
the framing suggests. That negative result, measured properly against baselines, is the
point of the repository.

> Originally coursework for an M.Sc. Machine Learning course (University of Twente).
> It has since been substantially reworked. The [revision notes](#revision-notes)
> at the end document what was wrong with the first version and what changed, because
> most of the interesting findings came out of fixing it.
> A longer retrospective is in [`LEARNINGS.md`](LEARNINGS.md).

## What the project does

**The input** is one survey response per student: 16 variables, all collected in a single
sitting.

| Block | Variables |
|---|---|
| Psychometric (7) | `jspe`, `qcae_cog`, `qcae_aff` (empathy), `amsp` (motivation), `erec_mean` (emotion recognition), `cesd` (depression), `stai_t` (trait anxiety) |
| Demographic (9) | `age`, `year` (curriculum year), `sex`, `glang` (mother tongue), `part` (partnership), `job` (paid employment), `stud_h` (study hours per week), `health` (self-rated), `psyt` (psychotherapy in the last 12 months) |

**The output** is the three Maslach Burnout Inventory (Student Survey) subscales. They sit
on different scales and are only moderately correlated, so they are modelled as three
separate problems rather than one composite burnout score.

| Target | Measures | Range | Mean ± SD | Direction |
|---|---|---|---|---|
| `mbi_ex` Emotional Exhaustion | feeling drained by study | 5–30 | 16.9 ± 5.3 | bad when high |
| `mbi_cy` Cynicism | detachment from study | 4–24 | 10.1 ± 4.6 | bad when high |
| `mbi_ea` Academic Efficacy | belief in one's own competence | 10–36 | 24.2 ± 4.6 | *good* when high |

*(range, mean and SD across all 886 respondents)*

**Each target is modelled twice**, because the two framings answer different questions and,
as it turns out, disagree about how much signal is there at all:

1. **Regression** on the continuous score ([notebook 02](notebooks/02_regression.ipynb)).
   Linear, ridge and random forest, scored by R² and MAE against a mean-prediction
   baseline.
2. **Three-class classification** into low / medium / high ([notebook
   03](notebooks/03_classification.ipynb), with Gaussian Naive Bayes in [notebook
   04](notebooks/04_naive_bayes.ipynb)). Logistic regression, random forest, Naive Bayes
   and an RBF SVM, scored by balanced accuracy and macro-F1 first, accuracy alongside,
   always against a `DummyClassifier`.

Class boundaries are the training set's mean ± 1 SD, which leaves about two thirds of
students in the middle band:

| Target | low / medium / high | Share of training rows |
|---|---|---|
| Emotional Exhaustion | < 11.6 · 11.6–22.1 · > 22.1 | 15% / 69% / 15% |
| Cynicism | < 5.4 · 5.4–14.6 · > 14.6 | 18% / 66% / 16% |
| Academic Efficacy | < 19.5 · 19.5–28.9 · > 28.9 | 15% / 66% / 19% |

That middle band is the number every accuracy figure below has to be read against. If `R²`,
`balanced accuracy` or "chance = 0.333" are not already familiar, [**Reading the
scores**](#reading-the-scores) defines each of them against the do-nothing baseline it is
measured from, and is worth reading before the results table.

**"Predict" here means concurrent inference, not forecasting.** Features and targets come
from the same questionnaire, filled in at the same sitting. Nothing in this data can show
that a student's depression score *precedes* their exhaustion score, so the project cannot
support an early-warning tool however well it scores. The question it can answer is
narrower and still worth asking: of everything else a wellbeing survey collects, how much
of the burnout response is recoverable, and from which items?

## Reading the scores

Every metric in this project answers the same question: **compared to what?** On its own,
"70% accuracy" or "an average error of 4 points" means nothing, because a model that has
learned nothing at all still scores well on both. Each metric below is defined against a
specific do-nothing baseline, and it is the *gap* that carries the meaning.

| Metric | Applies to | No-skill value | Best possible |
|---|---|---|---|
| **Accuracy** | classification | 0.635–0.691, the majority-class share | 1.0 |
| **Balanced accuracy** | classification | 0.333, i.e. 1/3 | 1.0 |
| **Macro-F1** | classification | 0.26–0.27 | 1.0 |
| **R²** | regression | 0.0 | 1.0 |
| **MAE** | regression | 3.75–4.25 points, target-dependent | 0.0 |

*(no-skill values as measured on the 178-student held-out set, not as approximations)*

None of these no-skill values is a floor a model is guaranteed to clear. Of the 48 model
configurations in [notebook 03](notebooks/03_classification.ipynb), 12 score *below* the
majority-class accuracy and one falls below 0.333 balanced accuracy. Coming out worse than
doing nothing is a live outcome here, not a theoretical one.

### Accuracy, and why it is not the headline

Accuracy is the share of students placed in the correct band. The difficulty is that
"medium" holds about two thirds of the sample, so a model that answers `medium` for every
student — having looked at no features whatsoever — is right about two thirds of the time:

| Target | Accuracy of always answering "medium" |
|---|---|
| Emotional Exhaustion | 0.691 |
| Cynicism | 0.635 |
| Academic Efficacy | 0.669 |

That is the `DummyClassifier(strategy="most_frequent")` row printed beside every model in
notebook 03, and it is the number any "70% accuracy" claim on this dataset has to be read
against. The original write-up's headline was not wrong; without this line under it, it was
uninterpretable.

### Balanced accuracy, and why chance is exactly 0.333

Balanced accuracy scores each class *separately* and then averages those scores with equal
weight, so a band holding 27 students counts exactly as much as one holding 123.

The per-class score is **recall**: of the students who genuinely belong to this band, what
share did the model put there?

```
balanced accuracy = (recall_low + recall_medium + recall_high) / 3
```

Applied to the always-"medium" model on emotional exhaustion:

| Actual band | Students | Correctly labelled | Recall |
|---|---|---|---|
| low | 27 | 0 | 0.000 |
| medium | 123 | 123 | 1.000 |
| high | 28 | 0 | 0.000 |

Accuracy is 123/178 = **0.691**. Balanced accuracy is (0 + 1 + 0)/3 = **0.333**.

That 0.333 is not an accident of this particular trick. Take *any* strategy that ignores
the features: always "low", always "high", a three-sided coin, or drawing labels in
proportion to how common each band is. If it picks class `c` with probability `p_c`
regardless of the input, then its recall on class `j` is simply `p_j`, so

```
balanced accuracy = (p_low + p_medium + p_high) / 3 = 1/3
```

because the three probabilities must sum to 1 however they are distributed. **Every
zero-information strategy scores 1/K, for K classes.** That is what makes 0.333 the honest
floor for a three-class problem, and why `tests/test_fixes.py` asserts the majority baseline
hits it exactly. (The randomised dummies land *near* it rather than on it — 0.31 to 0.37 in
notebook 03 — because 178 students is a small sample, not because they know anything.)

So the scale reads:

- **1.000** — every student in every band placed correctly
- **0.333** — the features contributed nothing
- **below 0.333** — worse than contributing nothing

Against that scale, this project's best figures of 0.683, 0.525 and 0.529 sit roughly half
and a quarter of the way from the floor to the ceiling.

### Macro-F1, and why tuning is scored on it

Balanced accuracy only asks whether the model *caught* the students in each band. It says
nothing about how many false alarms that cost, so a model can raise it by labelling
suspiciously many students "high".

F1 closes that gap: for a single class it is the harmonic mean of precision (of those
labelled `high`, how many really were) and recall (of those really `high`, how many were
labelled so), and it stays low unless *both* are decent. Macro-F1 then averages the three
per-class F1 scores with equal weight, the same equal-weight logic as balanced accuracy.

Hyperparameter search is scored on macro-F1 for exactly this reason: it is the metric that
rewards finding the minority classes without also rewarding over-predicting them.

### R², and what it buys in points

For a continuous target, the equivalent do-nothing model ignores all 16 features and
predicts the training mean for everyone — 16.9 for emotional exhaustion. It is not useless,
because most students genuinely are near the mean. R² measures how much of *its* error you
removed:

```
R² = 1 -  (sum of squared errors your model makes)
        / (sum of squared errors the mean-predictor makes)
```

| R² | Meaning |
|---|---|
| 1.0 | perfect — every prediction exactly right |
| 0.44 | your squared error is 44% smaller than the mean-predictor's |
| 0.0 | exactly as good as ignoring every feature |
| negative | worse than ignoring every feature |

Negative R² is not a bug. The mean-predictor scores −0.000 to −0.007 on the held-out set
here, because it uses the *training* mean while R² measures it against the *test* set's own
variance, and the two splits do not have identical means.

**One caveat worth knowing, because R² flatters itself.** Variance is in squared units, so
44% of the variance is not a 44% improvement in anything a reader can picture. Converting
back to points on the MBI scale means taking a square root, and typical error falls only by
`√(1 − R²)`:

| Target | R² | Typical miss (RMSE), mean-predictor → best model | Average miss (MAE) |
|---|---|---|---|
| Emotional Exhaustion (5–30) | 0.437 | 5.25 → 3.94 points | 4.25 → 3.14 |
| Cynicism (4–24) | 0.259 | 4.75 → 4.08 points | 3.89 → 3.26 |
| Academic Efficacy (10–36) | 0.425 | 4.44 → 3.36 points | 3.75 → 2.69 |

**MAE** is that last column: the average size of the miss, in the target's own units, with
no squaring involved. It is reported beside R² throughout because it is the one number here
a non-specialist reader can act on.

So the strongest result in the project — R² of 0.437 — means predicting a student's
exhaustion score to within about 3.1 points on average, against 4.2 for knowing nothing but
the cohort average. Real, and a long way from an early-warning tool.

## Headline result

| Target | Majority-class baseline (accuracy) | Best model accuracy | Best balanced accuracy (chance = 0.333) | Best regression R² |
|---|---|---|---|---|
| Emotional Exhaustion | 0.691 | 0.758 (+0.067) | 0.683 | 0.437 |
| Cynicism | 0.635 | 0.680 (+0.045) | 0.525 | 0.259 |
| Academic Efficacy | 0.669 | 0.697 (+0.028) | 0.529 | 0.425 |

*(Best-model columns exclude one configuration whose solver did not converge: see
[notebook 03](notebooks/03_classification.ipynb).)*

Three things worth drawing out:

**The classification framing is nearly all baseline.** Because the middle band holds 65–70%
of students, a model that always answers "medium" scores in the high sixties. The best
models beat that by 3–7 accuracy points, and several configurations fall *below* it. Any
report of "70% accuracy" on this dataset is close to meaningless without that comparison,
which the original version did not make.

**The metric decides the winner.** Ranking by accuracy and by balanced accuracy select
different models. On emotional exhaustion the accuracy winner scores 0.758 / 0.516
(accuracy / balanced), while the balanced-accuracy winner scores 0.697 / 0.683. Splitting
those two figures by class shows what the single accuracy number is hiding — both are
Gaussian Naive Bayes on the same 178 test students, differing only in preprocessing:

| Students caught, by band | Selected by accuracy | Selected by balanced accuracy |
|---|---|---|
| low (27 students) | 7 | 16 |
| medium (123) | 119 | 87 |
| **high (28)** | **9** | **21** |
| accuracy | **0.758** | 0.697 |
| balanced accuracy | 0.516 | **0.683** |

The accuracy winner buys its extra six points almost entirely on the middle band, and finds
9 of the 28 most exhausted students. The other model gives up those points and finds 21 of
28. Both are defensible, and for a screening tool the second is the one you want; reporting
only accuracy hides that the choice was ever made.

**Binning throws away most of the signal.** The same features predict the *continuous*
scores with R² up to 0.44. Discretising into three bands and then measuring accuracy
disguises a moderately informative model as a barely-useful one.

The substantive finding is consistent across every method used: **depression (CES-D) and
anxiety (STAI) account for almost all of the recoverable signal.** Demographics (gender,
mother tongue, partnership status, employment, prior psychotherapy) contribute
essentially nothing. Burnout scores here are largely a restatement of concurrent
psychological distress rather than something predictable from who a student is.

## Data

Carrard, V., Bourquin, C., Berney, S., Schlegel, K., Gaume, J., Bart, P.-A., Preisig, M.,
Schmid Mast, M., & Berney, A. (2022). *Dataset for the paper "The relationship between
medical students' empathy, mental health, and burnout: A cross-sectional study"*
(Medical Teacher). Zenodo. https://doi.org/10.5281/zenodo.5702895

886 students at the University of Lausanne, from the ETMED-L cohort study. Licensed
**CC BY 4.0**, and redistributed here under those terms: see [`data/README.md`](data/README.md).
Instruments: JSPE and QCAE (empathy), AMSP (motivation), GERT (emotion recognition),
CES-D (depression), STAI (anxiety), MBI-SS (burnout).

## Layout

```
src/burnout.py          shared preparation, target binning, baselines
src/counterfactual.py   single-feature counterfactual search
tests/test_fixes.py     executable checks for the corrections below
notebooks/
  01_data_preparation   preparation decisions and the outlier sensitivity analysis
  02_regression         continuous MBI scores; permutation importance
  03_classification     three-class models, SMOTE, tuning, confusion matrices
  04_naive_bayes        Gaussian NB, and a measured example of target leakage
  05_explainability     SHAP and counterfactuals
data/                   raw survey data and codebook
LEARNINGS.md            retrospective: what generalised past this dataset
```

Every notebook starts from `burnout.prepared()`. There is no intermediate CSV, so the
preparation cannot drift out of step with the code that documents it.

## Method

- All 886 rows retained; no outlier filtering (see below).
- Stratified 80/20 split, `random_state=42`. Everything fitted (scalers, class
  thresholds, resamplers) derives from the training split only.
- No MBI subscale may enter a feature matrix; `features_targets` asserts this.
- Classification targets binned at mean ± 1 SD into low / medium / high, with thresholds
  fitted on training data alone.
- Models: logistic regression, random forest, Gaussian Naive Bayes, SVM (RBF) for
  classification; linear, ridge and random forest for regression. Each across raw,
  standardised, PCA and reduced-feature variants.
- Reported as balanced accuracy and macro-F1 first, accuracy alongside, always with a
  `DummyClassifier` reference. Tuning is scored on macro-F1.

### The outlier filter, and why it is gone

The original dropped any row with |z| > 3 in any column: 56 of 886. That filter was not
neutral. The discarded students averaged CES-D 23.8 vs 17.7 and STAI 46.4 vs 42.7. It was
removing the most distressed respondents, who are the population the project exists to
identify. A CES-D of 51 is a valid clinical score, not a recording error.

It also cost real predictive power:

| Variant | Emot. Exhaustion | Cynicism | Acad. Efficacy |
|---|---|---|---|
| All 886 rows | **0.437** | **0.245** | **0.378** |
| z > 3 filtered (830) | 0.317 | 0.154 | 0.139 |

*(random-forest regression R², same split protocol)*

Filtering cost roughly a third of the explanatory power on emotional exhaustion and about
two thirds on academic efficacy. `burnout.zscore_outlier_mask` remains available for
anyone wanting to reproduce the original variant.

## Explainability

SHAP and permutation importance, methods with quite different assumptions, agree on the
ordering: `cesd` and `stai_t` dominate, everything else is marginal.

The counterfactual analysis asks the more useful question: what would have to change for a
student's predicted band to change? For 31 of 40 sampled students (logistic regression;
24 of 40 for random forest) the answer is depression score, with anxiety a distant second.

But the *size* of the required change is the sobering part: a median move of 1.5 training
standard deviations in CES-D for logistic regression, 1.25 for random forest. That is not a marginal nudge; it is the difference
between a student who is coping and one who is not. The model is not flagging borderline
cases that a small intervention would tip. It is restating how distressed someone already
is.

One reassuring detail: the model is wrong often, but not dangerously. In the test set no
student in the low band was ever predicted high, or vice versa: errors are almost
entirely into the middle band.

## Limitations

- **The class definition is arbitrary.** Mean ± 1 SD is a modelling convenience. The MBI-SS
  has published clinical cut-offs which would make a more defensible target, and would
  change the class balance substantially.
- **Cross-sectional data.** Everything is measured at one moment, so none of this supports
  causal claims. "Depression predicts burnout" here means the two co-occur, not that one
  produces the other, and the instruments themselves overlap conceptually.
- **Single split**, with 5-fold cross-validation as a stability check. At n=886 the
  held-out set is 178 students, so differences under ~3 points are noise.
- **One cohort, one institution, one year.** Nothing here should be assumed to transfer.
- **Self-report throughout**, including the target.

## Running it

```bash
python -m venv .venv
```

```bash
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
jupyter lab notebooks/
```

Run the notebooks in order, or independently: each calls `burnout.prepared()` and none
depends on another's output. Tested on Python 3.13.

The corrections described below are covered by tests, so they fail loudly if they regress:

```bash
pytest tests/ -v
```

## Revision notes

The first version of this project had defects worth naming, since fixing them produced
most of what is interesting above.

| Defect | Effect | Fix |
|---|---|---|
| No baseline anywhere | "70% accuracy" read as a result when it was roughly the majority-class rate | `DummyClassifier` reported beside every model |
| Accuracy as the headline metric on a 65%-majority target | Model selection optimised for predicting "medium" | Balanced accuracy and macro-F1 lead; tuning scored on macro-F1 |
| Outlier filter applied to targets, before the split | Removed the most distressed students; cost up to two thirds of R² | Filter dropped; retained as a documented sensitivity check |
| Class thresholds computed over all rows, then split | Test set influenced the class boundaries | `fit_bins` takes only `y_train` |
| Sibling MBI subscales left in `X` in the Naive Bayes notebook | Target leakage, though measurement showed it gained little (see 04) | `features_targets` asserts no MBI column reaches `X` |
| Counterfactual loop recomputed the same point 100 times | Every "did not change after 1000%" result was an artefact of the loop | Rewritten: accumulating steps in units of training SD, on native feature scale, clipped to observed range |
| SHAP waterfalls hardcoded `values[:, 1]` | Every plot showed the medium-class attribution regardless of its caption | Class index passed explicitly; binary TP/FP/TN/FN framing replaced with three-class confusion cells |
| Feature-importance loops read a model fitted outside the loop | Same chart plotted three times under three different titles | One model fitted per target; permutation importance replaces Gini |
| SMOTE judged on accuracy, with scaling changing at the same time | Dismissed as a failure when it was making the trade it is designed to make | Scaling held constant; both metrics reported |
| Non-converged solver reported as a result | Unscaled logistic regression exhausts `max_iter` on academic efficacy, and would otherwise have topped that target's accuracy ranking | Convergence checked mechanically and reported; non-converged fits excluded from model comparisons |
| Hardcoded Colab paths, no dependency list | Would not run from a clone | Single relative path via `burnout.DATA_PATH`; pinned `requirements.txt` |

What generalised past this dataset is written up separately in
[`LEARNINGS.md`](LEARNINGS.md).

## Licence

Code MIT (see [`LICENSE`](LICENSE)). The dataset is **not** MIT: it is CC BY 4.0,
© the original authors — see [`NOTICE`](NOTICE) and [`data/README.md`](data/README.md).
