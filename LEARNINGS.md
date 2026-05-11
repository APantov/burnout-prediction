# Learnings

A retrospective, written after rebuilding the project rather than while submitting it. The
notebooks here are not the version that was handed in; almost every number changed. That is
what makes it worth writing down.

Eleven defects are listed in the [README's revision notes](README.md#revision-notes). This
is the layer above that table: the part that generalised past this dataset.

It assumes the metrics as read. If R^2, balanced accuracy or macro-F1 are not already
familiar, [**Reading the scores**](README.md#reading-the-scores) in the README defines each
one against the do-nothing baseline it is measured from, including why chance on a
three-class problem is exactly 0.333.

---

## What held up

**The questions were right even where the implementations were not.** Both explainability
analyses existed in the original and both were broken: the SHAP waterfalls explained a
class nobody had asked about, and the counterfactual search never moved off its starting
point. But asking "what is the model using" and "what would have to change for the answer
to differ" was the correct instinct on a screening problem, and the most useful finding in
the project eventually came out of it. Fixing a good question is much cheaper than
discovering you asked a bad one.

**Modelling the three subscales separately.** Emotional exhaustion, cynicism and academic
efficacy sit on different scales, point in different directions (efficacy is good when
high) and correlate only moderately. Collapsing them into a single burnout score would have
been tidier and would have hidden the fact that the three targets have visibly different
ceilings: R² of 0.44, 0.26 and 0.43, with balanced accuracies of 0.68, 0.53 and 0.53.

**Keeping the data small, documented and in the repository.** 886 rows, one CSV, a
codebook, a DOI and a CC BY licence. Nothing about the data needed reconstructing a year
later, which is the only reason a rebuild was possible at all.

---

## What reworking it taught me

### A baseline is not a formality, it is the unit the result is measured in

The original reported roughly 70% accuracy on emotional exhaustion. The majority-class rate
is 69.1%. The number was not wrong; it was uninterpretable, and it read as a success
because nothing was printed next to it.

What makes this more than a checklist item is that a baseline is not a sanity check you run
once at the end. It changes which model you pick. Several configurations in the current
notebooks score *below* the majority-class rate on accuracy while scoring well above chance
on balanced accuracy, and without the reference line on the chart there is no way to see
which of those is happening.

`DummyClassifier` now runs beside every model, and a test asserts that the majority
baseline scores exactly 1/3 balanced accuracy. Three lines of code for the thing that
decides whether any other number means anything.

### The metric picks the model, so pick the metric first

On emotional exhaustion, ranking by accuracy and ranking by balanced accuracy select
different winners:

| Selected by | Accuracy | Balanced accuracy |
|---|---|---|
| accuracy | 0.758 | 0.516 |
| balanced accuracy | 0.697 | 0.683 |

Neither is better in the abstract. The first is largely declining to predict the minority
classes, which is defensible if a false alarm is expensive and wrong for a screening tool.
The metric encodes that decision, so choosing it after seeing the results hands the
decision to whichever number looks best.

The SMOTE experiment is the same lesson arriving as a mistake. The original applied SMOTE
and scaling together, compared against an unscaled non-SMOTE run, watched accuracy fall
from about 0.70 to 0.50, and concluded resampling had failed. Two things changed at once,
and the metric was the one least able to see what SMOTE is for. With scaling held constant
and balanced accuracy reported, SMOTE is making exactly the trade it exists to make.

### Binning a continuous target is the most expensive decision in the project

The same features predict continuous MBI scores at R² up to 0.44, and beat the
majority-class rate by 3 to 7 accuracy points once binned into three bands. The framing, not
the model, is what turned a moderately informative result into a barely-useful one.

Most of the original project went into choosing between model families. The gap between
logistic regression and a tuned random forest is a couple of points. The gap between
regression and three-class classification on identical data is most of the signal. Every
decision that mattered was made before an estimator was fitted.

### An outlier filter is a claim about who counts

The original dropped any row with |z| > 3 in any of 19 columns: 56 of 886. Written as a
rule it looks neutral. Measured, it was not. The discarded students averaged CES-D 23.8
against 17.7, and STAI 46.4 against 42.7. The filter was deleting the most depressed and
most anxious respondents from a project about identifying distressed students.

It also cost between a third and two thirds of the explanatory power depending on target. A
CES-D of 51 is a valid clinical score. It is extreme because the person is extremely
unwell, which is information rather than noise.

The general form: a rule defined on the distribution is still a statement about the
population, and it is worth describing the rows it removes before deciding it is
reasonable.

### A null result needs a positive control

The counterfactual search reported that no feature, for any model, changed a prediction
even after a 1000% shift. Striking, and entirely an artefact. The loop computed
`original_value + change_rate` once and then re-assigned that same value on each of its 100
iterations, so it probed exactly one point.

It survived every reading because the output was plausible. "Nothing moves the prediction"
is a sentence a weak model could genuinely produce, so nothing looked broken. There was no
case where the search was known to succeed, and therefore nothing to notice its silence
against.

The search now carries a test asserting that some features flip and not all of them. Either
extreme is a bug: nothing flipping means it has stopped moving again, everything flipping
means it is not discriminating. Any procedure whose interesting output is a negative result
needs a case where it is required to return a positive one.

### Duplication is where leakage lives

The original copied its cleaning and binning into four notebooks. Every train/test
contamination defect lived in that duplication: class thresholds fitted over all rows in
some copies, class priors hard-coded from the full dataset's class shares, and the sibling
MBI subscales surviving in the feature matrix of exactly one notebook, because that copy of
the drop statement named one column where the others named three.

None of these were subtle reasoning errors. They were four things that should have been one
thing, drifting apart. Consolidating into `src/burnout.py` did not so much fix the bugs as
remove the space they lived in, and the assertion inside `features_targets` means the Naive
Bayes leak can no longer be reproduced through the normal code path at all.

### An explanation has to name what it explains

Every SHAP waterfall in the original indexed `values[:, 1]`, pinning the plot to the medium
class regardless of what its caption promised, under true positive / false positive labels
borrowed from a binary problem that did not exist here.

The correction is one argument. What it exposed is not: explaining a single student three
times, once per class, produces attributions that differ in magnitude and frequently in
sign. Fixing the index to 1 was not showing a slightly wrong picture. It was discarding two
thirds of the available explanation and mislabelling the remainder.

A multi-class explainer has an axis you are obliged to choose. Leaving it implicit means
the library picks for you, and the caption goes on saying whatever it said before.

### Measure the defect before assuming its size

The target leakage looked like the worst bug in the project: two burnout subscales
correlated with the target at -0.46 and -0.54, sitting in the feature matrix. I expected
removing them to cut the reported numbers substantially.

Measured across all three targets and three model families, the mean macro-F1 the leak
bought was 0.000 for Naive Bayes, 0.005 for logistic regression and 0.029 for random
forest, with several individual cells negative.

Two things follow, and they point in opposite directions, which is why both belong in the
write-up. The defect is still a defect: the sibling subscales come from the same
questionnaire filled in at the same moment, so they are exactly as unavailable in
deployment as the target itself, and correctness does not depend on effect size. But the
size is worth knowing too, because "there was leakage" and "the results were inflated by
leakage" are different claims and only the first is true here. Reporting the first while
implying the second would have been its own kind of inaccuracy.

### A solver that did not converge has not produced a result

Unscaled logistic regression exhausts `max_iter=5000` on academic efficacy, because the
feature columns span very different magnitudes. That configuration would otherwise have
topped the accuracy ranking for that target.

The check is now mechanical rather than a matter of spotting a warning in cell output, and
non-converged fits are excluded from model comparisons and reported separately. The test
suite escalates `ConvergenceWarning` to an error for the same reason: a warning everyone
has learned to scroll past is not a safeguard.

---

## What I would still do differently

**Use the published MBI-SS cut-offs instead of mean ± 1 SD.** The class boundaries are a
modelling convenience, and they are why the middle band holds two thirds of the sample and
every accuracy figure is dominated by it. The instrument has published clinical thresholds.
They would give a different and more defensible class balance, and would make the
classification framing answer a question the burnout literature actually asks. This is the
largest remaining weakness, and it is still here because changing it invalidates every
comparison against the original.

**Repeated splits rather than one.** 178 test students means differences under about three
points are noise, and the tables report differences under three points in several places.
Five-fold cross-validation is used as a stability check, but the headline numbers still
come from a single split at `random_state=42`. Repeated stratified splits with a reported
spread would cost almost nothing and would stop the tables implying more precision than
they have.

**Treat `glang` as categorical.** Mother tongue is coded with wide numeric values where 1 is
French and the rest are rare. It reaches the models as a number, which asserts that
Vietnamese (120) exceeds Russian (106) in some meaningful way. Permutation importance puts
it at or below zero for every target, so no conclusion rests on it, but "it turned out not
to matter" is something I checked afterwards rather than a decision I made correctly.

**Ask earlier whether the features and the target measure the same thing.** The finding is
that depression and anxiety account for almost all the recoverable signal. The honest
reading is not that CES-D predicts burnout. It is that the MBI exhaustion subscale and the
CES-D are partly asking one person the same kind of question in one sitting, and a model
mapping one onto the other is measuring instrument overlap as much as anything about
students. I arrived at that while writing the limitations section. It should have shaped
the framing at the start, because it changes what the project claims to be doing.

---

## What I took away

**Most of what looked like modelling was framing.** Which rows to keep, how to bin the
target, which metric to rank by: none of these are model choices, all of them were settled
before an estimator was fitted, and each moved the result further than any comparison
between model families did. Time spent deciding between a random forest and an SVM was time
spent on the smallest available lever.

**A bug that returns a plausible number is worse than one that crashes.** Three of the
eleven defects (the frozen counterfactual loop, the pinned SHAP class index, and the
importance chart that plotted one fitted model three times under three titles) produced
output that looked exactly like a result. None of them raised anything. The habit that came
out of it is narrower than "write more tests": for any procedure whose output I cannot
check by eye, build the case where I already know what it should say.

**The negative result was the publishable part.** The version of this project that scored
well would have been the one with the leak, the outlier filter and no baselines, and it
would have claimed an early-warning tool. What is here instead is a measured ceiling, an
account of why the ceiling sits where it does, and a demonstration that the signal is
concurrent distress rather than anything predictive. That is a smaller claim and a more
useful one, and reaching it meant treating "the model barely beats the baseline" as the
finding rather than as a problem to tune away.
