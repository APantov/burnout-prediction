# Data provenance

## Source

`medical_data.csv` and `codebook.csv` are redistributed from:

> Carrard, V., Bourquin, C., Berney, S., Schlegel, K., Gaume, J., Bart, P.-A.,
> Preisig, M., Schmid Mast, M., & Berney, A. (2022).
> *Dataset for the paper "The relationship between medical students' empathy, mental
> health, and burnout: A cross-sectional study" published in Medical Teacher (2022)*.
> Zenodo. https://doi.org/10.5281/zenodo.5702895

The accompanying paper is Carrard et al. (2022), *Medical Teacher* 44(12),
https://doi.org/10.1080/0142159X.2022.2098708

## Licence

**CC BY 4.0** (Creative Commons Attribution 4.0 International).
Redistribution and reuse are permitted with attribution, which this file provides.
Full terms: https://creativecommons.org/licenses/by/4.0/

The files are unmodified from the Zenodo deposit. All preparation happens in code
(`src/burnout.py`), so nothing here is a derived artefact.

## Contents

886 medical students at the University of Lausanne, Switzerland, surveyed as part of the
ETMED-L longitudinal cohort study. One row per student, 20 columns.

| Block | Variables |
|---|---|
| Identifier | `id` (dropped on load) |
| Demographics | `age`, `year`, `sex`, `glang` (mother tongue), `part` (partnership), `job`, `stud_h` (weekly study hours), `health` (self-rated), `psyt` (psychotherapy in last 12 months) |
| Empathy | `jspe` (Jefferson Scale of Physician Empathy), `qcae_cog`, `qcae_aff` (Questionnaire of Cognitive and Affective Empathy) |
| Motivation | `amsp` |
| Emotion recognition | `erec_mean` (Geneva Emotion Recognition Test) |
| Depression | `cesd` (CES-D) |
| Anxiety | `stai_t` (State-Trait Anxiety Inventory, trait) |
| **Burnout (targets)** | `mbi_ex` (emotional exhaustion), `mbi_cy` (cynicism), `mbi_ea` (academic efficacy), from the Maslach Burnout Inventory, Student Survey |

`codebook.csv` is semicolon-delimited and carries the full response coding for the
categorical variables.

## A note on the categorical codes

`glang` (mother tongue) uses a wide numeric coding where 1 = French and most other values
are rare. It is treated as numeric throughout this project, which is not strictly correct,
but permutation importance puts it at or below zero for every target, so nothing rests on
it. A more careful treatment would collapse it to French / other.

## Ethics

The data is de-identified and was released by its authors for public reuse. `id` is a
pseudonymous source identifier and is dropped on load regardless. No attempt is made
anywhere in this repository to re-identify participants, and the analysis is at population
level only.
