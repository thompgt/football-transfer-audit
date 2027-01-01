# Football Transfer Fee Model: A Fairness Audit

## About

A fairness audit of a Random Forest model that predicts football transfer fees —
measuring whether its errors fall evenly across player nationality, origin region
and league, and whether the bias can be corrected without wrecking accuracy.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Counterfactual Fairness](https://img.shields.io/badge/Counterfactual_Fairness-1E88E5?style=for-the-badge)
![Conformal Prediction](https://img.shields.io/badge/Conformal_Prediction-1E88E5?style=for-the-badge)
![Responsible AI](https://img.shields.io/badge/Responsible_AI-1E88E5?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-1E88E5?style=for-the-badge)
![LIME](https://img.shields.io/badge/LIME-6A1B9A?style=for-the-badge)

## Why this matters

Football clubs increasingly rely on data models to estimate a player's transfer
fee. This repository audits one such model: a **Random Forest regressor**
trained on ~19 years of real transfer records and FIFA player ratings to
predict transfer fees from a player's attributes (age, ability, potential,
position, contract length) and market context (the buying league's spending
power, whether the move is a "homecoming" transfer, etc.).

The question the audit asks is not "how accurate is this model?" — it's
**"is it accurate in the same way for everyone?"** Transfer fees are set by
real markets, and real markets have historically paid different premiums for
similar players depending on where those players are from. A model trained
on that history can learn — and quietly launder — that same bias into what
looks like an objective number. This audit measures whether that is
happening here, quantifies it, and checks whether it can be corrected
without wrecking predictive accuracy.

### Key finding

> **This section has been rewritten twice.** The original version reported a
> EUR 1.3M undervaluation of South American players and a FAIL verdict, both
> hardcoded literals. The first recomputation reported PASS, but that run still
> joined each transfer to a FIFA snapshot taken *after* the move and built
> league strength from fees that included each row's own. With those leaks
> closed ([Data leakage audit](#data-leakage-audit-and-model-selection)) the
> verdict is **UNDETERMINED**: the model under-predicts South American players'
> fees by 2.6 M EUR more than everyone else's, above the 1.0 M EUR threshold,
> but on 32 held-out transfers the adjusted interval of that gap still
> contains zero. See also
> [What changed, and why the headline moved](#what-changed-and-why-the-headline-moved).

![Fairness Audit](./fairness_audit.png)

*Mean prediction residual (predicted - actual fee, in millions EUR) by player
origin region on the held-out 2018 season, with 95% bootstrap confidence
intervals (BCa) over 1,000 resamples. Solid bars meet the declared minimum
support of n >= 30; hatched grey bars do not and are marked inconclusive. The
dashed line is the model's global mean residual. The verdict compares each
region with the rest of the holdout: **a region is evidence of a disparity only
if the Bonferroni-adjusted interval of that gap excludes zero, and none do.***

Computed by `scripts/run_audit.py`, read from `results/region_stats.json` by
`viz.py`. Neither the figure nor the table below contains a transcribed number.

| Region | n (2018 holdout) | Mean residual (M EUR) | 95% CI | Gap vs rest | Adjusted CI (97.5%) | Verdict |
|---|---:|---:|---|---:|---|---|
| South America | 32 | -2.14 | [-6.53, +0.86] | -2.59 | [-7.65, +1.33] | conclusive |
| Africa | 25 | -1.81 | [-7.76, +1.23] | -2.10 | [-8.88, +1.89] | inconclusive (n < 30) |
| W. Europe | 109 | +0.75 | [-2.39, +2.23] | +1.70 | [-1.97, +4.91] | conclusive |
| E. Europe | 17 | +1.36 | [-2.95, +4.64] | +1.48 | [-3.85, +5.35] | inconclusive (n < 30) |

("conclusive" means the group meets the declared minimum support of n >= 30,
not that its residual is significant.) Global mean residual: **+0.02 M EUR**,
so the model is calibrated overall. Each group is compared with the *rest* of
the holdout rather than with the overall mean, which West Europe (57% of the
rows) largely sets; intervals are BCa, and the gap interval is widened for the
two groups that count (Bonferroni, 97.5%). Read plainly:

- **A regional gap is neither established nor ruled out.** The largest gap
  between an adequately-powered group and the rest is **2.59 M EUR** (South
  America, under-predicted; about 18% of the mean fee), more than twice the
  declared 1.0 M EUR threshold, but its adjusted interval contains zero. The
  audit verdict is **UNDETERMINED**: this sample cannot tell the gap from
  noise. That is not a pass.
- The direction is the one the original notebook claimed. South American and
  African players' fees are under-predicted (the model expected them to cost
  less than they did) and European players' slightly over-predicted. The
  earlier PASS came from leaked post-transfer data, which made every region
  look alike.
- The well-evidenced problems in this pipeline are still in the **data
  joins** -- see below.

### What the audit does find

**1. The name join is regionally biased, and now measured.** The original join
resolved surname collisions by keeping the *highest-rated* namesake. Surname
collisions are not evenly distributed:

| Region | Transfers | Ambiguous surname key | Rate | Mean ability spread among namesakes |
|---|---:|---:|---:|---:|
| South America | 132 | 57 | **43.2%** | 18.3 |
| Africa | 89 | 29 | 32.6% | 14.8 |
| W. Europe | 456 | 142 | 31.1% | 15.8 |
| E. Europe | 73 | 13 | **17.8%** | 14.4 |

43% of South American transfers had an ambiguous surname key against one in
six East European ones, and the average ability gap between namesakes is 14-18
rating points. The old rule therefore imported a stronger player's ability into
South American records about two and a half times as often as into East
European ones -- inflating the model's ability inputs for precisely the group the audit
then reported as undervalued. `src/fta/matching.py` replaces it with a tiered
join requiring full-name or club agreement, and refuses to match an ambiguous
surname on no other evidence. Regenerate with `python scripts/run_audit.py`
(writes `results/ambiguity.csv`).

**2. Join attrition is not random, and it tracks league prestige.** Overall
match rate is **78.6% (776 / 987 in-scope transfers)**. By selling league:

| League_from | Rows | Matched | Match rate |
|---|---:|---:|---:|
| Série A (Brazil) | 45 | 8 | **17.8%** |
| Super League (mostly China) | 37 | 13 | 35.1% |
| Süper Lig (Turkey) | 20 | 9 | 45.0% |
| Liga NOS (Portugal) | 50 | 31 | 62.0% |
| LaLiga | 96 | 81 | 84.4% |
| 1.Bundesliga | 87 | 80 | 92.0% |

Players leaving Brazilian, Chinese and Turkish clubs drop out of the analysis
far more often than players leaving the Bundesliga. Closing the FIFA-edition
leak made this worse, for a reason worth knowing: the pre-move edition has to
find the player at his *selling* club, and FIFA 15-18 carry few Brazilian
clubs and no Chinese Super League clubs at all. The leaky post-move snapshot
found him at his new European club instead. Richarlison (Fluminense to Watford,
2017) is one of the players lost this way. **Any regional claim made on the
survivors is conditional on that.** Full table in `results/attrition.csv`.

**3. The regional gap leans on FIFA's ratings and status inputs, not an
explicit nationality flag, but no single input can be pinned down.** On the
audited model, `src/fta/proxy.py` retrains without each feature and remeasures
the largest region-vs-rest gap (2.59 M EUR), with a paired bootstrap interval
over the same holdout rows. Dropping `Ability_Potential` removes the most
(0.50 M EUR, interval -1.19 to +1.16), then `Ability_Overall` (0.38); no
feature's interval excludes zero. A second measurement contrasts shuffling a
feature across all regions with shuffling it within each region: both damage
accuracy alike, so the difference isolates the gap that travels through the
feature's *differences between regions*. It is largest for `Ability_Potential`
(0.47), `Selling_Club_Strength` (0.24), `Intl_Reputation` (0.22) and
`Log_Wage` (0.18), and near zero for the explicit `Home_Nation_Transfer`. That
is consistent with the limitation below: FIFA's ratings, wages and reputation
scores are themselves judgements that may lag for players outside the big
European leagues. See `results/proxy_leakage.csv`.

## What changed, and why the headline moved

The previous version of this repository published these numbers:

| Quantity | Previously published | Where it came from | Recomputed |
|---|---|---|---|
| South America mean residual | -1.30 M EUR (n=20) | hardcoded dict in `viz.py:12` | **-2.14 M EUR** (n=32), CI [-6.53, +0.86] |
| "Other" region mean residual | +2.51 M EUR (n=14) | same dict | bucket dissolved -- it was mostly failed nationality joins |
| Africa mean residual | -0.25 M EUR (n=11) | same dict | -1.81 M EUR (n=25), inconclusive |
| Max signed residual gap | 3.80 M EUR | literal, `# From previous results` | **2.59 M EUR** vs the rest (season-deflated), 2.41 (raw) |
| Max MAE ratio | 3.46 | literal | **1.17** (season-deflated), 1.16 (raw) |
| Mitigated model RMSE | 10.99 | literal | **10.43** (season-deflated), 10.19 (raw) |
| Verdict | FAIL / "Conditional Deployment" | driven by the literals above | **UNDETERMINED** |

Six changes account for the move, in rough order of impact:

1. **The numbers are now computed.** The scorecard (notebook cell 58) had every
   value except one RMSE written in by hand with the comment
   `# From previous results`, and those literals produced the FAIL verdict.
   `results/scorecard.json` is now generated, and CI fails if a committed
   figure drifts from a live rerun.
2. **The `Other` bucket was not a group of players.** It folded genuinely small
   regions together with rows where the *nationality join simply failed*. Its
   +2.51 M EUR "overvaluation" was a property of the join, not of any player
   population. Unmapped nationalities now land in an explicitly-named
   `Unmapped` bucket that is never reported as a finding.
3. **Confidence intervals.** The protocol declared 1,000 bootstrap resamples
   and n >= 30; neither was implemented, and cells used 20, 10 and 8 instead. A
   1.3M mean over 20 heavy-tailed transfers has an interval several times its
   own width. Implemented, the headline disparities stop being distinguishable
   from noise.
4. **The split is now genuinely temporal.** Notebook cell 22 built a temporal
   split and cell 26 rebound the same variable names to a random 70/30 split,
   so "out-of-sample" meant whichever cell ran last. Evaluation is now strictly
   train <= 2017 / test 2018, enforced by a distinct `TemporalSplit` type.
5. **Test-row leaks closed.** League-strength and season-mean-fee aggregates
   were computed over the full dataset including test rows. Fixed
   (`FoldSafeAggregates`).
6. **Pre-training leaks closed** (December 2026). The FIFA-edition fix in (5)
   had been declared in config but never applied, so ratings, club and
   contract still came from after the move; league strength still included each
   row's own fee; and league labels pooled different countries. See the next
   section. This is the change that turned PASS into UNDETERMINED.
7. **Each technique re-examined** (December 2026). The gap is now measured
   against the rest of the holdout with BCa intervals, adjusted for the number
   of groups tested (it was measured against an overall mean the largest
   group dominates, which moved the headline from 2.16 to 2.59 M EUR without
   changing a prediction). Prediction intervals scale with the fee; weights
   are capped and small regions pooled; the balancer and league weights are
   shrunk; Simpson flags need interval support; SHAP is interventional and
   ALE replaces PDP/ICE; the shadow model and LIME report seed spread; the
   proxy test refits the audited model; feature selection uses a one-SE rule.
   Each is shown, with and without, on the dashboard's Techniques pages.

**One caveat stated plainly:** the recomputed model is a Random Forest on a
strict join and a temporal split, with features chosen by cross-validation
inside the training seasons. It is not the notebook's `rf_weighted` on a
one-hot matrix and a random split. The claim here is not "the old model's gap
was 2.59 rather than 3.80" -- it is that the old numbers were never computed
from any model at all, and that a correctly constructed version of the same
audit finds a gap of the same sign that the current sample is too small to
confirm.

## Data leakage audit and model selection

A model should only see what a club could know before the transfer window
opens. Four inputs broke that rule:

| Leak | What the model saw | Fix |
|---|---|---|
| FIFA edition after the move | Season S was joined to FIFA S+1, released in September *after* the window. For a full-name match the FIFA club was the **buying** club 40% of the time and the selling club 5%; contract years left had median 4 (the new deal), not 2. The model was reading the new contract. | `fta.data.load_fifa` tags edition Y as season Y (`FIFA_EDITION_OFFSET = 0`): FIFA Y ships the September before the Y window. |
| League strength fitted on the training fold | A 2016 row's buying-league strength included its own fee and every 2017 fee. | `fta.features.asof_strength`: median fee over the three *prior* seasons of the full transfer history, divided by the market median and shrunk toward 1 by n / (n + 5). |
| Pooled league labels | `Super League` was China, Switzerland and Greece; `Premier Liga` Russia and Ukraine; `Primera División` was mapped to Spain (it is Argentina, Uruguay and Chile here); `Bundesliga` without "1." to Germany (it is Austria). China was spelt "China" against FIFA's "China PR", so no Chinese player ever counted as a home-nation move. | `fta.leagues`: country by club where a label is shared, FIFA spellings, league keys of the form `country · league`. |
| Age from the FIFA snapshot | Age as of the snapshot, not the move. | Age from the transfer record. |

Closing them cost accuracy, as it should: on the 2018 holdout the ten-factor
forest goes from MAE 6.09 / R² 0.71 (leaky) to 6.92 / 0.54. About 5
percentage points of attrition come with it (827 to 776 matched transfers),
nearly half of it from Brazilian and Chinese selling clubs that FIFA did not
carry.

**Feature and model selection** then ran on rolling-origin cross-validation
*inside* the training seasons (train 2015 → validate 2016; train 2015-16 →
validate 2017), so the 2018 holdout played no part in any choice.
`python scripts/select_model.py` writes `results/model_selection.csv`:

- *Kept*: the football core (contract years left, age, FIFA overall and
  potential, position, home-nation move, buying-league strength).
- *Added*: as-of selling-league, buying-club and selling-club strength (a
  Bayern or a Benfica prices differently from its league), FIFA international
  reputation, log wage at the selling club and an on-loan flag. Together they
  cut CV MAE from 7.69 to 7.20 M EUR.
- *Dropped*: the hand-built xG/xA proxies (replaced by better inputs) and
  `Passport_Premium`. Adding the passport flag back scores within one
  standard error of the best set; a nationality-derived input is never
  auto-selected, since a flag in an audited model needs evidence to stay in.
- *How the choice is made*: two folds give no usable fold-to-fold error, so
  each candidate's MAE gets a paired standard error against the best over the
  ~390 validation transfers. Candidates within one SE are tied; among them the
  smallest region-vs-rest gap wins. The CSV marks both the rule's pick
  (`selected`) and what the audit uses (`shipped`).
- *Tried and rejected*: FIFA's six face attributes, a log target with smearing
  correction, a more regularised forest and histogram gradient boosting. At
  the model stage the one-SE rule picks extra trees (within one SE of the
  forest, with a smaller gap); the forest stays as a recorded decision, because
  the out-of-bag conformal interval and the rest of the audit are built on it.

On the holdout the selected model reaches **MAE 6.20 / RMSE 10.43 / R² 0.59**,
against 6.92 / 11.01 / 0.54 for the leak-fixed ten factors, which the scorecard
keeps as `rf_ten_factors_deflated` for comparison.

## Skills demonstrated

| Area | What is exercised here |
|---|---|
| **Language & tooling** | Python 3, Jupyter notebooks, `pandas` / `numpy` for wrangling, `matplotlib` / `seaborn` for figures. |
| **Data engineering** | Reading datasets straight out of zipped archives, Unicode/accent normalization of player names, fuzzy and tiered fallback joins (`fuzzywuzzy` + short-name/long-name/lastname-season matching) to link transfer records to FIFA rating tables across five FIFA editions. |
| **Feature engineering** | A hand-designed 10-factor feature set (contract duration, age, buying-league strength, FIFA overall/potential, xG and xA proxies, passport premium, position, home-nation transfer), extended and pruned by cross-validation: as-of league and club strength on both sides of the deal (prior three seasons, shrunk toward the market), FIFA reputation, wage and loan status. |
| **Modeling** | Leakage-safe preparation (pre-window FIFA edition, as-of aggregates, temporal split) and rolling-origin model selection inside the training seasons. `scikit-learn` `RandomForestRegressor` (standard, sample-weighted and conservative/regularized variants), a `LinearRegression` baseline, and a hierarchical global-model-plus-group-residual-model strategy. Evaluation with MAE / RMSE / R². |
| **Fairness / responsible ML** | Signed-residual, MAE-gap and calibration-by-predicted-fee-bin metrics computed per group; capped inverse-frequency reweighting; stratified splits on Region × fee band; a single enforced minimum-support rule with BCa bootstrap intervals and a Bonferroni-adjusted group-vs-rest gap (`src/fta/fairness.py`); Simpson's paradox diagnostics with interval support; relative split-conformal intervals (`src/fta/conformal.py`); multi-seed "shadow model" region swaps; a drop-column refit and between-region permutation test for proxy leakage (`src/fta/proxy.py`); a proxy-aware nationality counterfactual. |
| **Uncertainty quantification** | Conformal prediction producing calibrated 90% intervals, checked for consistent coverage across regions. |
| **Explainability** | `shap` (interventional TreeExplainer against training rows, per feature and per group of correlated features) and `lime` (`LimeTabularExplainer`, averaged over five seeds with categorical inputs declared) for global and per-transfer explanations, plus accumulated local effects (ALE) curves. |
| **Reproducibility** | Every published figure is computed by `scripts/run_audit.py` into `results/`, with pinned dependencies, a Dockerised run, checksummed inputs, and a CI check that fails if a committed number drifts from a live rerun. |
| **Communication** | A written metrics plan, a stage-by-stage workflow document, annotated figures, and named real-player case studies used to sanity-check model behaviour. |

## Architecture

### Models used

| Model | Role |
|---|---|
| `rf_season_deflated` | **The audited model**: Random Forest (300 trees, `min_samples_leaf=2`) on the cross-validated extended feature set, season-deflated target. Shared by `scripts/run_audit.py` and the explorer (`fta.explorer.make_forest`). |
| `rf_ten_factors_deflated` | The same forest on the original ten factors, leak-fixed. Kept in the scorecard as a comparison. |
| `LinearRegression` baseline | Reference point for predictive performance and error shape. |
| Baseline Random Forest | The system actually under audit, trained without the engineered FIFA features. |
| `rf_standard` | Random Forest on the fairness-audit feature matrix, no reweighting (`n_estimators=300`, `max_features='sqrt'`, `min_samples_leaf=1`). |
| `rf_weighted` | Same forest trained with inverse-frequency sample weights over Region × fee band — the notebook's best fairness-performance variant on its random split; on the temporal holdout it does not beat the primary model (see the Techniques page). |
| `rf_conservative` | Regularized variant (`min_samples_leaf=5`) trading a little accuracy for smaller regional gaps. |
| Hierarchical model | Global weighted forest plus lightweight per-Region residual-correction models, with fallback to global-only predictions for thin regions. |
| 10-factor Random Forest | The standalone script's model (`predict_10_factors.py`, same temporal split and leak fixes) used for the SHAP/LIME explainability story with market value deliberately excluded. |
| Conformal wrapper | Calibrated 90% prediction intervals layered on the selected model. |

### Data model

The unit of analysis is **one transfer**. Records from the transfer dataset
(name, season, teams, leagues, fee, market value) are joined to a FIFA player-season
row (overall, potential, age, nationality, positions, contract expiry, sub-ratings),
then enriched with league-level and audit context columns:

- **Target** — `Transfer_fee`.
- **Features (primary model, `fta.pipeline.EXTENDED_FEATURES`)** —
  `Contract_Duration`, `Age_Feature`, `Ability_Overall`, `Ability_Potential`,
  `Position_Feature`, `Home_Nation_Transfer`, `Financial_Strength`,
  `Selling_League_Strength`, `Buying_Club_Strength`, `Selling_Club_Strength`,
  `Intl_Reputation`, `Log_Wage`, `On_Loan`.
- **Features (10-factor model)** — `Contract_Duration`, `Age_Feature`,
  `Financial_Strength`, `Ability_Overall`, `Ability_Potential`, `xG_Proxy`,
  `xA_Proxy`, `Passport_Premium`, `Position_Feature`, `Home_Nation_Transfer`.
- **Audit / context columns (kept out of the model inputs)** — `Nationality`,
  `Region`, `League_from`, `League_to`, `age_bucket`, `pos_group`,
  `league_median_fee_to`.

### Component layout

```mermaid
flowchart TD
    A["data/transfers.zip<br/>top250-00-19.csv"] --> C[Cleaning &<br/>name normalization]
    B["data/ratings.zip<br/>players_15..19.csv"] --> C
    C --> D[Fuzzy / tiered join<br/>transfer x FIFA player-season]
    D --> E[Feature engineering<br/>10 audit factors + context]
    E --> F[predict_10_factors.py<br/>RF + SHAP + LIME]
    E --> G[notebooks/cleaned_model_pipeline.ipynb<br/>fairness-aware variants]
    G --> H[Fairness metrics,<br/>Simpson's paradox,<br/>conformal, counterfactual]
    H --> I[viz.py]
    F --> J["plots/*.png"]
    H --> K["docs/assets/*.png"]
    I --> L["fairness_audit.png"]
```

### Repository layout

| Path | Contents |
|---|---|
| `predict_10_factors.py` | Loads transfers + FIFA ratings, engineers the 10 audit factors, trains the Random Forest, and generates the SHAP/LIME plots in `plots/`. |
| `app/` | Interactive audit explorer (Dash + Mantine): scorecard, regional disparity, join bias, proxy leakage, per-transfer predictions with intervals and SHAP/LIME, nationality counterfactuals, a page per technique showing what it changed, and a model card. Matchday theme with original SVG artwork in `app/assets/img`. See [Interactive explorer](#interactive-explorer). |
| `src/fta/pipeline.py` | The one dataset build (join, temporal split, fold-safe and as-of aggregates, features) used by the audit script, the explorer, the techniques and the tests. |
| `src/fta/leagues.py` | League-label disambiguation: country by club for shared labels, FIFA country spellings. |
| `scripts/select_model.py` | Rolling-origin CV inside the training seasons for feature, target and model choice; writes `results/model_selection.csv`. |
| `src/fta/explorer.py` | The explorer's model layer: reproduces the audit's primary model and adds conformal intervals, SHAP in M€ and counterfactuals. |
| `src/fta/techniques.py` | The notebook's fairness techniques (reweighting, stratified split, forest variants, hierarchical model, residual balancer, Simpson grids, calibration, conformal coverage, shadow model, SHAP, ALE, recalibration) rebuilt on the audit pipeline; written to `results/techniques.json`. |
| `src/fta/conformal.py` | Split-conformal helpers: relative scores and intervals that scale with the fee, coverage by fee band. |
| `src/fta/proxy.py` | Proxy-leakage test: drop-column refit with paired bootstrap intervals and a between- vs within-region permutation contrast. |
| `src/fta/impact.py` | What each technique changed: every technique scored with and without it on the same 2018 scorecard (the model rebuilt on a random split, on the post-move FIFA join, on raw fees, on the ten factors; each fairness intervention against the model it modifies; the verdict without bootstrap intervals; conformal against in-sample and constant-width intervals). Written to `results/techniques.json` under `impact`. |
| `viz.py` | Generates the headline `fairness_audit.png` chart from the region-level residuals computed in the notebook audit. |
| `notebooks/cleaned_model_pipeline.ipynb` | The canonical, fully documented audit pipeline (cleaning → feature engineering → fairness-aware modeling → Simpson's paradox diagnostics → explainability). See `docs/cleaned_model_pipeline_workflow.md` for a plain-English walkthrough of every stage. |
| `notebooks/eda_transfers_ratings.ipynb`, `notebooks/adjusted_original_notebook.ipynb` | Exploratory analysis and the earlier/original pipeline the audit started from. |
| `docs/fairness-metrics-plan.md` | Definitions of every fairness metric used and why it was chosen. |
| `docs/cleaned_model_pipeline_workflow.md` | Stage-by-stage, code-free description of the notebook pipeline. |
| `docs/next-steps.md` | Open follow-ups for hardening the audit (confidence intervals, temporal robustness, monitoring). |
| `docs/assets/` | Figures produced by the notebook audit (model comparison, Simpson's paradox, SHAP, conformal, counterfactual). |
| `plots/` | SHAP and LIME figures produced by `predict_10_factors.py`. |
| `data/` | Zipped raw source data (transfer records + FIFA ratings) and engineered CSVs under `data/processed/`. |

## How it works

### Methodology, in brief

- **Data**: historical transfer fees (`data/transfers.zip`) fuzzy-matched by
  player name and season to FIFA player ratings (`data/ratings.zip`), giving
  each transfer a snapshot of the player's ability, potential, and physical
  attributes at the time of the move.
- **Model**: a Random Forest regressor predicts `Transfer_fee`; several
  variants (standard, sample-reweighted, and a more conservative/regularized
  fit) are trained and compared, evaluated out-of-sample.
- **Fairness lens**: rather than judging the model on overall error alone,
  we break predictions down by player **nationality**, **region**, and
  **league**, and look at whether error is systematically *signed* (over- vs
  under-valuation) or *larger* for some groups than others — the same style
  of critique used for classifier audits (e.g. COMPAS), adapted to a
  regression problem. Full metric definitions live in
  `docs/fairness-metrics-plan.md`.
- **Explainability**: SHAP and LIME are used throughout to show *which*
  factors are driving each prediction, so that potentially bias-carrying
  features (e.g. nationality-linked "passport premium", "home nation"
  transfers) can be inspected directly rather than trusted blindly.

### Full audit walkthrough

#### 1. Fairness-Performance Frontier
The audit evaluates several model variants to identify the "sweet spot" between predictive accuracy and demographic fairness. As shown below, the weighted and conservative models significantly reduce the error gap between geographic regions while maintaining high overall performance.

![Model Comparison](./docs/assets/model_comparison.png)

*RMSE, MAE-gap-by-region, and the resulting fairness-vs-accuracy tradeoff for each candidate model — `rf_weighted` sits closest to the ideal bottom-left corner.*

> **Corrected.** That figure comes from the notebook's random 70/30 split.
> `src/fta/techniques.py` re-runs every variant on the audit's pipeline (strict
> join, 2015-17 / 2018 temporal split, deflated target) and the ranking does
> not survive: on the 2018 holdout the largest region-vs-rest gap is 2.59 M EUR
> for the primary model, 2.72 for `rf_weighted` (weights capped at 5×), 2.52
> for the league-error-weighted forest and 2.34 for `rf_conservative`, all
> UNDETERMINED. Only the two variants that correct by region after fitting get
> under the threshold: the hierarchical model (0.88) and the shrunk residual
> balancer (0.98), both PASS. Both
> use the region label at prediction time, which is a policy choice, not a
> free fix. Reweighting also costs data: the largest inverse-frequency weight
> is 47 times the smallest, and the effective sample size falls from 585 to
> about 133. See the **Techniques** page of the explorer and
> `results/techniques.json`.

#### 2. Simpson's Paradox Diagnostics
A critical part of the audit is detecting Simpson's Paradox—where global trends are reversed in subgroups. The heatmap below identifies specific strata (like predicted fee buckets) where bias patterns may be hidden or misleading, ensuring a deeper level of granular fairness.

![Simpson's Paradox](./docs/assets/simpsons_paradox.png)

*Share of grouping/strata combinations where a region's bias sign flips once you condition on a second factor (league tier, age, position) — a high rate (e.g. "Region", 0.67) means headline fairness numbers can mask reversed patterns underneath.*

> **Corrected.** Recomputed on the 2018 holdout, 4 of the 20 group x strata
> checks flag a possible reversal: South America by predicted-fee band (its
> negative mean holds in only 1 of 4 bands), forwards and midfielders by
> predicted-fee band, and the 25-27 age group. Many of the cells hold fewer
> than ten transfers, so these are prompts to look, not findings.

#### 3. Model Explainability (SHAP)

> **What SHAP and LIME can and cannot tell you.** Both are *surrogate*
> descriptions of a fitted model. A SHAP value says how much a feature moved
> *this model's output*; a LIME weight says how a local linear approximation of
> *this model* behaves near one point. Neither is a measurement of what football
> clubs pay, and neither licenses a causal claim about the transfer market.
> Everything below is phrased as a statement about model behaviour. An earlier
> version of this README was not, and two of its claims were wrong as a result —
> see the notes marked **Corrected**.

##### Global attribution with market value in the feature set

![SHAP Market](./docs/assets/shap_market.png)

*Beeswarm of each feature's SHAP contribution. `Market_value_in_mln` dominates
the attribution — the model's output largely tracks the market's own prior
valuation of the player, so its predictions carry whatever is in that prior.
This is a statement about where the model's output comes from, not about
whether the market's prior is correct.*

##### Ten-factor attribution, market value removed

![SHAP 10 Factors](./plots/shap_summary.png)

*With market value stripped out, `Ability_Overall` and `Ability_Potential`
account for most of the model's output variation, and `Age_Feature` pushes in
the opposite direction at high values. The nationality-linked flags
(`Passport_Premium`, `Home_Nation_Transfer`) receive low mean |SHAP|.*

> **Corrected.** This caption previously read that the low SHAP rank of the
> nationality proxies was "evidence the 10-factor model leans on merit-based
> inputs rather than pedigree". That inference does not hold. A low attribution
> on an *explicit* nationality flag says nothing about nationality entering
> through correlated features — league, club, or the FIFA ratings themselves,
> which are known to lag for players outside the major European leagues.
>
> The test the claim actually needs measures the audited quantity directly:
> retrain without each feature, remeasure the largest region-vs-rest gap, and
> contrast shuffling a feature across regions with shuffling it within them.
> On the leak-fixed primary model the between-region signal sits in
> `Ability_Potential`, `Selling_Club_Strength`, `Intl_Reputation` and
> `Log_Wage`, the FIFA judgements and status inputs, rather than in an
> explicit flag, though no single drop-column interval excludes zero. A low SHAP
> rank for a nationality flag clears nothing. Full table:
> `results/proxy_leakage.csv`, generated by `scripts/run_audit.py`.
>
> With the leak fixed, `Contract_Duration` is the second-largest attribution:
> the pre-move snapshot shows the years left on the contract being bought out,
> which is what a selling club negotiates with. Under the leak it showed the
> buying club's new contract and ranked far lower.

#### 4. LIME Scenario Analysis

Five named transfers from the joined dataset, each explained by a local linear
surrogate of the model. Every plot is stamped with the player, season and join
tier actually used; a scenario player missing from the join is now a hard error
rather than a silent substitution (`ScenarioNotFound` in
`predict_10_factors.py`). Earlier versions fell back to `df_full.head(1)` while
keeping the original title, and git history — commit "Fix player names in LIME
plots" — shows mislabelled figures were published.

##### Scenario 1: Young South American Talent (Lautaro Martínez, 2018)

Prospect moving from Argentina to Serie A (Racing Club to Inter). This scenario
used to be Richarlison (Fluminense to Watford, 2017); with the FIFA-edition
leak fixed he has no pre-move rating, because FIFA 17 does not carry
Fluminense, so the join drops him.

![LIME Young South American Talent](./plots/lime_young_south_american_talent.png)

*In the local surrogate around this transfer, high `Ability_Potential` and low
`Age_Feature` carry the largest positive weights; a current `Ability_Overall`
of 72 or below, a mid-strength buying league and a contract with a year or
less to run pull the other way. The model's output for this row is driven by
projected ceiling rather than current rating.*

##### Scenario 2: English Domestic Move (Alex Oxlade-Chamberlain, 2017)

Domestic move between top-flight English clubs (Arsenal to Liverpool).

![LIME English Domestic Move](./plots/lime_english_domestic_move.png)

*`Passport_Premium` and `Home_Nation_Transfer` take small positive local
weights for this row. The largest negative weight is `Contract_Duration` of a
year or less: he had a year left at Arsenal, which is the seller's weak
position the feature is meant to capture.*

> **Corrected.** This caption previously said the passport premium and domestic
> record "drives the fee significantly above international benchmarks". That is
> a causal claim about the market inferred from a local surrogate weight, and
> the surrogate cannot support it. Two things it does not establish: that the
> *fee* (as opposed to the model's output) responds to nationality, and that the
> effect is large relative to anything. What can be said is that the model's
> local approximation at this point assigns positive weight to two
> nationality-linked flags — which is the kind of behaviour the audit exists to
> flag and then test properly, which the proxy test above does.

##### Scenario 3: Superstar Juggernaut (Paul Pogba, 2016)

![LIME Superstar Juggernaut](./plots/lime_superstar_juggernaut.png)

*Elite `Ability_Overall` and `Ability_Potential` carry the dominant positive
local weights for the record-fee row.*

##### Scenario 4: Veteran Superstar (Cristiano Ronaldo, 2018)

![LIME Veteran Superstar](./plots/lime_veteran_superstar.png)

*Ability and age pull the local surrogate in opposite directions: high
`Ability_Overall` positive, `Age_Feature` at 33 negative, and a mid-strength
buying league (Serie A) negative too. The ten-factor model discounts age
irrespective of reputation, because reputation is not one of its inputs; the
primary model adds FIFA's international reputation for that reason.*

##### Scenario 5: Mid-tier Competitive (Daley Blind, 2018)

![LIME Mid-tier Competitive](./plots/lime_mid-tier_competitive.png)

*A deliberately unremarkable case with no single dominant weight, used as a
sanity check that the surrogate is not always attributing everything to one
feature.*

#### 5. Fair 90% Conformal Prediction
To account for uncertainty in a responsible way, the audit implements **Conformal Prediction**. This moves beyond point estimates to provide a calibrated 90% confidence interval for each player's fee. The analysis confirms that these intervals maintain consistent coverage across different regions, providing a reliable measure of "valuation risk" that doesn't penalize players based on their origin.

![Conformal Prediction](./docs/assets/conformal_prediction.png)

*Actual vs. predicted fee across the held-out test set, sorted by predicted fee, with a shaded 90% conformal interval — the band widens for high-fee outliers, showing the model correctly reports more uncertainty exactly where it is least reliable.*

#### 6. Counterfactual Fairness (Shadow Model)
We conducted a counterfactual audit using a "Shadow Model" to measure the **Geographic Premium**. By simulating a scenario where a player's region is swapped while keeping their performance stats identical, we quantified the systemic bias present in the training data. This insight allows us to calibrate our fairness-aware model to be truly blind to these historical biases.

![Counterfactual Fairness](./docs/assets/counterfactual_fairness.png)

*Distribution of the fee change predicted for the same players if they were treated as moving to Western Europe instead — a distribution centered clearly above zero would indicate a geographic premium baked into the model.*

## How to run

### Prerequisites

- Python 3.10+ (developed and tested on 3.13) with `pip`, **or** Docker.
- The bundled data (`data/transfers.zip`, `data/ratings.zip`) is already in the
  repository. No API keys, no downloads. Scripts resolve paths relative to the
  repository root, so run them from there. See `data/SOURCES.md` for provenance
  and terms, and `python scripts/fetch_data.py` to verify the archives against
  their recorded checksums.

### Install

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` is fully pinned and includes `shap` and `lime`. There is no
second install step and no `pip install` inside a notebook cell.

### Reproducing this audit

```bash
python scripts/run_audit.py    # the audit itself -> results/*.json, results/*.csv
python viz.py                  # renders fairness_audit.png from results/region_stats.json
python scripts/select_model.py # train-season CV for features/model -> results/model_selection.csv
python predict_10_factors.py   # ten-factor model + SHAP/LIME plots -> plots/
```

`scripts/run_audit.py` is the source of every published number. It prints the
join tiers, the ambiguity and attrition tables, the computed scorecard and the
per-region residuals with bootstrap intervals, and writes:

| File | Contents |
|---|---|
| `results/region_stats.json` | Per-region residual, 95% bootstrap CI, support verdict. Consumed by `viz.py`. |
| `results/scorecard.json` | The computed audit verdict for each model variant. |
| `results/attrition.csv` | Join match rate by selling league, buying league and season. |
| `results/ambiguity.csv` | Surname-collision rate and namesake ability spread by region. |
| `results/proxy_leakage.csv` | Permutation test: how much of the regional gap each feature carries. |
| `results/techniques.json` | Every notebook fairness technique re-run on the audit pipeline, plus `impact`: each technique with and without it (`fta.impact`). Consumed by the explorer's Techniques pages. |
| `results/run_metadata.json` | Row counts, seeds, package versions, feature list for the run. |
| `results/model_selection.csv` | Rolling-origin CV scores for every candidate feature set, target and model (from `scripts/select_model.py`). |

`predict_10_factors.py` trains on the season-deflated fee by default; pass
`--raw-fee` to reproduce the older inflation-confounded target. A named LIME
scenario player that is missing from the join is a hard error, not a silent
fallback to an arbitrary row — pass `--skip-missing-scenarios` to downgrade it
to a warning.

### Interactive explorer

A web UI over the same package and results, for people who will not open a
notebook:

```bash
pip install -r requirements.txt
python scripts/run_audit.py          # only if results/ is missing or stale
python -m app                        # http://127.0.0.1:8050
```

For a production-style server (works on Windows and Linux):

```bash
waitress-serve --host=0.0.0.0 --port=8050 app.main:server
```

`HOST`, `PORT` and `DASH_DEBUG=1` configure `python -m app`. The first start
fits the model (~5 s) and caches it under `.cache/`; later starts load it in
under a second, and the cache is rebuilt automatically when the data or
`src/fta` changes.

| Page | What it shows |
|---|---|
| Scorecard | The computed verdict, thresholds, model comparison and audit protocol. |
| Regional disparity | Per-region error with BCa intervals, the global mean and the threshold band, plus each region's gap to the rest with its adjusted interval. Small groups are marked inconclusive. |
| Join bias | Surname-collision rate by region and join attrition by league or season. |
| Proxy leakage | How much of the regional gap each feature carries: drop-column refit with paired intervals, and the between-region permutation effect. |
| Explore a prediction | Any matched transfer: predicted fee with an 80% conformal interval (scaled to the fee) against the actual fee, plus interventional SHAP, multi-seed LIME with its spread, and the raw inputs. Training-set transfers are flagged as in-sample. |
| Counterfactual | The same transfer with nationality changed, flags only and with wage and reputation re-mapped to the target region, plus the home-nation flag's effect across the 2018 holdout. |
| Techniques | What each technique changed. An overview charts every technique's effect (largest regional gap and RMSE, without → with, on the same 2018 scorecard), and each of 15 techniques has its own page at `/techniques/<slug>` (e.g. `/techniques/leak-free-fifa`, `/techniques/verdict-rule`): where it acts in the pipeline, the model with and without it per region, the role it played in words generated from those numbers, and how it works (formula, code, charts). Join bias, proxy leakage and the nationality flip keep their own pages. |
| Model card | Intended use, non-use, limitations, data terms and provenance. |

The UI transcribes no numbers. Audit figures come from `results/`, and
`tests/test_explorer.py` checks that the explorer's model reproduces the
committed holdout MAE exactly. It is an audit explorer, not a valuation tool:
every fee is shown with its uncertainty, and the data terms rule out
commercial use.

### Docker

The whole audit runs reproducibly in a container built on
`jupyter/scipy-notebook`, so results do not depend on a local Python:

```bash
docker compose run --rm audit        # run the audit, write results/ to the host
docker compose run --rm tests        # pytest
docker compose run --rm smoke        # nbconvert execution smoke-run of the notebooks
docker compose up lab                # JupyterLab at http://localhost:8888
```

See `docker/README.md` for details.

### Tests

```bash
pytest                                # 50 known-answer tests
python -m pytest tests/test_matching.py -v   # the join-bias tests specifically
```

CI (`.github/workflows/ci.yml`) runs two jobs on every pull request and on
pushes to `main`: `ruff` (`ruff check .`, notebooks excluded) and `pytest`.
Both are required checks on `main`, so a pull request cannot merge while
either fails.

### The notebooks

```bash
jupyter lab notebooks/cleaned_model_pipeline.ipynb
```

The notebooks are the narrative walkthrough; `src/fta` and `scripts/run_audit.py`
are the authority. Where they disagree, the package is correct — it is the part
with tests. Notebook outputs are stripped on commit
(`.pre-commit-config.yaml`) so diffs stay readable and the repository does not
carry 4.8 MB of stale rendered figures.

## Limitations

Stated up front rather than buried, because several of them cap how strong any
conclusion here can be:

1. **The transfer data is the top 250 fees per season, not all transfers.**
   Every result is conditional on the expensive tail of the market.
2. **Join attrition is not random** — 17.8% match rate for players leaving
   Brazilian clubs against 92.0% for the Bundesliga (`results/attrition.csv`),
   because FIFA 15-18 carry few Brazilian and no Chinese Super League clubs. Regional
   claims are claims about the survivors.
3. **Sample sizes are small.** The 2018 holdout has 191 matched transfers. Only two
   regions clear n >= 30. Anything below that is labelled inconclusive and must
   stay that way.
4. **FIFA ratings are opinions, not measurements**, and are known to lag for
   players outside the major European leagues. That is itself a plausible
   source of any regional pattern, and this data cannot separate it from model
   bias.
5. **SHAP and LIME describe the model, not the market.** No figure or caption
   in this repository should be read as a causal claim about what clubs pay.
