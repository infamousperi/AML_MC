# AML Mini-Challenge – Credit Card Cross-Selling

Affinity model for a credit card campaign of the "Czech Fin Banka" (PKDD'99 financial data).
All logic lives in the `xsell` package; the notebook only tells the story and shows the deliverables.

**Report:** `reports/aml_mc_credit_card_xselling.html` is the executed notebook as a self-contained HTML file (all figures embedded), so it can be shared on its own.

## Result in short

| | Baseline (logistic regression, 5 features) | Final model (tuned random forest, 46 features) |
|---|---|---|
| PR-AUC, out-of-time test | 0.39 | 0.48 |
| Buyers among top 5 % (lift) | 42 % (3.0) | 53 % (3.8) |

The campaign list (`reports/campaign_top10.csv`) contains the top 10 % of the 3,571 eligible customers without a card.

## Setup

Tested with **Python 3.14.8** on Windows.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt  # pinned versions
```

The notebook adds `src/` to the import path itself and `pytest` finds the package via `pyproject.toml`, so the `xsell` package does not need to be installed. Optionally `pip install -e .` (run in the project folder) makes it importable everywhere. Alternatively `uv sync` uses `pyproject.toml`.

The raw PKDD'99 CSV files (`account.csv`, `card.csv`, `client.csv`, `disp.csv`, `district.csv`, `loan.csv`, `order.csv`, `trans.csv`) are expected in `data/raw/`.

## Run

```bash
python -m xsell.pipeline     # builds data/processed/*.parquet (~3 s)
pytest                       # leakage, split and evaluation checks (14 tests)
jupyter lab notebooks/aml_mc_credit_card_xselling.ipynb   # full analysis, ~12 min
```

Export the executed notebook to HTML without re-running it:

```bash
jupyter nbconvert --to html notebooks/aml_mc_credit_card_xselling.ipynb --output-dir reports
```

**Reproducibility:** all random steps use a fixed seed. Across Python, pandas or operating-system versions, XGBoost (and the stacking and soft-voting ensembles that contain it) can give slightly different values; the random forest, logistic regression and all other models reproduce exactly. The texts in the notebook match the outputs of the Python 3.14.8 run.

## Structure

```
data/raw/                   raw PKDD'99 CSV files
notebooks/                  analysis notebook (German narrative, all deliverables)
reports/                    HTML report, campaign list, figures
tests/                      pytest checks for data preparation, split, balancing, buyer profile, evaluation
src/xsell/
├── config.py               paths, rollup window, lag month, eligibility rules, split shares, seed
├── pipeline.py             end-to-end build of panel, modelling, split and scoring tables
├── data/
│   ├── loading.py          read raw tables, translate Czech codes, parse dates
│   ├── months.py           integer month ids and rollup window bounds
│   └── monthly.py          monthly panel per account: balance, credit/debit turnover, flows by purpose
├── study_design/
│   ├── population.py       account base (owner, domicile, card) and population waterfall
│   ├── events.py           buyer events, pseudo events for non-buyers, scoring events
│   ├── split.py            out-of-time train / validation / test split
│   └── balancing.py        date-matched 1:1 non-buyer sample, undersampling, SMOTE check
├── features/
│   └── rollup.py           rollup features per account (levels, volatility, trends, recent ratios, prior-year window, loans, demographics)
├── modeling/
│   ├── models.py           feature sets, correlation filter, pipelines (LR, NB, tree, RF, balanced RF, HistGB, XGBoost)
│   ├── tuning.py           randomized search on the fixed train/validation split
│   ├── evaluation.py       PR-AUC, lift, precision at top fractions, bootstrap intervals, balanced evaluation, gains
│   ├── cross_validation.py time-series cross-validation with expanding window folds
│   └── robustness.py       re-evaluation over several random draws of the pseudo events
├── explanation/
│   └── explain.py          coefficients, permutation importance, SHAP, partial dependence, buyer profile vs model drivers
├── campaign/
│   └── targeting.py        top-N list overlaps, campaign list, target group profile, potential buyers by profile
├── exploration/
│   ├── eda.py              raw data quality, exploratory summaries, pipeline walkthrough
│   └── buyer_profile.py    buyer vs non-buyer tests, rule-based buyer profile and profile score
└── visualization/
    ├── data_plots.py       figures for data, study design and exploration
    └── model_plots.py      figures for model comparison and explanation
```

## Study design

- **Unit:** account, described by its owner. Cards are only issued to owners, at most one per account.
- **Population:** accounts with a junior card are excluded. The owner must be adult and the account must exist for the full rollup window at the (pseudo) event.
- **Target:** first classic or gold card. Event month = month of issue.
- **Non-buyers:** pseudo event months are allocated with monthly quotas proportional to the number of buyers per month, so the buyer rate is constant over time. No matching on similar customers.
- **Rollup window:** 12 months, ending one lag month before the event month (`m-13` to `m-2`).
- **Not used:** `order` (no date, state at end of 1998) and `loan.status` (status at end of data), both would leak future information.
- **Split:** chronological by buyer month: oldest 60 % train, next 20 % validation (model comparison, tuning, selection), most recent 20 % test (final evaluation once). Additionally a time-series cross-validation (5 expanding-window folds) on train + validation. The selected model is refit on train + validation before testing. Natural class distribution kept.
- **Robustness:** the pipeline is rebuilt with 10 random draws of the pseudo events; a rule-based buyer profile from the exploration serves as a reference score.
- **Scoring:** all eligible accounts without a card, scored as of 1999-01.
- **Class imbalance:** models on the natural distribution always use class weights; balanced data (undersampling, date-matched 1:1, SMOTE) is compared in the notebook and trained without weights.
- **Metrics:** PR-AUC for model selection and tuning, lift and precision in the top 5 % / 10 %, ROC-AUC and Brier score as complements.
- **Output:** `reports/campaign_top10.csv`, the ranked top 10 % of the scoring population.
