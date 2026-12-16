# XGBoost + SHAP: worked examples

Five notebooks on tree-based models (XGBoost and random forests) and model explainability with SHAP, written to be read top to bottom. The emphasis is on *process*: honest train / validation / test splits, explicit baselines, metrics that suit the problem, and explanations you can sanity-check.

| SHAP beeswarm, churn model | What the model learned about California location |
|---|---|
| ![SHAP beeswarm for the churn model](images/shap_beeswarm.png) | ![SHAP location effect on California house prices](images/shap_housing_location_map.png) |

## Notebooks

| Notebook | What it shows |
|---|---|
| [`01_churn_xgboost_shap.ipynb`](01_churn_xgboost_shap.ipynb) | **Main project.** Telco customer churn (binary classification, 27% positives). Baseline, native `xgb.train` with CV early stopping, `GridSearchCV` and Hyperopt tuning without touching the test set, native vs scikit-learn API parity, threshold analysis, and SHAP: waterfall / force plots for individual customers, beeswarm and bar plots, dependence plots. |
| [`02_diamonds_xgboost.ipynb`](02_diamonds_xgboost.ipynb) | XGBoost regression (price) and 5-class classification (cut) with native categorical features. Early stopping on a validation set, `xgb.cv`, and SHAP values in dollars for the regressor. |
| [`03_shap_scatter_plots.ipynb`](03_shap_scatter_plots.ipynb) | A short tour of SHAP dependence (scatter) plots on the Adult census data: interactions, readable categorical labels, and comparison with a partial-dependence plot. Based on the official SHAP docs example, extended with explanations. |
| [`04_random_forest_diamonds.ipynb`](04_random_forest_diamonds.ipynb) | Random forest regression on diamonds, and three ways to ask "which features matter?" (built-in importance with a random-noise sanity check, permutation importance, SHAP), ending with a head-to-head against XGBoost on identical test rows. |
| [`05_xgboost_trees_and_shap.ipynb`](05_xgboost_trees_and_shap.ipynb) | Inside a boosted model: extract and draw individual XGBoost trees (matplotlib only, no Graphviz), see how later trees correct earlier ones, then explain California house prices with SHAP, including a map of the location effect. |

## Headline results (churn notebook)

| Model | Validation accuracy | Validation ROC-AUC | Validation PR-AUC |
|---|---|---|---|
| Always predict "no churn" | 0.735 | 0.500 | 0.265 |
| XGBoost native, 100 rounds (overfit) | 0.790 | 0.831 | 0.634 |
| XGBoost native, CV-chosen rounds | 0.799 | 0.842 | 0.646 |
| XGBClassifier, GridSearchCV | 0.815 | 0.851 | 0.674 |
| XGBClassifier, Hyperopt | 0.815 | 0.852 | 0.673 |

The chosen model (Hyperopt) on the **held-out test set, evaluated once**: accuracy 0.803, ROC-AUC 0.848, PR-AUC 0.671.

What SHAP says drives churn: month-to-month contracts, short tenure, fibre-optic internet and high monthly charges raise the risk; longer contracts, long tenure, online security and tech support lower it. These are associations the model found, not proof of cause.

Diamonds: price regression test RMSE about $550 with XGBoost (R² 0.98); cut classification test accuracy 0.80 against a 0.40 baseline. On identical test rows, a tuned random forest reaches RMSE $539 and a lightly tuned XGBoost $529 (notebook 04).

California housing (notebook 05): test RMSE 0.47 (units of $100k) against 1.16 for predicting the mean, R² 0.83.

## Choices worth pointing out

- **Three splits.** Tuning and early stopping use training data (CV) or a validation set; the test set is touched once.
- **Baselines and the right metrics.** With a 73/27 class split, accuracy alone is flattering, so ROC-AUC and PR-AUC are reported, and the decision threshold is examined rather than left at 0.5.
- **Native categorical support** instead of label- or one-hot encoding, and no SMOTE (see the reasoning in notebook 01).
- **API pitfalls explained.** Why `n_estimators` is silently ignored by `xgb.train`, and why `enable_categorical` belongs to the `DMatrix`, not to the params.
- **SHAP checked, not just plotted.** Additivity (base value + SHAP values = model output) is verified numerically, and explanations are computed on test data.
- **Importance methods cross-checked.** Built-in impurity importance (with a random-noise column), permutation importance and SHAP are compared side by side rather than trusting any one.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks from this folder (they read `data/` and write to `images/`). Everything runs on CPU; most notebooks take a few minutes and notebook 04 (grid search and SHAP on deep forests) 10-15 minutes; `DEVICE = "cuda"` in the setup cell switches XGBoost to an NVIDIA GPU if you have one. Notebook 03 downloads the Adult dataset on first run (via SHAP), and notebook 02 loads the diamonds data through seaborn, so those need an internet connection the first time (notebook 05 downloads California housing through scikit-learn).

## Data and credits

- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`: the IBM Telco customer churn sample dataset, as distributed on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
- Diamonds: bundled with seaborn. Adult census: bundled with SHAP.
- Notebook 03 is adapted from the SHAP documentation's scatter-plot example.
- Other sources (Stack Overflow answers, blog posts) are linked in the notebook cell where they were used.
