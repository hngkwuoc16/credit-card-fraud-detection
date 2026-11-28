# Credit Card Fraud Detection — an end-to-end, leakage-safe ML pipeline

Detecting fraudulent card transactions when only **0.17%** of transactions are fraud.
The project goes from raw CSV to a cost-aware decision threshold and a Streamlit demo, with every
modelling choice backed by an experiment and every reported number backed by a confidence interval.

**Live demo:** <https://hngkwuoc16-fraud-detection.streamlit.app/>

<!-- Sau khi deploy: chụp màn hình app, lưu thành reports/figures/app_demo.png rồi bỏ comment dòng dưới
![App demo](reports/figures/app_demo.png)
-->

## Results at a glance

Final model: **MLP (PyTorch), 5-seed ensemble**. Evaluated **once** on a held-out test set
(56,746 transactions, 95 frauds) after all choices were frozen.

| Model | PR-AUC — test (95% CI) | PR-AUC — out-of-time (train day 1 → predict day 2) |
|---|---|---|
| Random guess | 0.002 | 0.001 |
| Logistic Regression (tuned) | 0.698 (0.596 – 0.794) | 0.647 |
| **MLP ensemble** | **0.803 (0.727 – 0.877)** | **0.788** |
| MLP − LR (paired bootstrap) | **+0.105 (0.053 – 0.162)** | +0.142 (0.092 – 0.192) |

At the threshold chosen on validation (0.281), on the **test** set the MLP:

- flags **84** of 56,746 transactions, of which **72 are fraud** (precision 0.86),
- catches **76%** of frauds (recall 0.76),
- cuts the estimated cost from **14,766 USD → 4,057 USD (−72.5%)** compared with no model
  (assumptions: 3 USD to review an alert; a missed fraud loses its transaction amount).

## Dataset

[Credit Card Fraud Detection (ULB, Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 transactions by European cardholders over 2 days, 492 frauds.
`V1`–`V28` are PCA components (anonymised by the provider), plus `Time` (seconds since first transaction),
`Amount`, and the label `Class`.

## Pipeline

```mermaid
flowchart LR
    A[raw CSV] --> B[drop 1,081 exact duplicates]
    B --> C[stratified split 60/20/20]
    C --> D[train]
    C --> E[validation]
    C --> F[test - opened once]
    D --> G["preprocess: RobustScaler V1-V28; log1p + RobustScaler Amount; hour of day as sin/cos"]
    G --> H[LR: 5-fold CV for C, L1/L2, class_weight]
    G --> I[MLP: 5 seeds, early stopping on a split of train]
    H --> J[compare models + choose cost-optimal threshold on validation]
    I --> J
    J --> F
```

What each subset is used for:

| Data | Used for | Never used for |
|---|---|---|
| train | fitting scalers and weights; cross-validation for hyperparameters; MLP early stopping (15% split) | — |
| validation | comparing models; choosing the decision threshold | fitting anything |
| test | one final report | any decision |

## Key decisions and what the experiments showed

1. **Metric = PR-AUC, not accuracy.** A model that never flags anything scores 99.83% accuracy.
   ROC-AUC also looked flattering (0.80 for a useless PCA projection whose PR-AUC was 0.04).
2. **Deduplicate before splitting.** 1,081 exact duplicates (19 frauds) could otherwise land in both train and test.
3. **Stratified random split instead of a time split.** A 60/20/20 time split put validation and test entirely in
   *daytime* of day 2 (0% night transactions), while night has 3.5× the fraud rate (0.48% vs 0.14%).
   The worry that random splitting is optimistic was tested afterwards with an out-of-time experiment (see below).
4. **Outliers kept.** 82% of frauds are 3×IQR outliers on `V14` — outliers are the signal. But only ~17% of those
   outliers are fraud, so this is supervised classification, not pure anomaly detection.
5. **No PCA for modelling.** The features are already orthogonal PCA components. Re-applying PCA picked the
   heaviest-tailed columns (`V28`, `V27`) or a day/night axis; best 1-D projection PR-AUC ≈ 0.04 vs **0.759 for LDA**.
6. **`class_weight="balanced"` does not improve ranking for LR.** It shifts the intercept and inflates predicted
   probabilities 43×, which only moves the effective threshold (PR-AUC 0.789 vs 0.804, CI of difference contains 0).
   The real lever is the threshold.
7. **Regularisation barely matters here** (170k rows, 31 features): the best CV configurations differ by < 0.003
   PR-AUC; the train–CV gap is ~0.01. L1 confirmed that `V17/V14/V12/V10` carry overlapping information
   (within the fraud class they correlate at 0.63–0.85), which is why single LR coefficients are not importances.
8. **Neural networks are seed-sensitive.** The same MLP configuration scored 0.78–0.88 PR-AUC on validation
   depending on the seed; averaging 5 seeds gave 0.867 and a more stable ranking.
9. **Threshold = business decision.** The cost-optimal threshold is far below 0.5 (0.28 for the MLP, 0.04 for LR),
   halving cost versus the default 0.5.

## Honest evaluation and limitations

- **Validation → test drop** (MLP 0.867 → 0.803) is within sampling noise: the confidence intervals overlap and
  CV folds alone ranged 0.64–0.80. Recall at the frozen threshold dropped from 0.86 to 0.76 because the threshold
  was tuned on validation. On test, the cost-optimal MLP threshold would have been ≈ 0.02; it was **not** changed
  after seeing the test set.
- **Out-of-time check** (train on day 1, predict day 2): MLP 0.788 vs 0.803 on the random test split, so the random
  split was not materially optimistic on this dataset. Two days of data is still a very short horizon.
- **A hard core of frauds is indistinguishable** with these features: both models' precision collapses at
  recall ≈ 0.85–0.89. Missed frauds are mostly tiny "card-testing" amounts (median 2.22 USD), but include a few
  large ones (up to 1,097 USD) whose features look normal.
- Features are anonymised, so business-level explanations are not possible. The cost model is a simplification.
- Several MLP seeds reached their best epoch near the 60-epoch cap — longer training may help.

## Repository structure

```
├── app/
│   ├── app.py                      # Streamlit demo
│   └── sample_transactions.csv     # 200 test-set transactions (15 frauds) so the demo runs without the dataset
├── data/                           # not committed — see "How to run"
├── models/                         # trained MLP ensemble, preprocessor, thresholds (+ LR models)
├── notebooks/
│   ├── 01_eda.ipynb                # data quality, imbalance, Time/Amount, PCA checks, outliers
│   ├── 02_split.ipynb              # dedup, why not a time split, stratified 60/20/20
│   ├── 03_preprocessing.ipynb      # ColumnTransformer, scaler comparison, leakage measurement
│   ├── 04_pca_lda.ipynb            # unsupervised vs supervised projections
│   ├── 05_baseline_logreg.ipynb    # LR baseline, class_weight effect, paired bootstrap
│   ├── 06_tuning_threshold.ipynb   # 5-fold CV grid, L1 path, cost-based threshold
│   ├── 07_mlp.ipynb                # PyTorch MLP, seed variance, seed ensemble
│   └── 08_test_evaluation.ipynb    # single test evaluation + out-of-time check + error analysis
├── reports/                        # figures and final_results.json
├── src/
│   ├── data.py                     # python -m src.data   → splits + demo sample
│   ├── preprocessing.py            # build_preprocessor()
│   ├── models.py                   # LR factory (works on scikit-learn < 1.8 and ≥ 1.8)
│   ├── mlp.py                      # PyTorch model, training loop with early stopping, ensemble loading
│   ├── evaluation.py               # metrics, bootstrap CIs, business cost
│   ├── train.py                    # python -m src.train  → models/
│   ├── export_numpy.py             # convert the PyTorch ensemble to NumPy weights for lightweight serving
│   └── predict.py                  # FraudDetector class + CLI scoring (NumPy inference — no PyTorch needed)
├── requirements.txt                # runtime (app / predict, no PyTorch) — scikit-learn pinned to the version that saved the models
└── requirements-dev.txt            # + PyTorch and notebook tools
```

## How to run

```bash
pip install -r requirements-dev.txt     # requirements.txt alone is enough for the app

# 1. Download creditcard.csv from Kaggle into data/raw/, then create the splits
python -m src.data

# 2. (optional) retrain the final model — ~5 min on CPU
python -m src.train

# 3. Score a CSV from the command line
python -m src.predict app/sample_transactions.csv --out scored.csv

# 4. Launch the demo
streamlit run app/app.py
```

**On Google Colab:** clone the repo, put `creditcard.csv` in `data/raw/`, `%cd` into the repo root and run the
same commands with a leading `!` (e.g. `!python -m src.data`), or open the notebooks in order.

The notebooks reproduce every experiment in order. Note: PyTorch training is not bit-for-bit reproducible across
machines, so a retrained MLP will differ slightly from the numbers above; the reported results come from the saved
models evaluated in `08_test_evaluation.ipynb`.

## Tech stack

Python · pandas · scikit-learn (Pipeline, ColumnTransformer, GridSearchCV) · PyTorch · matplotlib/seaborn · Streamlit
