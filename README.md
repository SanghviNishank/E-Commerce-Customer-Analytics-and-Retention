# E-Commerce Customer Retention, Churn & Machine Learning Benchmark

An end-to-end analytics, machine learning, NLP, and survival-modeling project analyzing **99,441 e-commerce orders** (**96,478 delivered**, **93,358 unique delivered-order customers**, **1,550,922 records across 9 relational tables**) from September 2016 to October 2018.

The repository combines four connected components:
- **Exploratory & Business Analytics Notebook** — [`notebooks/Analysis.ipynb`](notebooks/Analysis.ipynb) (`13` executed phases)
- **9-Model, 15-Metric ML Benchmark Notebook** — [`notebooks/ML_Modeling.ipynb`](notebooks/ML_Modeling.ipynb) (strict chronological 70/15/15 split)
- **Interactive Dashboard** — [`app.py`](app.py) (`5`-tab Streamlit + Plotly app)
- **Shared Pipeline & Automated Tests** — [`src/data_pipeline.py`](src/data_pipeline.py) & [`tests/test_pipeline.py`](tests/test_pipeline.py) (`9` pytest checks)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQL-SQLite3-003B57?logo=sqlite&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-XGBoost%20%7C%20LightGBM%20%7C%20SHAP-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Survival-KM%20%2B%20Cox%20PH-2C3E50)

![Project Visual Showcase](reports/figures/project_showcase.gif)

---

## Project Overview

> **Core Questions:** *Which customers stop purchasing, how much historical revenue is exposed, what operational factors trigger 1–2 star reviews and late deliveries, and which ML classifier performs best across imbalanced evaluation metrics?*

### Headline Metrics at a Glance

| Metric | Value | Source |
| :--- | ---: | :--- |
| **Total Records Loaded** | `1,550,922` | 9 relational CSV tables (`120.34 MB`) |
| **Unique Customers (Delivered)** | `93,358` | Out of `96,096` unique customers across all statuses |
| **Delivered GMV** | `BRL 15.42M` | `BRL 13.22M` item price + `BRL 2.20M` freight |
| **Repeat Purchase Rate** | `3.0%` | `2,801` delivered-order customers placed 2+ orders |
| **Peak GMV Month** | `2017-11` | `BRL 1.15M` across `7,289` delivered orders |
| **Median Shipping Distance** | `431.9 km` | Haversine seller-to-buyer distance (`36.3%` same-state) |
| **High-Value At-Risk Pool** | `BRL 5.29M` | `21,800` customers (`At Risk` + `Lost — High Value` RFM) |
| **Late-Delivery Risk Lift** | `5.9×` | Bad-review rate jumps `9.19% → 53.99%` when late |
| **Top 1–2 Star Complaint** | `50.4%` | `5,493` Portuguese comments cite late/missing delivery (`93.3%` NLP acc.) |
| **Champion ML Classifier** | `Gradient Boosting` | Composite Avg Rank `2.43 / 9` (`Log Loss = 0.2784`, `Brier = 0.0757`) |

*All monetary values are in **Brazilian Real (BRL / `R$`)**.*

---

## Project Structure

```text
ECommerce Analysis/
├── .gitignore
├── LICENSE
├── pytest.ini
├── README.md
├── requirements.txt
├── app.py                              # 5-tab interactive Streamlit + Plotly dashboard
│
├── data/
│   ├── README.md                       # Table inventory & schema overview
│   └── raw/                            # 9 Olist CSV tables (120.34 MB, 1,550,922 rows)
│       ├── olist_customers_dataset.csv
│       ├── olist_geolocation_dataset.csv
│       ├── olist_order_items_dataset.csv
│       ├── olist_order_payments_dataset.csv
│       ├── olist_order_reviews_dataset.csv
│       ├── olist_orders_dataset.csv
│       ├── olist_products_dataset.csv
│       ├── olist_sellers_dataset.csv
│       └── product_category_name_translation.csv
│
├── notebooks/
│   ├── Analysis.ipynb                  # 59-cell, 13-phase analytics & modeling study
│   └── ML_Modeling.ipynb               # 9-model, 15-metric ML classification benchmark
│
├── src/
│   ├── __init__.py
│   └── data_pipeline.py                # Shared SQL, temporal ABT, RFM, geo, NLP & survival module
│
├── tests/
│   └── test_pipeline.py                # 9 automated pytest checks
│
└── reports/
    └── figures/                        # 66 exported PNG figures + 2 animated GIFs (10.97 MB)
        ├── project_showcase.gif        # 13-slide analytics showcase GIF (2.18 MB)
        ├── streamlit_app_demo.gif      # 5-tab live Streamlit app demo GIF (1.63 MB)
        ├── streamlit_tab1_overview.png
        ├── streamlit_tab2_rfm.png
        ├── streamlit_tab3_categories.png
        ├── streamlit_tab4_geo.png
        ├── streamlit_tab5_cohorts_nlp.png
        ├── executive_dashboard.png
        ├── churn_overview.png
        ├── churn_drivers.png
        ├── revenue_at_risk.png
        ├── correlation_analysis.png
        ├── rfm_segmentation.png
        ├── clv_analysis.png
        ├── category_seller_analysis.png
        ├── cohort_revenue_trends.png
        ├── geospatial_distance.png
        ├── bad_review_shap.png
        ├── review_nlp_insights.png
        ├── survival_analysis.png
        ├── ml_eda_01_*.png … ml_eda_09_*.png      # 9 univariate/bivariate/multivariate EDA plots
        ├── ml_<model>_{cm,roc,pr}.png             # 27 per-model Confusion Matrix, ROC & PR plots
        ├── ml_final_*.png                         # 4 combined comparison & heatmap figures
        └── ml_best_*.png                          # 3 champion SHAP, calibration & threshold plots
```

---

## 1. Analytics Study — [`notebooks/Analysis.ipynb`](notebooks/Analysis.ipynb)

```mermaid
flowchart LR
    P1["1–3. Load, SQLite CTEs & Clean<br/>93,358 x 28 ABT (0 nulls)"] --> P2["4. EDA & Correlations<br/>Churn, Drivers & States"]
    P2 --> P3["5. Churn ML + Leakage Fix<br/>Dual PR-AUC Temporal Split"]
    P1 --> P4["6–7. RFM, CLV & Dashboard<br/>8 Tiers + Strict/Heuristic CLV"]
    P1 --> P5["8–10. Categories, Cohorts & Geo<br/>Haversine Distance Map"]
    P5 --> P6["11–13. Bad Review ML + SHAP,<br/>Portuguese NLP & Survival (KM/Cox)"]
```

### Summary of the 13 Executed Phases
1. **Data Acquisition & Schema Audit:** Loads all 9 tables (`1,550,922` rows) and distinguishes `customer_id` (order-level) from `customer_unique_id` (person-level).
2. **SQL Engineering:** In-memory SQLite database with 4 CTEs and multi-table joins producing a `93,358 × 24` ABT.
3. **Data Cleaning:** Imputes missing reviews (`603` → `0` + `has_review`), delivery times (`8` → median), and payment record (`1` → mode/median), producing **`93,358 × 28`** with **`0` nulls**.
4. **EDA & Multicollinearity:** Compares active vs. churned groups across revenue, review score (`4.30` vs. `4.11`), delivery time (`8.0d` vs. `13.1d`), payment type, installments, states (`SP`, `RJ`, `MG` >62% of churned revenue), and `13` collinear feature pairs (`|r| > 0.70`).
5. **Churn ML & Leakage Audit:** Contrasts a leaky split (`ROC-AUC = 1.00` with `recency_days`) against a pre-aggregated, fan-out-free temporal split (`cutoff = 2018-07-01`, exact pre-cutoff item price match `BRL 11,514,968.01`, `289.2:1` imbalance), reporting **dual PR-AUC** (`LR`: `ROC-AUC = 0.6178`, `PR(maj=1) = 0.9977`, `PR(min=0) = 0.0179`).
6. **RFM & Probabilistic CLV:** Builds 8 RFM segments (`21,800` HV inactive buyers, `BRL 5.29M` historical revenue) and separates **strict repeat-buyer BG/NBD + Gamma-Gamma CLV** (`2,015` buyers: mean `BRL 28.11`, median `BRL 7.63`, total `BRL 56,645`) from a **heuristic 12-month expected value** using historical AOV (all `93,358` buyers: mean `BRL 3.49`, median `BRL 1.62`, total `BRL 325,641`).
7. **Executive Dashboard & Strategy:** 4 KPI cards, segment revenue breakdown, and 5 prioritized retention initiatives.
8. **Product Categories & Sellers:** Top GMV category `health_beauty` (`BRL 1.41M`), `bed_bath_table` repeat-buyer order share (`10%`), freight-to-price ratios, and worst-performing 30+ order sellers (up to `63%` 1–2★ rate).
9. **Monthly Growth & Cohort Retention:** Black Friday peak `2017-11` (`BRL 1.15M`, `7,289` orders) and `M1–M12` cohort retention heatmap (`M1` avg `0.45%`, `M2` avg `0.30%`).
10. **Geospatial Shipping Distance:** Vectorized Haversine distance (`median 431.9 km`, `36.3%` same-state; `r(distance, delivery) = +0.393`, `r(distance, freight) = +0.392`).
11. **Actionable ML + SHAP:** Pre-delivery Late Delivery XGBoost (`ROC-AUC = 0.7025`, `PR-AUC = 0.0995`) and Bad Review XGBoost (`ROC-AUC = 0.6853`, `PR-AUC = 0.3121`) with SHAP feature rankings.
12. **Portuguese Review Text NLP:** Complaint theme classification (`Late / Not Delivered`: `50.4%`, `Cancel / Refund / Support`: `18.2%`, `Wrong / Missing Item`: `15.3%`, `Damaged / Defective`: `7.1%`, `Quality / Disappointed`: `6.7%`) and TF-IDF + Logistic Regression (`93.3%` accuracy).
13. **Survival Analysis:** Kaplan–Meier cumulative repeat curves (`SurvfuncRight`) and Cox Proportional Hazards (`PHReg`: `Delivery Days HR = 0.93, p = 0.01`; `Purchase Month HR = 0.84, p < 0.01`).

---

## 2. ML Classification Benchmark — [`notebooks/ML_Modeling.ipynb`](notebooks/ML_Modeling.ipynb)

Structured one-task-per-cell supervised benchmark predicting **`is_bad_review` (`1–2 Stars`, Class `1`) vs. `3–5 Stars` (Class `0`)** across **`95,832` delivered reviewed orders** and **`28` engineered features**.

- **Strict Chronological 70 / 15 / 15 Split:**
  - `Train`: `67,082` rows (`2016-09-15 → 2018-04-15`, `13.90%` bad reviews)
  - `Validation`: `14,375` rows (`2018-04-15 → 2018-06-21`, `10.73%`) — tunes each model's F1-optimal threshold
  - `Test`: `14,375` rows (`2018-06-21 → 2018-08-29`, `9.54%`) — untouched holdout evaluated on **all 15 metrics**
- **Zero-Leakage Preprocessing:** Smoothed category target encoding, median imputation, and `StandardScaler` fitted strictly on `Train`.
- **9 Independent Model Sections:** Each model includes intuition, initialization, training, prediction, validation-only threshold tuning, test evaluation, metrics table, classification report, Confusion Matrix, ROC curve, PR curve, and pros/cons.

### Held-Out Test Set Leaderboard (Sorted by Composite Average Rank)

| Model | Thr | Acc | Prec | Recall | Spec | F1 | ROC-AUC | PR-AUC | Log Loss | Brier | MCC | Kappa | Bal Acc | Fit (s) | Avg Rank |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting** | `0.178` | `0.8831` | `0.3736` | `0.3341` | `0.9409` | `0.3527` | `0.6912` | `0.3129` | **`0.2784`** | **`0.0757`** | `0.2892` | `0.2887` | `0.6375` | `42.12` | **`2.43`** |
| **AdaBoost** | `0.323` | `0.8897` | `0.4015` | `0.3180` | `0.9500` | `0.3549` | **`0.6942`** | **`0.3172`** | `0.3465` | `0.0935` | `0.2979` | `0.2955` | `0.6340` | `21.55` | `2.86` |
| **XGBoost** | `0.217` | **`0.8971`** | **`0.4417`** | `0.2983` | **`0.9602`** | **`0.3561`** | `0.6868` | `0.3077` | `0.2796` | `0.0760` | **`0.3094`** | **`0.3025`** | `0.6293` | `3.03` | `3.00` |
| LightGBM | `0.169` | `0.8739` | `0.3417` | `0.3479` | `0.9293` | `0.3448` | `0.6843` | `0.3081` | `0.2803` | `0.0761` | `0.2750` | `0.2750` | `0.6386` | `0.75` | `4.14` |
| Random Forest | `0.204` | `0.8769` | `0.3490` | `0.3363` | `0.9339` | `0.3425` | `0.6844` | `0.3101` | `0.2805` | `0.0762` | `0.2747` | `0.2746` | `0.6351` | `5.57` | `4.71` |
| Gaussian Naive Bayes | `0.996` | `0.8877` | `0.3895` | `0.3136` | `0.9482` | `0.3475` | `0.6663` | `0.2384` | `1.6360` | `0.1398` | `0.2888` | `0.2868` | `0.6309` | `0.03` | `6.43` |
| Decision Tree | `0.150` | `0.8379` | `0.2658` | **`0.3968`** | `0.8844` | `0.3183` | `0.6807` | `0.2823` | `0.2843` | `0.0777` | `0.2364` | `0.2304` | **`0.6406`** | `0.60` | `6.57` |
| Logistic Regression | `0.156` | `0.8552` | `0.2904` | `0.3589` | `0.9076` | `0.3210` | `0.6817` | `0.2767` | `0.2866` | `0.0786` | `0.2427` | `0.2410` | `0.6332` | `0.26` | `7.00` |
| KNN (`k=25`) | `0.280` | `0.8893` | `0.3896` | `0.2830` | `0.9532` | `0.3278` | `0.6576` | `0.2742` | `0.5414` | `0.0803` | `0.2733` | `0.2692` | `0.6181` | **`0.008`** | `7.86` |

- **Champion Diagnostics (`Gradient Boosting`):** Best `Log Loss` (`0.2784`) and `Brier` (`0.0757`), `#2` `ROC-AUC` (`0.6912`) and `PR-AUC` (`0.3129`, **`3.3×`** baseline `0.0954`). Top SHAP drivers: `delay_days`, `delivery_days`, `cat_bad_rate_enc`, `delay_ratio`, `n_items`, `is_multi_item`. Error analysis confirms most missed bad reviews (`FN = 913`) arrived early/on-time (`mean delay -10.56d`).

---

## 3. Interactive Dashboard — [`app.py`](app.py)

![Streamlit App Live Demo](reports/figures/streamlit_app_demo.gif)

A 5-tab **Streamlit + Plotly** dashboard with live sidebar filters (**State**, **RFM Segment**, **Top-25 Category**, **Last Purchase Date Range**):
1. **Overview & Trends:** Filtered KPI metrics, monthly GMV/orders dual-axis chart, and churn split donut.
2. **RFM & Target Export:** Interactive segment revenue/value charts and **one-click CSV download** of filtered target customers.
3. **Categories & Sellers:** Top-15 categories by GMV colored by bad-review rate and seller latency vs. complaint scatter (`30+` orders).
4. **Geospatial Distance:** Brazil state revenue/churn `scatter_geo` map and delivery latency vs. Haversine distance bins.
5. **Cohorts & Review NLP:** Interactive monthly retention heatmap and `1–2★` Portuguese complaint themes bar chart.

<details>
<summary><b>Click to expand all 5 live Streamlit screenshots</b></summary>

<br>

**Tab 1 — Overview & Trends**
![Streamlit Overview Tab](reports/figures/streamlit_tab1_overview.png)

**Tab 2 — RFM & Target Export**
![Streamlit RFM Tab](reports/figures/streamlit_tab2_rfm.png)

**Tab 3 — Categories & Sellers**
![Streamlit Categories Tab](reports/figures/streamlit_tab3_categories.png)

**Tab 4 — Geospatial Distance**
![Streamlit Geospatial Tab](reports/figures/streamlit_tab4_geo.png)

**Tab 5 — Cohorts & Review NLP**
![Streamlit Cohorts and NLP Tab](reports/figures/streamlit_tab5_cohorts_nlp.png)

</details>

---

## 4. Shared Pipeline & Tests

- **[`src/data_pipeline.py`](src/data_pipeline.py):** Reusable functions for loading CSVs, building the SQLite CTE ABT, cleaning, leak-free temporal ABT (pre-aggregated per `order_id`), RFM segmentation, vectorized Haversine distance, category/seller summaries, cohort retention, order-level ML features, offline Portuguese TF-IDF NLP, and right-censored survival data.
- **[`tests/test_pipeline.py`](tests/test_pipeline.py):** `9` automated `pytest` checks covering Haversine accuracy, raw schemas, ABT cleaning, zero join fan-out, RFM conservation, cohort `M0 = 100%`, geo/category/seller outputs, Portuguese NLP, and survival/ML datasets (`9 passed, 0 warnings`).

---

## Key Charts Gallery

<details>
<summary><b>Click to expand key figures from Analysis.ipynb (13 charts)</b></summary>

<br>

![Executive Dashboard](reports/figures/executive_dashboard.png)
![Churn Overview](reports/figures/churn_overview.png)
![Churn Drivers](reports/figures/churn_drivers.png)
![Revenue at Risk](reports/figures/revenue_at_risk.png)
![Correlation Analysis](reports/figures/correlation_analysis.png)
![RFM Segmentation](reports/figures/rfm_segmentation.png)
![CLV Analysis](reports/figures/clv_analysis.png)
![Category and Seller Analysis](reports/figures/category_seller_analysis.png)
![Cohort and Revenue Trends](reports/figures/cohort_revenue_trends.png)
![Geospatial Distance](reports/figures/geospatial_distance.png)
![Bad Review SHAP](reports/figures/bad_review_shap.png)
![Review NLP Insights](reports/figures/review_nlp_insights.png)
![Survival Analysis](reports/figures/survival_analysis.png)

</details>

<details>
<summary><b>Click to expand key ML benchmark & diagnostic figures (ML_Modeling.ipynb)</b></summary>

<br>

![Late vs Items Interaction](reports/figures/ml_eda_09_interaction.png)
![All 9 Confusion Matrices](reports/figures/ml_final_confusion_matrices.png)
![Overlaid ROC Curves](reports/figures/ml_final_roc_curves.png)
![Overlaid PR Curves](reports/figures/ml_final_pr_curves.png)
![Metrics Heatmap and Generalization](reports/figures/ml_final_metrics_heatmap.png)
![Champion SHAP Summary](reports/figures/ml_best_shap_summary.png)
![Champion Calibration Curve](reports/figures/ml_best_calibration.png)
![Champion Threshold Curve](reports/figures/ml_best_threshold_curve.png)

</details>

---

## Tech Stack

`Python 3.12` · `Pandas` · `NumPy` · `SciPy` · `Statsmodels` · `SQLite3` · `Scikit-Learn` · `XGBoost` · `LightGBM` · `SHAP` · `Lifetimes` · `Matplotlib` · `Seaborn` · `Plotly` · `Streamlit` · `Pillow` · `Pytest`

---

## How to Run

```bash
# Setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Run automated tests
pytest -v

# 2. Launch the interactive dashboard
streamlit run app.py

# 3. Open the notebooks
jupyter notebook notebooks/Analysis.ipynb
jupyter notebook notebooks/ML_Modeling.ipynb
```
