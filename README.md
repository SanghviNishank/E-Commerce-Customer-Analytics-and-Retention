# E-Commerce Customer Retention, Churn & Lifetime Value Analysis

An end-to-end analytics, machine learning, NLP, and survival-modeling project examining **99,441 e-commerce orders** (**96,478 delivered**, **93,358 unique delivered-order customers**, **1,550,922 records across 9 relational tables**) from September 2016 to October 2018—delivered through a modular Python pipeline ([`src/data_pipeline.py`](src/data_pipeline.py)), a 13-phase executed notebook ([`notebooks/Analysis.ipynb`](notebooks/Analysis.ipynb)), an interactive Streamlit + Plotly dashboard ([`app.py`](app.py)), and automated `pytest` verification ([`tests/test_pipeline.py`](tests/test_pipeline.py)).

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQL-SQLite3-003B57?logo=sqlite&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-XGBoost%20%7C%20LightGBM%20%7C%20SHAP-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Survival-KM%20%2B%20Cox%20PH-2C3E50)

![Project Visual Showcase](reports/figures/project_showcase.gif)

---

## Project Overview

> **Core Question:** *Which customers are likely to stop purchasing, what operational factors drive dissatisfaction and late deliveries, how much historical revenue is exposed, and which retention strategies should the team prioritize?*

### Key Metrics at a Glance

| Metric | Value | Description |
| :--- | ---: | :--- |
| **Total Records** | `1,550,922` | Across 9 relational CSV tables (`120.34 MB`) |
| **Unique Customers (Delivered)** | `93,358` | Out of `96,096` unique customers across all statuses |
| **Delivered GMV** | `BRL 15.42M` | `BRL 13.22M` item price + `BRL 2.20M` freight |
| **Repeat Purchase Rate** | `3.0%` | `2,801` delivered-order customers placed 2+ orders |
| **Peak GMV Month** | `2017-11` | `BRL 1.15M` across `7,289` delivered orders |
| **Median Shipping Distance** | `431.9 km` | Haversine seller-to-buyer distance (`36.3%` same-state) |
| **Bad Review XGBoost** | `0.685 AUC` | `PR-AUC = 0.312` (`3.2×` over `0.097` baseline) |
| **Late Delivery XGBoost** | `0.703 AUC` | Purely pre-delivery features (`PR-AUC = 0.100`, `1.9×` baseline) |
| **Top 1–2 Star Complaint** | `50.4%` | `5,493` comments cite late/missing delivery (`93.3%` NLP acc.) |
| **High-Value At-Risk Pool** | `BRL 5.29M` | `21,800` customers in `At Risk` + `Lost — High Value` RFM tiers |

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
├── app.py                              # Interactive Streamlit + Plotly dashboard
│
├── data/
│   ├── README.md
│   └── raw/                            # 9 Olist CSV datasets (120.34 MB)
│
├── notebooks/
│   └── Analysis.ipynb                  # 59-cell, 13-phase executed study (ec: 1–27)
│
├── src/
│   ├── __init__.py
│   └── data_pipeline.py                # Shared SQL, temporal ABT, RFM, geo, NLP & survival module
│
├── tests/
│   └── test_pipeline.py                # 9 automated pytest checks
│
└── reports/
    └── figures/
        ├── project_showcase.gif        # 13-slide animated showcase (2.18 MB)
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
        └── survival_analysis.png
```

---

## Analysis Workflow (13 Phases)

```mermaid
flowchart LR
    P1["1–3. Load, SQLite CTEs & Clean<br/>93,358 x 28 ABT (0 nulls)"] --> P2["4. EDA & Correlations<br/>Churn, Drivers & States"]
    P2 --> P3["5. Churn ML + Leakage Fix<br/>Dual PR-AUC Temporal Split"]
    P1 --> P4["6–7. RFM, CLV & Dashboard<br/>8 Tiers + Strict/Heuristic CLV"]
    P1 --> P5["8–10. Categories, Cohorts & Geo<br/>Haversine Distance Map"]
    P5 --> P6["11–13. Bad Review ML + SHAP,<br/>Portuguese NLP & Survival (KM/Cox)"]
```

1. **Data Acquisition & Schema Audit:** Loads all 9 tables (`1,550,922` rows) and resolves `customer_id` (order-level) vs. `customer_unique_id` (person-level).
2. **SQL Engineering:** In-memory SQLite database with 4 CTEs and multi-table joins producing a `93,358 × 24` ABT.
3. **Data Cleaning:** Imputes missing reviews (`603` → `0` + `has_review`), delivery times (`8` → median), and payment record (`1` → mode/median), reaching **`0` nulls across `28` columns**.
4. **Exploratory Data Analysis:** Compares active vs. churned groups across revenue, unscaled review/delivery metrics, payment types, installments, states, and multicollinearity (`13` pairs with `|r| > 0.70`).
5. **Churn ML & Leakage Forensics:** Contrasts a leaky split (`ROC-AUC = 1.00` with `recency_days`) against a pre-aggregated, fan-out-free temporal split (`cutoff = 2018-07-01`, exact pre-cutoff item price match `R$11,514,968.01`), reporting **dual PR-AUC** (`maj=1` and `min=0`).
6. **RFM & Probabilistic CLV:** Builds 8 RFM segments and fits BG/NBD + Gamma-Gamma, separating **strict repeat-buyer CLV** (`n = 2,015`) from a **heuristic 12-month expected value** using historical AOV for single-order buyers.
7. **Executive Dashboard & Strategy:** Headline KPI cards, segment revenue breakdown, and 5 prioritized retention initiatives.
8. **Product Category & Seller Performance:** Ranks categories by GMV, repeat-purchase share, and freight-to-price ratio; flags slow-shipping, high-complaint sellers (`30+` orders).
9. **Monthly Growth & Cohort Retention:** Tracks monthly GMV (`2017-11` Black Friday peak: `BRL 1.15M`) and renders an `M1–M12` acquisition cohort heatmap.
10. **Geospatial Shipping Distance:** Computes vectorized **Haversine distance (km)** between postal-code centroids, mapping delivery days and revenue across all 27 Brazilian states.
11. **Actionable ML Pivot + SHAP:** Predicts **Late Delivery** (`pre-delivery` features, `ROC-AUC = 0.7025`) and **1–2 Star Bad Reviews** (XGBoost `0.6853`, LightGBM `0.6829`) on a chronological split, explained with **SHAP**.
12. **Portuguese Review Text NLP:** Classifies complaint themes across `1–2 Star` comments and trains a TF-IDF (1–2 n-gram) Logistic Regression (`93.3%` accuracy) to extract top positive/negative terms.
13. **Survival Analysis:** Fits **Kaplan–Meier** cumulative repeat curves (`SurvfuncRight`) and **Cox Proportional Hazards** regression (`PHReg`) adjusting for delivery time, review score, order value, and purchase month.

---

## Key Results Summary

### Churn Classification (Leak-Free Temporal Split, `81,265` Customers, `289.2:1` Imbalance)

| Model | ROC-AUC | PR-AUC (`churned=1`, base `0.9966`) | PR-AUC (`active=0`, base `0.0034`) |
| :--- | ---: | ---: | ---: |
| Logistic Regression | `0.6178` | `0.9977` | `0.0179` |
| XGBoost | `0.5980` | `0.9974` | `0.0108` |
| LightGBM | `0.5323` | `0.9969` | `0.0076` |
| Random Forest | `0.5373` | `0.9972` | `0.0043` |

### Actionable Order-Level ML (Chronological 80/20 Split)

| Target | Model | Test Base Rate | ROC-AUC | PR-AUC |
| :--- | :--- | ---: | ---: | ---: |
| **Late Delivery** *(pre-delivery features)* | XGBoost | `0.052` | **`0.7025`** | `0.0995` |
| **1–2 Star Bad Review** | XGBoost | `0.097` | **`0.6853`** | **`0.3121`** |
| **1–2 Star Bad Review** | LightGBM | `0.097` | `0.6829` | `0.3109` |

### RFM Segments (`n = 93,358`) & Heuristic 12-Month CLV

- **Top RFM Segments:** `Loyal / High Value` (`22,072`, `BRL 5.20M`, `75.0%` churn), `At Risk — High Value` (`10,996`, `BRL 2.69M`, `100%`), `Lost — High Value` (`10,804`, `BRL 2.60M`, `100%`), `Champions` (`991`, `BRL 0.37M`, `74.0%`).
- **Strict BG/NBD + GG (2,015 repeat buyers):** Mean `BRL 28.11`, median `BRL 7.63`, max `BRL 1,376.66`, total `BRL 56,645`.
- **Heuristic 12m CLV (all 93,358 buyers using historical AOV):** Mean `BRL 3.49`, median `BRL 1.62`, total `BRL 325,641` across 4 distinct tiers (`Platinum`: `4,668` / `40.2%`, `Gold`: `14,004` / `26.0%`, `Silver`: `28,008` / `22.0%`, `Bronze`: `46,678` / `11.9%`).

### Supply, Geospatial, NLP & Survival Highlights

- **Top Categories by GMV:** `health_beauty` (`BRL 1.41M`), `watches_gifts` (`BRL 1.26M`), `bed_bath_table` (`BRL 1.23M`); `bed_bath_table` shows `10%` repeat-buyer order share.
- **Shipping Distance Correlations:** `r(distance, delivery_days) = +0.393` | `r(distance, freight_value) = +0.392`.
- **1–2 Star Complaint Themes:** Late / Not Delivered (`50.4%`, `5,493`), Cancel / Refund / Support (`18.2%`, `1,986`), Wrong / Missing Item (`15.3%`, `1,661`), Damaged / Defective (`7.1%`, `772`), Quality / Disappointed (`6.7%`, `730`).
- **Cox PH Hazard Ratios (time-to-second-order):** `Purchase Month` (`HR = 0.84`, `p < 0.01`), `Delivery Days` (`HR = 0.93`, `p = 0.01`), `First Review Score` (`HR = 1.02`, `p = 0.25`).

---

## Individual Charts Gallery

<details>
<summary><b>Click to expand all 13 static figures</b></summary>

<br>

**1. Executive Dashboard**
![Executive Dashboard](reports/figures/executive_dashboard.png)

**2. Churn Overview (Unscaled)**
![Churn Overview](reports/figures/churn_overview.png)

**3. Churn Drivers**
![Churn Drivers](reports/figures/churn_drivers.png)

**4. Revenue at Risk & Geographic Patterns**
![Revenue at Risk](reports/figures/revenue_at_risk.png)

**5. Feature Correlations**
![Correlation Analysis](reports/figures/correlation_analysis.png)

**6. RFM Customer Segmentation**
![RFM Segmentation](reports/figures/rfm_segmentation.png)

**7. CLV — Strict Repeat vs. Heuristic Forecast**
![CLV Analysis](reports/figures/clv_analysis.png)

**8. Product Categories & Seller Performance**
![Category and Seller Analysis](reports/figures/category_seller_analysis.png)

**9. Monthly GMV Trend & Cohort Retention Heatmap**
![Cohort and Revenue Trends](reports/figures/cohort_revenue_trends.png)

**10. Geospatial Shipping Distance (Haversine km)**
![Geospatial Distance](reports/figures/geospatial_distance.png)

**11. Bad Review & Late Delivery ML + SHAP**
![Bad Review SHAP](reports/figures/bad_review_shap.png)

**12. Portuguese Review NLP**
![Review NLP Insights](reports/figures/review_nlp_insights.png)

**13. Survival Analysis (Kaplan–Meier & Cox PH)**
![Survival Analysis](reports/figures/survival_analysis.png)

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

# 1. Run the automated pipeline tests
pytest -v

# 2. Launch the interactive dashboard
streamlit run app.py

# 3. Open the full 13-phase notebook
jupyter notebook notebooks/Analysis.ipynb
```
