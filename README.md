# Empirical Investigation of Customer Retention, Churn Predictability, and Lifetime Value in Non-Contractual E-Commerce

**A Reproducible Relational Data Engineering, Diagnostic Machine Learning, and Probabilistic Modeling Study on the Brazilian E-Commerce Marketplace (Olist, 2016–2018)**

[![Python](https://img.shields.io/badge/Python-3.12.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![SQLite](https://img.shields.io/badge/SQL-SQLite3%20(In--Memory)-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost%20%7C%20LightGBM-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Lifetimes](https://img.shields.io/badge/CLV-BG%2FNBD%20%2B%20Gamma--Gamma-2C3E50)](https://github.com/CamDavidsonPilon/lifetimes)
[![Dataset](https://img.shields.io/badge/Dataset-Olist%20(1.55M%20rows)-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Currency Note:** All monetary values are denominated in **Brazilian Real** (ISO 4217: **BRL**, symbol `R$`).

---

## Abstract

This repository presents an end-to-end empirical investigation of customer retention, churn predictability, value segmentation, and probabilistic lifetime value estimation across **99,441 marketplace orders** (**96,478 delivered**, **93,358 unique delivered-order customers**, **1,550,922 relational records**) from the Brazilian e-commerce marketplace **Olist** (September 2016 – October 2018; delivered orders spanning September 15, 2016 – August 29, 2018). The study evaluates whether historical transactional, fulfillment, payment, and review-feedback signals can reliably identify customers at risk of non-return in a **non-contractual, low-repeat marketplace regime**.

Using an in-memory SQLite pipeline with four Common Table Expressions (CTEs) and multi-table joins, we construct a customer-level **Analytical Base Table (ABT)** of `93,358 × 28` observations and features (`16` non-redundant features retained for modeling). Three principal empirical findings emerge:

1. **Structural One-Time-Buyer Regime:** Exactly **97.00%** (`90,557 / 93,358`) of delivered-order customers place only one order, giving a true person-level repeat-purchase rate of **3.00%** (`2,801` repeat customers; `3.12%` across all order statuses; `2.16%` after collapsing same-day orders for daily BTYD modeling). Under a static 90-day inactivity definition referenced to `2018-10-17`, **89.75%** (`83,789`) of customers are classified as inactive, accounting for **BRL 13.84M** (`89.8%`) of the **BRL 15.42M** delivered Gross Merchandise Value (GMV).
2. **Target Leakage Collapse vs. Genuine Predictive Difficulty:** A naive stratified split retaining `recency_days` alongside a recency-defined label induces **degenerate data leakage** (ROC-AUC `0.9999–1.0000` across Logistic Regression, Random Forest, XGBoost, and LightGBM). Under a strict **temporal split** (`cutoff = 2018-07-01`), the cohort yields **81,265** pre-cutoff customers with only **280** returning buyers (`0.34%`, imbalance ratio **289:1**). With class-imbalance weighting, ROC-AUC drops to **`0.4632–0.6185`**, demonstrating near-chance individual-level discrimination.
3. **Boundary Failure of Parametric CLV Under Zero-Inflation:** Fitting a **BG/NBD + Gamma-Gamma** model yields degenerate heterogeneity parameters (`r = 0.0163`, `α = 70.6569`, `a = 0.103`, `b = 0.018`), a mean 90-day purchase forecast of **`0.0064`**, and a 12-month CLV with **median BRL 0.00**, **mean BRL 0.61**, and **total BRL 56,645**—collapsing all `93,358` customers into a single quantile tier (`Platinum`). We therefore pivot to **historical RFM segmentation**, identifying **21,800** high-value inactive customers (`At Risk — High Value` and `Lost — High Value`) associated with **BRL 5.29M** in historical revenue as candidates for controlled reactivation experiments.

Beyond reproducing the executed study in [`notebooks/Analysis.ipynb`](notebooks/Analysis.ipynb), this README includes a **post-hoc methodological audit** verifying calendar-time confounding and right-censoring in delivery latency, effective label-window truncation, multi-table join fan-out risks, evaluation-metric orientation under extreme imbalance, and explicit separation of implemented vs. planned scope.

---

## Table of Contents

1. [Research Questions & Contributions](#1-research-questions--contributions)
2. [Repository Structure](#2-repository-structure)
3. [Data Architecture & Schema](#3-data-architecture--schema)
4. [Methodology & Analytical Pipeline](#4-methodology--analytical-pipeline)
5. [Empirical Findings & Visual Evidence](#5-empirical-findings--visual-evidence)
   - [5.1 Churn Scale & Group Baseline](#51-churn-scale--group-baseline)
   - [5.2 Behavioral Drivers](#52-behavioral-drivers)
   - [5.3 Revenue at Risk & Geographic Patterns](#53-revenue-at-risk--geographic-patterns)
   - [5.4 Correlation Structure & Multicollinearity](#54-correlation-structure--multicollinearity)
6. [Predictive Modeling & Leakage Forensics](#6-predictive-modeling--leakage-forensics)
7. [Customer Segmentation & Probabilistic CLV](#7-customer-segmentation--probabilistic-clv)
8. [Executive Synthesis & Experimentation Framework](#8-executive-synthesis--experimentation-framework)
9. [Implemented vs. Planned Scope Matrix](#9-implemented-vs-planned-scope-matrix)
10. [Critical Methodological Audit & Threats to Validity](#10-critical-methodological-audit--threats-to-validity)
11. [Reproducibility & GitHub Upload Guide](#11-reproducibility--github-upload-guide)
12. [Future Research Agenda](#12-future-research-agenda)
13. [References & Citation](#13-references--citation)

---

## 1. Research Questions & Contributions

> **Central Research Question:** *In a non-contractual e-commerce marketplace dominated by single-purchase customers, which customers are likely to stop purchasing, how much historical revenue is exposed, and do predictive or probabilistic models outperform descriptive segmentation for retention prioritization?*

| ID | Sub-Question | Method | Primary Empirical Answer |
| :--- | :--- | :--- | :--- |
| **RQ1** | What is the true person-level repeat rate after resolving surrogate IDs? | Key audit (`customer_id` vs. `customer_unique_id`) & SQL aggregation | **3.00%** delivered (`2,801 / 93,358`); **3.12%** all statuses (`2,997 / 96,096`); **2.16%** daily-collapsed (`2,015 / 93,358`). |
| **RQ2** | How do satisfaction, delivery time, payment type, and geography relate to inactivity? | Group comparisons, Pearson `r`, state-level aggregation | 1★ vs. 5★ churn: `92.6%` vs. `88.8%`. Mean delivery: `8.0d` active vs. `13.1d` churned *(confounded; see [Section 10](#10-critical-methodological-audit--threats-to-validity))*. |
| **RQ3** | Can supervised classifiers predict future return without target leakage? | LR, RF, XGBoost, LightGBM (leaky vs. temporal `2018-07-01` split) | **No**: ROC-AUC drops from `0.9999–1.0000` (leaky) to `0.4632–0.6185` (temporal, 289:1 imbalance). |
| **RQ4** | Are BG/NBD + Gamma-Gamma CLV models well-identified at ~2.2% repeat frequency? | `lifetimes` MLE (`penalizer_coef=0.01`, 12-month horizon) | **No**: Zero-inflation collapses all tiers to `BRL 0.00` (total 12m CLV = `BRL 56,645`). |
| **RQ5** | How should retention resources be prioritized given negative modeling results? | 8-tier RFM segmentation + historical revenue sizing | Target **21,800** `At Risk` / `Lost — High Value` buyers (`BRL 5.29M` historical revenue) via randomized holdout experiments. |

### Key Scholarly Contributions

- **Transparent Negative-Result Reporting:** Preserves both the leaked baseline and failed temporal/BTYD experiments to illustrate common pitfalls in applied customer analytics.
- **Boundary-Condition Documentation for BTYD Models:** Demonstrates empirically how BG/NBD + Gamma-Gamma degenerates when `P(frequency > 0) ≈ 0.022`.
- **Independent Post-Hoc Audit:** Quantifies calendar-time drift, right-censoring, join fan-out risks, and metric-orientation distortion using direct raw-CSV checks.

---

## 2. Repository Structure

```text
ECommerce Analysis/
├── .gitignore                        # Excludes checkpoints, cache, venvs, OS metadata
├── LICENSE                           # MIT License
├── README.md                         # Full research report & repository documentation
├── requirements.txt                  # Pinned runtime dependencies (Python 3.12.10)
│
├── data/
│   ├── README.md                     # Schema overview, Kaggle source & Git LFS note
│   └── raw/                          # 9 Olist relational CSV tables (120.34 MB, 1,550,922 rows)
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
│   └── Analysis.ipynb                # Executed end-to-end study (47 cells, portable paths)
│
└── reports/
    └── figures/                      # 7 exported composite PNG figures (1.30 MB, 150 DPI)
        ├── churn_overview.png
        ├── churn_drivers.png
        ├── revenue_at_risk.png
        ├── correlation_analysis.png
        ├── rfm_segmentation.png
        ├── clv_analysis.png
        └── executive_dashboard.png
```

> **Path Portability:** [`notebooks/Analysis.ipynb`](notebooks/Analysis.ipynb) automatically resolves `PROJECT_ROOT`, `DATA_DIR` (`data/raw/`), and `FIGURES_DIR` (`reports/figures/`) via `pathlib.Path`, so it executes identically whether launched from the repository root or from inside `notebooks/`.

---

## 3. Data Architecture & Schema

Full raw file metadata and download instructions are documented in [`data/README.md`](data/README.md).

### Entity–Relationship Diagram

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : "customer_id (1:1 per order)"
    ORDERS ||--|{ ORDER_ITEMS : "order_id"
    ORDERS ||--|{ ORDER_PAYMENTS : "order_id"
    ORDERS ||--o{ ORDER_REVIEWS : "order_id"
    PRODUCTS ||--o{ ORDER_ITEMS : "product_id"
    SELLERS ||--o{ ORDER_ITEMS : "seller_id"
    CATEGORY_TRANSLATION ||--o{ PRODUCTS : "product_category_name"
    GEOLOCATION }o--o{ CUSTOMERS : "zip_code_prefix"
    GEOLOCATION }o--o{ SELLERS : "zip_code_prefix"

    CUSTOMERS {
        string customer_id PK "Order-level key (99,441 unique)"
        string customer_unique_id "True person key (96,096 unique)"
        int customer_zip_code_prefix
        string customer_city
        string customer_state
    }
    ORDERS {
        string order_id PK
        string customer_id FK
        string order_status "8 states; 96,478 delivered"
        datetime order_purchase_timestamp
        datetime order_approved_at
        datetime order_delivered_carrier_date
        datetime order_delivered_customer_date
        datetime order_estimated_delivery_date
    }
    ORDER_ITEMS {
        string order_id FK
        int order_item_id "Line sequence (1..21)"
        string product_id FK
        string seller_id FK
        float price
        float freight_value
    }
    ORDER_PAYMENTS {
        string order_id FK
        int payment_sequential
        string payment_type "5 types"
        int payment_installments
        float payment_value
    }
    ORDER_REVIEWS {
        string review_id "98,410 unique"
        string order_id FK "98,673 unique"
        int review_score "1 to 5 stars"
        string review_comment_message "58.7% missing"
    }
    PRODUCTS {
        string product_id PK
        string product_category_name "73 unique; 610 missing"
        float product_weight_g
    }
    SELLERS {
        string seller_id PK
        int seller_zip_code_prefix
        string seller_state "23 states"
    }
    CATEGORY_TRANSLATION {
        string product_category_name PK "UTF-8 BOM header"
        string product_category_name_english
    }
    GEOLOCATION {
        int geolocation_zip_code_prefix "19,015 unique"
        float geolocation_lat
        float geolocation_lng
        string geolocation_state "27 states"
    }
```

### Data-Quality Highlights

- **Order statuses (`n = 99,441`):** `delivered` (`96,478`), `shipped` (`1,107`), `canceled` (`625`), `unavailable` (`609`), `invoiced` (`314`), `processing` (`301`), `created` (`5`), `approved` (`2`).
- **Delivered revenue breakdown (`order_items`, `n = 96,478` delivered orders):** Item price = **BRL 13,221,498.11**; freight = **BRL 2,198,275.64**; total GMV = **BRL 15,419,773.75**.
- **Key missingness:** `orders.order_delivered_customer_date` (`2,965`, `3.0%`), `orders.order_delivered_carrier_date` (`1,783`, `1.8%`), `orders.order_approved_at` (`160`, `0.2%`), `order_reviews.review_comment_title` (`87,656`, `88.3%`), `order_reviews.review_comment_message` (`58,247`, `58.7%`), `products.product_category_name` (`610`, `1.9%`).
- **Payment row distribution (`n = 103,886`):** `credit_card` (`76,795`), `boleto` (`19,784`), `voucher` (`5,775`), `debit_card` (`1,529`), `not_defined` (`3`).

### Reconciling Repeat-Purchase Rate Definitions

| Scope / Unit of Observation | Total Entities | Repeat Count | Rate | Exact Definition |
| :--- | ---: | ---: | ---: | :--- |
| Order-level ID excess (`customers`) | `99,441` orders | `3,345` extra IDs | `3.36%` | `1 − (96,096 / 99,441)`; counts excess orders rather than distinct buyers |
| Person-level, all order statuses | `96,096` customers | `2,997` buyers | **`3.12%`** | Distinct `customer_unique_id` with ≥ 2 distinct `order_id`s |
| Person-level, delivered orders (`abt_clean`) | `93,358` customers | `2,801` buyers | **`3.00%`** | Distinct `customer_unique_id` with `frequency >= 2` |
| Daily-collapsed BTYD (`lifetimes`, `freq='D'`) | `93,358` customers | `2,015` buyers | **`2.16%`** | Collapses multiple orders placed on the same calendar day |

### Temporal Span

- **All orders:** `2016-09-04 21:15:19` to `2018-10-17 17:30:18`
- **Delivered orders:** `2016-09-15 12:16:38` to `2018-08-29 15:00:37`
- **Static ABT reference date (`T_ref`):** `2018-10-17` (90-day cutoff: `2018-07-19`; min observed `recency_days = 48.0`)
- **Temporal ML split cutoff (`T_cut`):** `2018-07-01` (effective *delivered* label window ends `2018-08-29` — **`60` calendar days**)

---

## 4. Methodology & Analytical Pipeline

```mermaid
flowchart TD
    A["Phase 1: Data Acquisition<br/>9 CSVs | 1,550,922 rows | Key Audit"] --> B["Phase 2: SQLite Engineering<br/>In-Memory DB | 4 CTEs | 5-Table Join"]
    B --> C["Analytical Base Table (ABT)<br/>93,358 customers x 24 cols"]
    C --> D["Phase 3: Data Cleaning<br/>Imputation + 4 Flags -> 28 cols (0 nulls)"]
    D --> E["Phase 4: EDA & Diagnostics<br/>Churn, Drivers, Geography, Correlations"]
    D --> F["Phase 5a: Leaky Split (Diagnostic)<br/>Stratified 80/20 | 16 features incl. recency"]
    A --> G["Phase 5b: Temporal Split<br/>Cutoff: 2018-07-01 | 81,265 cust | 289:1"]
    F -. "Leakage Detected (AUC = 1.00)" .-> G
    D --> H["Phase 6.1: RFM Segmentation<br/>8 Value & Risk Tiers"]
    A --> I["Phase 6.2: BG/NBD + Gamma-Gamma<br/>12-Month Probabilistic CLV"]
    H --> J["Phase 7: Executive Synthesis<br/>Dashboard & 5 Retention Experiments"]
    I -. "Zero-Inflation Collapse" .-> J
```

### Formal Target Definitions

Let $T_{\text{ref}} = \text{2018-10-17}$ and $t_i^{\max}$ be customer $i$'s latest delivered purchase timestamp:

$$r_i = \text{round}\!\left(T_{\text{ref}} - t_i^{\max}\right) \text{ [days]}, \qquad y_i^{\text{static}} = \mathbb{I}\!\left(r_i > 90\right).$$

For the leakage-free temporal evaluation at cutoff $T_{\text{cut}} = \text{2018-07-01}$, features $\mathbf{x}_i^{<T_{\text{cut}}}$ are constructed strictly from pre-cutoff delivered orders, and the target indicates non-return thereafter:

$$y_i^{\text{temp}} = \mathbb{I}\!\left(\text{count}_i\!\left[T_{\text{cut}},\, T_{\text{end}}\right] = 0\right).$$

### Cleaning Rules & Clean ABT Summary (`93,358 × 28`, `0` nulls)

- **Missing reviews (`603`, `0.65%`):** Imputed with `0` (distinct from `1–5`) plus binary indicator `has_review ∈ {0, 1}` — non-reviewers show higher inactivity (**`93.4%`**) than reviewers (**`89.7%`**).
- **Missing delivery metrics (`8`, `0.01%`):** Median imputation (`10.2` days delivery, `-11.8` days delay).
- **Missing payment record (`1`, `0.001%`):** Mode / median imputation.
- **Derived binary indicators:** `has_review` (`92,755` yes / `603` no), `is_repeat_customer` (`2,801`, `3.0%`), `had_late_delivery` (`7,771`, `8.3%`), `left_bad_review` (`12,125`, `13.0%`).

| Feature | Mean | Std | Min | Q25 | Median | Q75 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `recency_days` | `285.75` | `152.59` | `48.00` | `162.00` | `267.00` | `394.00` | `761.00` |
| `frequency` | `1.03` | `0.21` | `1.00` | `1.00` | `1.00` | `1.00` | `15.00` |
| `monetary` (price only, BRL) | `141.62` | `215.69` | `0.85` | `47.65` | `89.73` | `154.74` | `13,440.00` |
| `total_revenue` (price + freight, BRL) | `165.17` | `226.29` | `9.59` | `63.01` | `107.78` | `182.51` | `13,664.08` |
| `avg_review_score` (`0` = missing) | `4.13` | `1.32` | `0.00` | `4.00` | `5.00` | `5.00` | `5.00` |
| `avg_delivery_days` | `12.57` | `9.55` | `0.50` | `6.80` | `10.20` | `15.70` | `209.60` |
| `avg_delay_days` (negative = early) | `-11.15` | `10.14` | `-146.00` | `-16.20` | `-11.80` | `-6.40` | `189.00` |

**Delivered Order Frequency Distribution:** `1 order`: `90,557` (`97.00%`) | `2`: `2,573` (`2.76%`) | `3`: `181` (`0.19%`) | `4`: `28` (`0.03%`) | `5`: `9` | `6`: `5` | `7`: `3` | `9`: `1` | `15`: `1`.

---

## 5. Empirical Findings & Visual Evidence

### 5.1 Churn Scale & Group Baseline

![Churn Overview](reports/figures/churn_overview.png)

*Figure 1: Overall inactivity rate (`89.8%` / `83,789`), historical revenue exposure (`BRL 13.84M` vs. `BRL 1.58M`), and comparative group means. In Panel 3, `Avg Review Score` and `Avg Delivery Days` are scaled by `×30` and `×10` for shared-axis plotting; exact unscaled metrics appear below.*

| Metric | Active (`n = 9,569`, `10.2%`) | Churned (`n = 83,789`, `89.8%`) | Difference (C − A) |
| :--- | ---: | ---: | ---: |
| Total Historical Revenue (BRL) | `1,576,619` | `13,843,155` | `+12,266,536` |
| Mean Revenue per Customer (BRL) | `164.76` | `165.21` | `+0.45` |
| Mean Review Score (`0` = missing) | `4.30` | `4.11` | `-0.19` |
| Mean Delivery Time (days) | `8.0` | `13.1` | `+5.1` (`+62%`) |
| Late Delivery Rate | `8.8%` | `8.3%` | `-0.5 pp` |
| Bad Review Rate (`1–2★`) | `9.8%` | `13.4%` | `+3.6 pp` (`+37%` rel.) |
| Repeat Customer Rate | `3.3%` | `3.0%` | `-0.3 pp` |

Mean spend is nearly identical across active (`BRL 164.76`) and churned (`BRL 165.21`) groups, confirming that non-return spans the full expenditure distribution.

### 5.2 Behavioral Drivers

![Churn Drivers](reports/figures/churn_drivers.png)

*Figure 2: Six-panel comparison of review scores, delivery-time distributions, late deliveries, payment methods, and installment plans. Minor visual polish issues are logged in [Section 10.6](#106-code--visualization-hygiene-notes).*

| Dimension | Subgroup | Churn Rate | Lift vs. Baseline (`89.8%`) |
| :--- | :--- | ---: | ---: |
| **Review Score** | `1★` / `2★` / `3★` / `4★` / `5★` | `92.6%` / `91.7%` / `91.6%` / `90.1%` / `88.8%` | `+2.8 pp` (`1★`) to `-1.0 pp` (`5★`) |
| **Delivery Timeliness** | On Time vs. Late | `89.8%` vs. `89.2%` | `-0.6 pp` *(see audit)* |
| **Payment Method** | Credit Card (`77.2%`) / Boleto (`20.0%`) / Other | `89.9%` / `90.5%` / `82.0%` | `+0.7 pp` (`Boleto`) |
| **Installments** | `1x` / `2–3x` / `4–6x` / `7–10x` / `11–24x` | `89.3%` / `89.8%` / `90.4%` / `90.7%` / `89.5%` | `-0.5 pp` to `+0.9 pp` |

Customer-level benchmarks (SQL Phases 2.3–2.4): Credit card `72,027` (`77.2%`, mean `3.5` installments, median `3.0`, max `24`), Boleto `18,717` (`20.0%`), Voucher `3,591` (`3.8%`), Debit `1,470` (`1.6%`). Delivery mean `12.6d` vs. estimated `23.7d` (mean delay `-11.2d`, worst `189d`). Review averages: `5★` `58.3%`, `4★` `19.9%`, `3★` `8.4%`, `2★` `3.1%`, `1★` `9.6%`.

### 5.3 Revenue at Risk & Geographic Patterns

![Revenue at Risk](reports/figures/revenue_at_risk.png)

*Figure 3: Customer revenue density (medians: `BRL 107` active vs. `BRL 108` churned), top-10 states by churned historical revenue, top-15 states by churn rate (`n ≥ 100`), and Pareto exposure (top 20% threshold: `≥ BRL 209`).*

- **Top Revenue Exposure States:** `SP` (`BRL 5.1M`, `34,503` churned), `RJ` (`BRL 1.9M`, `10,821`), `MG` (`BRL 1.6M`, `9,960`) — Southeast core accounts for **>62%** (`~BRL 8.6M`) of churned historical revenue.
- **Highest Churn-Rate States (`n ≥ 100`):** `AL` (`94.1%`, `n=387`), `RO` (`93.5%`, `n=230`), `CE` (`93.1%`, `n=1,257`), `MA` (`93.0%`, `n=698`).
- **Pareto High-Value Cohort (`total_revenue ≥ BRL 209`, top 20%):** `16,780` churned customers representing **`BRL 7,411,896`** (`53.5%` of churned revenue; mean `BRL 441.71`). The top 10% of that cohort (`1,678` customers) represents **`BRL 2,189,636`** in historical revenue (arithmetic upper bound, not causal recovery).

### 5.4 Correlation Structure & Multicollinearity

![Correlation Analysis](reports/figures/correlation_analysis.png)

*Figure 4: Lower-triangular Pearson correlation matrix (`24` numeric columns) and univariate correlations with `churned`.*

- **Top positive correlations with `churned`:** `recency_days` (`+0.4744`, *target-defining*), `avg_delivery_days` (`+0.1611`, *confounded*), `n_bad_reviews` (`+0.0333`), `left_bad_review` (`+0.0323`).
- **Top negative correlations with `churned`:** `avg_delay_days` (`-0.0970`, *estimate compression*), `avg_review_score` (`-0.0438`), `min_review_score` (`-0.0430`), `customer_lifetime_days` (`-0.0331`).
- **Multicollinearity (`|r| > 0.70`):** **`13` collinear pairs** detected *(Cell 33 prose mentions "12")*, led by `monetary ↔ total_revenue` (`0.996`), `avg_review_score ↔ min_review_score` (`0.996`), `avg_installments ↔ max_installments` (`0.992`), `n_bad_reviews ↔ left_bad_review` (`0.987`), `monetary ↔ avg_item_price` (`0.918`), `frequency ↔ is_repeat_customer` (`0.909`), and `uses_credit_card ↔ uses_boleto` (`-0.907`). Redundant columns were pruned to **`16` modeling features**.

---

## 6. Predictive Modeling & Leakage Forensics

All models use `RANDOM_STATE = 42`, stratified 80/20 splits, and `StandardScaler` fit strictly on the training fold for Logistic Regression (unscaled features for trees).

### Phase I — Leaky Baseline (Diagnostic Counterexample)

`X`: `93,358 × 16` (`train = 74,686`, `test = 18,672`, churn `89.8%`). Including `recency_days` while $y = \mathbb{I}(r > 90)$ lets every learner memorize the labeling rule:

| Model | ROC-AUC | Recall | Precision | F1 |
| :--- | ---: | ---: | ---: | ---: |
| Logistic Regression (`class_weight='balanced'`) | `1.0000` | `0.9856` | `1.0000` | `0.9927` |
| Random Forest (`300` trees, `depth=10`, `balanced`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| XGBoost (`300` trees, `depth=6`, `lr=0.1`) | `0.9999` | `0.9971` | `0.9998` | `0.9984` |
| LightGBM (`300` trees, `depth=8`, `lr=0.1`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` |

### Phase II — Temporal Redesign (`cutoff = 2018-07-01`, `289:1` Imbalance)

Eligible pre-cutoff cohort: **`81,265`** customers (`80,985` churned = **`99.66%`**, `280` returned = **`0.34%`**). `train = 65,012` (`224` active), `test = 16,253` (`~56` active):

| Model | Imbalance Handling | ROC-AUC | PR-AUC (`churned=1`)* | Opt. Threshold | Recall | Precision | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | `class_weight='balanced'` | **`0.6185`** | **`0.9976`** | `0.0000` | `1.0000` | `0.9966` | `0.9983` |
| Random Forest | `class_weight='balanced_subsample'` | `0.5229` | `0.9970` | `0.3467` | `1.0000` | `0.9966` | `0.9983` |
| XGBoost | `scale_pos_weight=289.2`, `aucpr` | `0.5931` | `0.9975` | `0.9986` | `1.0000` | `0.9966` | `0.9983` |
| LightGBM | `is_unbalance=True` | `0.4632` | `0.9963` | `0.0042` | `1.0000` | `0.9966` | `0.9983` |

> **\*PR-AUC Baseline Caveat:** `average_precision_score(y_test_t, y_prob)` scores the **majority** class (`churned = 1`), whose constant-classifier baseline is **`0.9966`**. Thus `0.9976` represents only `+0.0010` lift over no-skill, and F1 maximization trivially predicts every test row as churned (`Recall = 1.0000`, `Precision = 0.9966`). Scoring the **minority** class (`active = 0`, baseline `0.0034`) makes performance transparency far clearer.

---

## 7. Customer Segmentation & Probabilistic CLV

### 7.1 RFM Value Segmentation

Because `97%` of customers have `frequency = 1`, `F_score` uses custom bins (`1→1`, `2→3`, `3→4`, `≥4→5`) while `R_score` (inverted) and `M_score` use quintiles.

![RFM Segmentation](reports/figures/rfm_segmentation.png)

*Figure 5: Customer count, historical revenue, and observed churn rate across eight RFM tiers (`n = 93,358`). Tiers with `R ≤ 3` exhibit `100.0%` churn **by construction** because their recency exceeds 90 days.*

| RFM Segment | Customers | `% Cust` | Revenue (BRL) | `% Rev` | Mean Rev (BRL) | Churn `%` | Action |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Loyal / High Value** | `22,072` | `23.6%` | `5,195,895` | `33.7%` | `235.41` | `75.0%` | Retain & nurture |
| **At Risk — High Value** | `10,996` | `11.8%` | `2,687,448` | `17.4%` | `244.40` | `100.0%` | **Priority 1** win-back test |
| **Lost — High Value** | `10,804` | `11.6%` | `2,599,118` | `16.9%` | `240.57` | `100.0%` | **Priority 2** selective test |
| Potential Loyalists | `11,150` | `11.9%` | `2,511,293` | `16.3%` | `225.23` | `100.0%` | 2nd-order incentive |
| Lost — Low Value | `15,389` | `16.5%` | `845,721` | `5.5%` | `54.96` | `100.0%` | Low-cost / passive |
| Recent Customers | `14,425` | `15.5%` | `788,959` | `5.1%` | `54.69` | `73.0%` | 1st→2nd order onboarding |
| At Risk — Low Value | `7,531` | `8.1%` | `422,704` | `2.7%` | `56.13` | `100.0%` | Low-cost automation |
| **Champions** | `991` | `1.1%` | `368,635` | `2.4%` | `371.98` | `74.0%` | VIP / referral program |
| **Total** | **`93,358`** | **`100.0%`** | **`15,419,773`** | **`100.0%`** | **`165.17`** | **`89.8%`** | — |

Combined **`At Risk — High Value` + `Lost — High Value`**: **`21,800` customers**, **`BRL 5,286,567`** historical revenue.

### 7.2 BG/NBD + Gamma-Gamma CLV Estimation

Fitted on daily-aggregated delivered orders (`96,478` orders, `93,358` customers, `2,015` repeat buyers = `2.2%`, `penalizer_coef = 0.01`, price-only monetary value, 12-month horizon, `1%`/month discount rate):

![CLV Analysis](reports/figures/clv_analysis.png)

*Figure 6: Collapse of parametric CLV tiering under 97.8% zero repeat frequency (`p50 = p80 = p95 = BRL 0.00`, assigning all `93,358` customers to `Platinum`).*

| Diagnostic | Value | Meaning |
| :--- | ---: | :--- |
| BG/NBD `(r, α, a, b)` | `(0.0163, 70.6569, 0.103, 0.018)` | Near-zero baseline purchase intensity |
| `E[purchases, 90d]` mean / p90 / max | `0.0064` / `0.0105` / `2.4375` | Heavy mass concentrated at zero |
| `CLV_12m` mean / median / max / total | `0.61` / `0.00` / `1,376.66` / `56,645` (BRL) | Extreme zero-inflation vs. BRL 15.42M hist. GMV |
| Single-buyer fallback root cause | `monetary_value = 0.0` for `frequency == 0` | Forces `CLV_12m = 0` for all `91,343` one-time buyers |
| Naive campaign test (10% @ BRL 50/ea) | Cost `BRL 466,750` vs. CLV `BRL 56,645` | Implied ROI = **`-88%`** |

---

## 8. Executive Synthesis & Experimentation Framework

![Executive Dashboard](reports/figures/executive_dashboard.png)

*Figure 7: Executive summary combining four KPI cards with segment revenue and qualitative churn-driver ranking.*

All scenario values below are **illustrative planning assumptions** reproduced from Cell 45 of [`notebooks/Analysis.ipynb`](notebooks/Analysis.ipynb), **not** causally validated forecasts. Each proposal should be deployed as a **randomized holdout A/B test** measuring incremental margin net of discount cannibalization:

| # | Priority | Initiative | Target Cohort | Assumed Scenario (Notebook Cell 45) | Est. Cost | Est. Return |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Critical** | Second-Purchase Incentive | `90,557` one-time buyers | 10–15% off within 30d; `5%` convert (`4,528` orders) | `~BRL 150K` | `~BRL 740K` (`~393%` ROI) |
| 2 | **Critical** | High-Value Win-Back | `10,996` `At Risk — HV` | Personalized email; `10%` reactivate (`1,100` buyers) | `~BRL 55K` | `~BRL 268K` (`~387%` ROI) |
| 3 | **High** | Regional Logistics Upgrade | `AL`, `RO`, `CE` | Local carriers / hubs; `13d → 8d` target SLA | Varies | Long-term SLA uplift |
| 4 | **High** | Review Recovery Program | `12,125` 1–2★ reviewers | 48h apology + resolution + voucher (`20%` recovery) | `~BRL 120K` | Brand & churn protection |
| 5 | **Ongoing** | VIP Loyalty Program | `991` Champions + `22,072` Loyal/HV | Free shipping, early access, priority support | `~BRL 200K`/yr | Protects `BRL 5.6M` base |

**Aggregate illustrative scenario:** `BRL 1,008,000+` revenue vs. `~BRL 525,000` cost (`~BRL 483,000+` net; `~92%+` ROI).

---

## 9. Implemented vs. Planned Scope Matrix

| Component Referenced in Notebook Intro | Status | Evidence / Notes |
| :--- | :---: | :--- |
| 9-table CSV ingestion & schema audit | Implemented | Cells 4, 7 (`1,550,922` rows) |
| SQLite DB, CTEs, JOINs, `CASE WHEN`, `JULIANDAY()` | Implemented | Cells 9, 12, 14, 17, 20 |
| SQL Window Functions (`ROW_NUMBER()`, `AVG() OVER()`) | Not executed | Mentioned in Cell 16 prose; Cell 17 uses `GROUP BY` |
| Data cleaning & 28-column ABT | Implemented | Cells 22, 24 (`0` nulls) |
| `45+` features & NLTK sentiment analysis | Not executed | `28` ABT features built; `nltk` not installed |
| `20+` visualizations (Matplotlib, Seaborn, Plotly) | Partial | `7` static PNGs (`19` chart axes + `4` KPI cards); no Plotly |
| LR, RF, XGBoost, LightGBM (leaky + temporal) | Implemented | Cells 35, 39 |
| SMOTE oversampling | Not executed | Mentioned in Cell 38; only class weights applied |
| SHAP explainability | Not executed | Package installed (`0.54.1`) but not imported |
| 8-tier RFM segmentation | Implemented | Cell 41 |
| BG/NBD + Gamma-Gamma CLV (`lifetimes`) | Implemented | Cell 43 |
| Interactive Streamlit dashboard | Not executed | Static `executive_dashboard.png` exported |
| Geolocation spatial joins (`1.0M` rows) | Not executed | Loaded into SQLite but unused downstream |

---

## 10. Critical Methodological Audit & Threats to Validity

Independent verification directly against `data/raw/*.csv` documents **six core validity threats**:

### 10.1 Calendar-Time Confounding & Right-Censoring in Delivery Metrics

| Purchase Month | Delivered Orders | Mean Delivery (d) | Mean Delay (d) | Implied Est. Window (d) | Max Delivery (d) | Late Rate |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2018-01` | `7,069` | `14.08` | `-12.22` | `26.30` | `191.46` | `6.56%` |
| `2018-02` | `6,555` | `16.95` | `-7.58` | `24.53` | `208.35` | `15.99%` |
| `2018-03` | `7,003` | `16.30` | `-5.73` | `22.03` | `103.76` | `21.36%` |
| `2018-04` | `6,798` | `11.50` | `-12.18` | `23.68` | `108.36` | `5.31%` |
| `2018-05` | `6,749` | `11.42` | `-11.47` | `22.89` | `143.41` | `8.24%` |
| `2018-06` | `6,099` | `9.24` | `-18.53` | `27.77` | `136.78` | `1.36%` |
| `2018-07` | `6,159` | `8.96` | `-10.73` | `19.69` | `77.73` | `4.48%` |
| `2018-08` | `6,351` | `7.73` | `-7.45` | `15.18` | **`50.84`** | **`10.39%`** |

1. **Operational drift:** Actual delivery fell from `16.95d` to `7.73d` while implied estimated delivery windows compressed from `27.77d` to `15.18d`, explaining why `avg_delay_days` correlates negatively (`-0.0970`) with inactivity.
2. **Right-censoring:** In `Aug–Oct 2018`, `48` orders remain `shipped` and `23` remain `invoiced`, capping August `max_delivery` at `50.84d`. Causal inference requires **survival analysis** or **cohort-month fixed effects**.

### 10.2 Effective Label-Window Truncation

`orders_after` in Cell 37 filters to `order_status == 'delivered'` between `2018-07-01` and `2018-10-17`. Since zero delivered orders exist after **`2018-08-29`**, the effective prediction window is **`60` days**, not `108` days.

### 10.3 Many-to-Many Join Fan-Out Risk (Cell 37)

Cell 37 merges `orders_before` sequentially with `order_items`, `order_reviews`, and `order_payments` prior to customer aggregation, risking double-counting on multi-item / multi-review / multi-payment orders. (In contrast, the SQLite CTE query in Cell 20 properly aggregates each table separately before joining.)

### 10.4 Revenue Definition Shift

Phases 2.5, 4, and 6.1 define `total_revenue = price + freight_value` (`BRL 15.42M`), whereas Phases 5.3 and 6.2 use `price` only (`BRL 13.22M`).

### 10.5 Minor SQL, Temporal & Circularity Notes

- Cells 12 and 20 select non-aggregated `customer_city` / `customer_state` under `GROUP BY customer_unique_id` (valid in SQLite, non-deterministic for movers).
- Late-June orders reviewed *after* `2018-07-01` are not filtered on `review_answer_timestamp < CUTOFF_DATE`.
- Five RFM tiers show `100.0%` churn mechanically because `R_score ≤ 3` exceeds 90 days.

### 10.6 Code & Visualization Hygiene Notes

- `reports/figures/churn_overview.png` Panel 3 rescales metrics (`×30`, `×10`) without axis unit labels; `churn_drivers.png` has overlapping annotation text in Panel 3 and missing Unicode star glyphs in Panel 4; `executive_dashboard.png` slightly clips bottom-row labels.
- Inline `subprocess.check_call(['pip', 'install', ...])` remains inside Cells 35 and 43 (dependencies are now pinned in [`requirements.txt`](requirements.txt)).
- Minor prose-vs-output typos in the original notebook: Cell 33 writes "12 pairs" (`13` printed); Cell 44 leaves median CLV unverified (`BRL 0.00` printed); Cell 45 subtitle pairs `96,096` total customers with `BRL 15.4M` delivered revenue (`93,358` customers).

---

## 11. Reproducibility & GitHub Upload Guide

### Run Locally

```bash
# 1. Clone and enter the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd "<your-repo-name>"

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Launch Jupyter and open notebooks/Analysis.ipynb
jupyter notebook notebooks/Analysis.ipynb
```

All stochastic operations use **`RANDOM_STATE = 42`**. Running the notebook end-to-end reads from `data/raw/` and overwrites all 7 figures in `reports/figures/`.

### Upload to GitHub (First-Time Push)

```bash
git init
git branch -M main

# Option A (recommended if hosting CSVs): track the 58.44 MB geolocation file with Git LFS
git lfs install
git lfs track "data/raw/olist_geolocation_dataset.csv"

# Option B (lightweight repo): uncomment `data/raw/*.csv` in .gitignore first

git add .
git commit -m "Initial commit: structured Olist retention & churn empirical study"
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

---

## 12. Future Research Agenda

1. **Survival Analysis:** Replace binary 90-day churn labels with Cox Proportional Hazards / Weibull AFT models with calendar-month fixed effects to handle right-censoring cleanly.
2. **Leak-Free Aggregation Refactor:** Pre-aggregate `order_items`, `order_reviews` (`review_answer_timestamp < CUTOFF_DATE`), and `order_payments` independently inside a reusable `src/` module.
3. **Minority-Class & Calibration Metrics:** Report PR-AUC with `active = 0` as the positive class, Brier Score, reliability curves, and rolling-origin cross-validation with bootstrap confidence intervals.
4. **Geospatial Distance Features:** Join `data/raw/olist_geolocation_dataset.csv` (`1.0M` rows) to compute Haversine seller-to-buyer distances across states.
5. **Portuguese NLP:** Apply transformer models (e.g., `BERTimbau`) to the `40,977` non-empty `review_comment_message` texts to separate product defects from carrier delays.
6. **Causal Uplift Modeling:** Deploy randomized holdout voucher experiments and estimate heterogeneous treatment effects (CATE) via causal forests or meta-learners.

---

## 13. References & Citation

### Dataset

- Olist & André Sionek (2018). *Brazilian E-Commerce Public Dataset by Olist*. Kaggle. https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

### Key Literature

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785–794.
- Fader, P. S., Hardie, B. G. S., & Lee, K. L. (2005). "Counting your customers" the easy way: An alternative to the Pareto/NBD model. *Marketing Science*, 24(2), 275–284.
- Fader, P. S., Hardie, B. G. S., & Lee, K. L. (2005). RFM and CLV: Using iso-value curves for customer base analysis. *Journal of Marketing Research*, 42(4), 415–430.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 30.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*, 30.
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432.

### BibTeX

```bibtex
@misc{olist_retention_study_2026,
  title        = {Empirical Investigation of Customer Retention, Churn Predictability, and Lifetime Value in Non-Contractual E-Commerce},
  author       = {Repository Author},
  year         = {2026},
  howpublished = {GitHub Repository},
  note         = {Relational SQL, ML leakage audit, RFM, and BG/NBD + Gamma-Gamma study on the Olist dataset (2016--2018)}
}
```
