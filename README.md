# E-Commerce Customer Retention, Churn & Lifetime Value Analysis

An end-to-end data analysis project built in [`notebooks/Analysis.ipynb`](notebooks/Analysis.ipynb) examining **99,441 e-commerce orders** (**96,478 delivered**, **93,358 unique delivered-order customers**, **1,550,922 records across 9 relational tables**) from September 2016 to October 2018.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQL-SQLite3-003B57?logo=sqlite&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost%20%7C%20LightGBM-F7931E?logo=scikitlearn&logoColor=white)
![Lifetimes](https://img.shields.io/badge/CLV-BG%2FNBD%20%2B%20Gamma--Gamma-2C3E50)

![Project Visual Showcase](reports/figures/project_showcase.gif)

---

## Project Overview

> **Core Question:** *Which customers are likely to stop purchasing, how much historical revenue is associated with inactive customers, and what retention strategies should the marketing team prioritize?*

This project transforms raw multi-table transactional data into customer-level intelligence using SQL engineering, exploratory analysis, predictive modeling, RFM segmentation, and probabilistic Customer Lifetime Value (CLV) estimation.

### Key Metrics at a Glance

| Metric | Value | Description |
| :--- | ---: | :--- |
| **Total Records Loaded** | `1,550,922` | Across 9 relational CSV tables |
| **Unique Customers (Delivered)** | `93,358` | Out of `96,096` unique customers across all order statuses |
| **Delivered Orders GMV** | `BRL 15.42M` | `BRL 13.22M` item price + `BRL 2.20M` freight |
| **Repeat Purchase Rate** | `3.0%` | `2,801` delivered-order customers placed 2+ orders (`97.0%` bought once) |
| **90-Day Inactivity Rate** | `89.8%` | `83,789` customers with no order in the final 90 days |
| **Historical Revenue Inactive** | `BRL 13.84M` | `89.8%` of total delivered-order revenue |
| **High-Value At-Risk Pool** | `BRL 5.29M` | `21,800` customers in `At Risk` and `Lost — High Value` RFM segments |

*All monetary values are in **Brazilian Real (BRL / `R$`)**.*

---

## Project Structure

```text
ECommerce Analysis/
├── .gitignore
├── README.md
├── requirements.txt
│
├── data/
│   ├── README.md
│   └── raw/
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
│   └── Analysis.ipynb                # Main 47-cell analysis notebook
│
└── reports/
    └── figures/
        ├── project_showcase.gif      # Animated showcase of all 7 charts
        ├── executive_dashboard.png
        ├── churn_overview.png
        ├── churn_drivers.png
        ├── revenue_at_risk.png
        ├── correlation_analysis.png
        ├── rfm_segmentation.png
        └── clv_analysis.png
```

---

## Dataset Overview

The notebook loads 9 interconnected relational tables into an in-memory SQLite database (`120.34 MB` total):

| Table | Rows | Cols | Description |
| :--- | ---: | ---: | :--- |
| `orders` | `99,441` | `8` | Order status, purchase timestamp, approval, and delivery dates |
| `customers` | `99,441` | `5` | Order-level `customer_id`, person-level `customer_unique_id`, city, state |
| `order_items` | `112,650` | `7` | Line-item price, freight value, product ID, seller ID |
| `order_payments` | `103,886` | `5` | Payment type, installments, and transaction value |
| `order_reviews` | `99,224` | `7` | Review scores (`1–5`), comment titles, and text messages |
| `products` | `32,951` | `9` | Product category, weight, and dimensions |
| `sellers` | `3,095` | `4` | Seller zip code prefix, city, and state |
| `geolocation` | `1,000,163` | `5` | Postal-code latitude and longitude coordinates |
| `category_translation` | `71` | `2` | Portuguese-to-English category name mapping |

**Key schema detail:** `customer_id` is unique per order, whereas **`customer_unique_id`** identifies the actual person. Resolving this distinction avoids inflating customer counts by `3,345` order-level rows.

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : customer_id
    ORDERS ||--|{ ORDER_ITEMS : order_id
    ORDERS ||--|{ ORDER_PAYMENTS : order_id
    ORDERS ||--o{ ORDER_REVIEWS : order_id
    PRODUCTS ||--o{ ORDER_ITEMS : product_id
    SELLERS ||--o{ ORDER_ITEMS : seller_id
    CATEGORY_TRANSLATION ||--o{ PRODUCTS : product_category_name
    GEOLOCATION }o--o{ CUSTOMERS : zip_code_prefix
    GEOLOCATION }o--o{ SELLERS : zip_code_prefix
```

---

## Analysis Workflow

```mermaid
flowchart LR
    P1["1. Data Loading<br/>9 CSVs | 1.55M rows"] --> P2["2. SQL Engineering<br/>SQLite | 4 CTEs | 5-Table Join"]
    P2 --> P3["3. Data Cleaning<br/>0 nulls | 28 ABT features"]
    P3 --> P4["4. EDA & Plots<br/>Drivers, States & Correlations"]
    P4 --> P5["5. ML Modeling<br/>Leakage Fix + Temporal Split"]
    P3 --> P6["6. RFM & CLV<br/>8 Segments + BG/NBD & GG"]
    P6 --> P7["7. Executive Summary<br/>Dashboard & 5 Strategies"]
```

1. **Data Acquisition & Schema Audit:** Loads all 9 CSV tables, verifies shapes, missingness, date ranges (`2016-09-04` to `2018-10-17`; delivered orders `2016-09-15` to `2018-08-29`), and foreign-key relationships.
2. **SQL Engineering:** Loads all tables into SQLite and builds a customer-level **Analytical Base Table (ABT)** of `93,358 × 24` using multi-table JOINs, CTEs, `CASE WHEN`, and `JULIANDAY()` date arithmetic, labeling customers inactive if `recency_days > 90`.
3. **Data Cleaning & Feature Engineering:** Imputes missing review scores (`603`) with `0` plus a `has_review` flag, missing delivery times (`8`) with medians (`10.2d` delivery, `-11.8d` delay), and missing payment info (`1`) with mode/median. Adds `has_review`, `is_repeat_customer`, `had_late_delivery`, and `left_bad_review` to reach **`93,358 × 28`** with **`0` missing values**.
4. **Exploratory Data Analysis:** Compares active vs. churned customers across revenue, delivery time, late deliveries, review scores, payment methods, installments, geography, and pairwise feature correlations.
5. **Machine Learning & Leakage Detection:** Evaluates Logistic Regression, Random Forest, XGBoost, and LightGBM on `16` non-redundant features. Detects `recency_days` target leakage (`ROC-AUC ≈ 1.00`) and rebuilds the dataset with a strict temporal split (`cutoff = 2018-07-01`) with class-imbalance handling.
6. **RFM Segmentation & CLV:** Groups all `93,358` customers into 8 RFM value tiers and evaluates a 12-month BG/NBD + Gamma-Gamma probabilistic CLV model.
7. **Executive Dashboard & Strategy:** Summarizes headline KPIs, segment revenue exposure, and five prioritized marketing/retention initiatives.

---

## Key Findings

### 1. Churn Scale & Behavioral Comparison

| Metric | Active (`n = 9,569`) | Churned (`n = 83,789`) | Difference |
| :--- | ---: | ---: | ---: |
| Total Historical Revenue (BRL) | `1,576,619` | `13,843,155` | `+12,266,536` |
| Avg Revenue per Customer (BRL) | `164.76` | `165.21` | `+0.45` |
| Avg Review Score (`0` = missing) | `4.30` | `4.11` | `-0.19` |
| Avg Delivery Days | `8.0` | `13.1` | `+5.1` |
| Late Delivery Rate | `8.8%` | `8.3%` | `-0.5 pp` |
| Bad Review Rate (`1–2★`) | `9.8%` | `13.4%` | `+3.6 pp` |
| Repeat Customer Rate | `3.3%` | `3.0%` | `-0.3 pp` |

- **One-time purchase dominance:** `90,557` (`97.0%`) placed 1 order, `2,573` (`2.8%`) placed 2 orders, and `228` (`0.2%`) placed 3+ orders.
- **Review score gradient:** Churn decreases from **`92.6%`** (`1★`) to **`88.8%`** (`5★`).
- **Payment behavior:** Credit card (`77.2%` of customers, mean `3.5` installments) shows `89.9%` churn; Boleto (`20.0%`) shows `90.5%`.
- **Geographic concentration:** **SP** (`BRL 5.1M`), **RJ** (`BRL 1.9M`), and **MG** (`BRL 1.6M`) represent over **62%** of churned historical revenue. States with the highest inactivity rates (`n ≥ 100`) are **AL** (`94.1%`), **RO** (`93.5%`), and **CE** (`93.1%`).
- **Pareto exposure:** The top 20% of customers (`≥ BRL 209`) account for **`BRL 7.41M`** (`16,780` churned buyers, avg `BRL 441.71`).

### 2. Machine Learning Results

**Initial Split (Leaky Baseline — `recency_days` included):** All four classifiers achieved `ROC-AUC = 0.9999–1.0000` by recovering the `recency_days > 90` target rule.

**Temporal Split (`cutoff = 2018-07-01`, `81,265` customers, `280` returners, `289:1` imbalance):**

| Model | ROC-AUC | PR-AUC (`churned=1`) | Recall (opt) | Precision (opt) | F1 (opt) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `0.6185` | `0.9976` | `1.0000` | `0.9966` | `0.9983` |
| Random Forest | `0.5229` | `0.9970` | `1.0000` | `0.9966` | `0.9983` |
| XGBoost | `0.5931` | `0.9975` | `1.0000` | `0.9966` | `0.9983` |
| LightGBM | `0.4632` | `0.9963` | `1.0000` | `0.9966` | `0.9983` |

With only `~224` returning customers in training, individual-level churn prediction yields weak ranking discrimination (`ROC-AUC = 0.46–0.62`), prompting a pivot toward customer value segmentation.

### 3. RFM Customer Segmentation (`n = 93,358`)

| Segment | Customers | Share | Revenue (BRL) | Rev Share | Avg Rev (BRL) | Churn % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Loyal / High Value** | `22,072` | `23.6%` | `5,195,895` | `33.7%` | `235.41` | `75.0%` |
| **At Risk — High Value** | `10,996` | `11.8%` | `2,687,448` | `17.4%` | `244.40` | `100.0%` |
| **Lost — High Value** | `10,804` | `11.6%` | `2,599,118` | `16.9%` | `240.57` | `100.0%` |
| Potential Loyalists | `11,150` | `11.9%` | `2,511,293` | `16.3%` | `225.23` | `100.0%` |
| Lost — Low Value | `15,389` | `16.5%` | `845,721` | `5.5%` | `54.96` | `100.0%` |
| Recent Customers | `14,425` | `15.5%` | `788,959` | `5.1%` | `54.69` | `73.0%` |
| At Risk — Low Value | `7,531` | `8.1%` | `422,704` | `2.7%` | `56.13` | `100.0%` |
| **Champions** | `991` | `1.1%` | `368,635` | `2.4%` | `371.98` | `74.0%` |

### 4. Probabilistic CLV (BG/NBD + Gamma-Gamma)

Only `2,015` customers (`2.2%`) show repeat purchases when aggregated daily (`freq='D'`). As a result, the 12-month BG/NBD + Gamma-Gamma forecast concentrates heavily near zero (**mean `BRL 0.61`**, **median `BRL 0.00`**, **max `BRL 1,376.66`**, **total `BRL 56,645`**), collapsing quantile tiers into a single group. Historical RFM revenue is therefore used as the primary segmentation framework.

### 5. Strategic Retention Recommendations

| # | Priority | Strategy | Target Segment | Scenario Est. (Notebook) |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Critical | Second-purchase incentive (10–15% off in 30d) | `90,557` one-time buyers | `5%` convert → `~BRL 740K` rev / `~BRL 150K` cost |
| 2 | Critical | Personalized win-back campaign | `10,996` `At Risk — High Value` | `10%` reactivate → `~BRL 268K` rev / `~BRL 55K` cost |
| 3 | High | Logistics & carrier upgrades | `AL`, `RO`, `CE` | Target reducing avg delivery `13d → 8d` |
| 4 | High | Post-delivery review recovery (48h outreach) | `12,125` `1–2★` reviewers | Recover `20%` → `~BRL 120K` cost |
| 5 | Ongoing | VIP loyalty program | `991` Champions + `22,072` Loyal/HV | Protects `BRL 5.6M` base (`~BRL 200K`/yr) |

---

## Individual Charts Gallery

<details>
<summary><b>Click to expand all 7 static figures</b></summary>

<br>

**1. Executive Dashboard**
![Executive Dashboard](reports/figures/executive_dashboard.png)

**2. Churn Overview**
![Churn Overview](reports/figures/churn_overview.png)

**3. Churn Drivers**
![Churn Drivers](reports/figures/churn_drivers.png)

**4. Revenue at Risk & Geographic Patterns**
![Revenue at Risk](reports/figures/revenue_at_risk.png)

**5. Feature Correlations**
![Correlation Analysis](reports/figures/correlation_analysis.png)

**6. RFM Customer Segmentation**
![RFM Segmentation](reports/figures/rfm_segmentation.png)

**7. Customer Lifetime Value (12-Month Forecast)**
![CLV Analysis](reports/figures/clv_analysis.png)

</details>

---

## Tech Stack

`Python 3.12` · `Pandas` · `NumPy` · `SciPy` · `SQLite3` · `Scikit-Learn` · `XGBoost` · `LightGBM` · `Lifetimes` · `Matplotlib` · `Seaborn` · `Jupyter`

---

## How to Run

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/Analysis.ipynb
```

[`notebooks/Analysis.ipynb`](notebooks/Analysis.ipynb) resolves `data/raw/` and `reports/figures/` automatically via relative paths (`pathlib.Path`), whether launched from the repository root or from `notebooks/`.
