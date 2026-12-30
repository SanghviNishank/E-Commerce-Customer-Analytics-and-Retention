# Data Directory

Raw relational CSV files loaded by [`notebooks/Analysis.ipynb`](../notebooks/Analysis.ipynb) and [`src/data_pipeline.py`](../src/data_pipeline.py).

## Raw Table Inventory (`data/raw/`)

| File | Rows | Columns | Size | Role |
| :--- | ---: | ---: | ---: | :--- |
| `olist_orders_dataset.csv` | `99,441` | `8` | `16.84 MB` | Central orders fact table (`order_id`, `customer_id`) |
| `olist_customers_dataset.csv` | `99,441` | `5` | `8.62 MB` | Maps `customer_id` → `customer_unique_id`, city, state |
| `olist_order_items_dataset.csv` | `112,650` | `7` | `14.72 MB` | Line-item pricing, freight, `product_id`, `seller_id` |
| `olist_order_payments_dataset.csv` | `103,886` | `5` | `5.51 MB` | Payment types, installments, transaction values |
| `olist_order_reviews_dataset.csv` | `99,224` | `7` | `13.78 MB` | 1–5 star scores & Portuguese review text |
| `olist_products_dataset.csv` | `32,951` | `9` | `2.27 MB` | Product categories & physical dimensions |
| `olist_sellers_dataset.csv` | `3,095` | `4` | `0.17 MB` | Seller zip code prefix, city, state |
| `olist_geolocation_dataset.csv` | `1,000,163` | `5` | `58.44 MB` | Postal-code lat/lng centroids for Haversine distance |
| `product_category_name_translation.csv` | `71` | `2` | `<0.01 MB` | Portuguese → English category mapping (UTF-8 BOM) |

**Total:** `1,550,922` rows | `120.34 MB`

> **Git Size Note:** `olist_geolocation_dataset.csv` (`58.44 MB`) exceeds GitHub's 50 MB warning limit. Track it with Git LFS (`git lfs track "data/raw/olist_geolocation_dataset.csv"`) or uncomment `data/raw/*.csv` in `.gitignore`.
