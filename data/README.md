# Data Directory — Olist Brazilian E-Commerce Dataset

This folder stores the raw relational CSV tables used by [notebooks/Analysis.ipynb](../notebooks/Analysis.ipynb).

## Source

- **Dataset:** Brazilian E-Commerce Public Dataset by Olist (2016–2018)
- **Download:** https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- **Location:** Place all 9 CSV files inside `data/raw/`.

## Raw Table Inventory (`data/raw/`)

| File | Rows | Columns | Size | Primary / Foreign Key Role |
| :--- | ---: | ---: | ---: | :--- |
| `olist_orders_dataset.csv` | `99,441` | `8` | `16.84 MB` | Central fact table (`order_id`, `customer_id`) |
| `olist_customers_dataset.csv` | `99,441` | `5` | `8.62 MB` | Maps `customer_id` → person-level `customer_unique_id` |
| `olist_order_items_dataset.csv` | `112,650` | `7` | `14.72 MB` | Line-item pricing, freight, `product_id`, `seller_id` |
| `olist_order_payments_dataset.csv` | `103,886` | `5` | `5.51 MB` | Payment types, installments, values |
| `olist_order_reviews_dataset.csv` | `99,224` | `7` | `13.78 MB` | 1–5 star ratings & Portuguese comments |
| `olist_products_dataset.csv` | `32,951` | `9` | `2.27 MB` | Product categories & physical dimensions |
| `olist_sellers_dataset.csv` | `3,095` | `4` | `0.17 MB` | Seller locations (`zip_code_prefix`, `state`) |
| `olist_geolocation_dataset.csv` | `1,000,163` | `5` | `58.44 MB` | Postal-code lat/lng coordinates *(unused in current notebook)* |
| `product_category_name_translation.csv` | `71` | `2` | `<0.01 MB` | Portuguese → English category mapping (UTF-8 BOM) |

**Total:** `1,550,922` rows | `120.34 MB`

## GitHub Upload Note

`olist_geolocation_dataset.csv` is **`58.44 MB`**, which exceeds GitHub's 50 MB recommended file-size warning (though below the 100 MB hard limit). Before pushing to GitHub, choose one option:

1. **Git LFS (recommended if hosting data):**
   ```bash
   git lfs install
   git lfs track "data/raw/olist_geolocation_dataset.csv"
   git add .gitattributes
   ```
2. **Exclude raw CSVs:** Uncomment `data/raw/*.csv` in the root [`.gitignore`](../.gitignore) and let users download directly from Kaggle.
