"""Shared data pipeline for Olist Brazilian E-Commerce retention, analytics, and ML."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ---------------------------------------------------------------------------
# 1. Paths & Data Loading
# ---------------------------------------------------------------------------

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def get_project_paths(start: Path | None = None) -> Tuple[Path, Path, Path]:
    """Resolve (PROJECT_ROOT, DATA_DIR, FIGURES_DIR) from root or notebooks/."""
    cwd = Path(start) if start is not None else Path.cwd()
    if (cwd / "data" / "raw").exists():
        root = cwd
    elif (cwd.parent / "data" / "raw").exists():
        root = cwd.parent
    else:
        root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "raw"
    figures_dir = root / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return root, data_dir, figures_dir


def load_raw_datasets(data_dir: Path | str) -> Dict[str, pd.DataFrame]:
    """Load all 9 Olist CSV tables with clean column names."""
    data_path = Path(data_dir)
    datasets: Dict[str, pd.DataFrame] = {}
    for key, filename in RAW_FILES.items():
        encoding = "utf-8-sig" if key == "category_translation" else "utf-8"
        df = pd.read_csv(data_path / filename, encoding=encoding)
        datasets[key] = df
    return datasets


def parse_order_dates(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of orders with timestamp columns parsed to datetime."""
    out = orders.copy()
    date_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in date_cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


# ---------------------------------------------------------------------------
# 2. SQLite ABT & Cleaning
# ---------------------------------------------------------------------------

def build_sqlite_db(datasets: Dict[str, pd.DataFrame]) -> sqlite3.Connection:
    """Load all dataframes into an in-memory SQLite database."""
    conn = sqlite3.connect(":memory:")
    for name, df in datasets.items():
        df.to_sql(name, conn, index=False, if_exists="replace")
    return conn


def build_abt_sql(conn: sqlite3.Connection, reference_date: str) -> pd.DataFrame:
    """Build the customer-level Analytical Base Table via separate CTEs (no fan-out)."""
    query = f"""
        WITH customer_orders AS (
            SELECT
                c.customer_unique_id,
                c.customer_state,
                c.customer_city,
                o.order_id,
                o.order_purchase_timestamp,
                o.order_delivered_customer_date,
                o.order_estimated_delivery_date
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            WHERE o.order_status = 'delivered'
        ),
        customer_metrics AS (
            SELECT
                co.customer_unique_id,
                MAX(co.customer_state) AS customer_state,
                ROUND(JULIANDAY('{reference_date}') - JULIANDAY(MAX(co.order_purchase_timestamp))) AS recency_days,
                COUNT(DISTINCT co.order_id) AS frequency,
                ROUND(SUM(oi.price), 2) AS monetary,
                ROUND(SUM(oi.price + oi.freight_value), 2) AS total_revenue,
                ROUND(AVG(oi.price), 2) AS avg_item_price,
                COUNT(oi.order_item_id) AS total_items,
                ROUND(AVG(JULIANDAY(co.order_delivered_customer_date) - JULIANDAY(co.order_purchase_timestamp)), 1) AS avg_delivery_days,
                ROUND(AVG(JULIANDAY(co.order_delivered_customer_date) - JULIANDAY(co.order_estimated_delivery_date)), 1) AS avg_delay_days,
                SUM(CASE WHEN JULIANDAY(co.order_delivered_customer_date) > JULIANDAY(co.order_estimated_delivery_date) THEN 1 ELSE 0 END) AS n_late_deliveries,
                MIN(co.order_purchase_timestamp) AS first_purchase,
                MAX(co.order_purchase_timestamp) AS last_purchase,
                ROUND(JULIANDAY(MAX(co.order_purchase_timestamp)) - JULIANDAY(MIN(co.order_purchase_timestamp))) AS customer_lifetime_days
            FROM customer_orders co
            JOIN order_items oi ON co.order_id = oi.order_id
            GROUP BY co.customer_unique_id
        ),
        customer_reviews AS (
            SELECT
                c.customer_unique_id,
                ROUND(AVG(r.review_score), 2) AS avg_review_score,
                MIN(r.review_score) AS min_review_score,
                SUM(CASE WHEN r.review_score <= 2 THEN 1 ELSE 0 END) AS n_bad_reviews,
                SUM(CASE WHEN r.review_comment_message IS NOT NULL THEN 1 ELSE 0 END) AS n_text_reviews
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            LEFT JOIN order_reviews r ON o.order_id = r.order_id
            WHERE o.order_status = 'delivered'
            GROUP BY c.customer_unique_id
        ),
        customer_payments_cte AS (
            SELECT
                c.customer_unique_id,
                COUNT(DISTINCT p.payment_type) AS n_payment_types,
                ROUND(AVG(p.payment_installments), 1) AS avg_installments,
                MAX(p.payment_installments) AS max_installments,
                SUM(CASE WHEN p.payment_type = 'credit_card' THEN 1 ELSE 0 END) AS uses_credit_card,
                SUM(CASE WHEN p.payment_type = 'boleto' THEN 1 ELSE 0 END) AS uses_boleto
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            JOIN order_payments p ON o.order_id = p.order_id
            WHERE o.order_status = 'delivered'
            GROUP BY c.customer_unique_id
        )
        SELECT
            cm.*,
            cr.avg_review_score,
            cr.min_review_score,
            cr.n_bad_reviews,
            cr.n_text_reviews,
            cp.n_payment_types,
            cp.avg_installments,
            cp.max_installments,
            CASE WHEN cp.uses_credit_card > 0 THEN 1 ELSE 0 END AS uses_credit_card,
            CASE WHEN cp.uses_boleto > 0 THEN 1 ELSE 0 END AS uses_boleto,
            CASE WHEN cm.recency_days > 90 THEN 1 ELSE 0 END AS churned
        FROM customer_metrics cm
        LEFT JOIN customer_reviews cr ON cm.customer_unique_id = cr.customer_unique_id
        LEFT JOIN customer_payments_cte cp ON cm.customer_unique_id = cp.customer_unique_id
        ORDER BY cm.total_revenue DESC
    """
    return pd.read_sql_query(query, conn)


def clean_abt(abt: pd.DataFrame) -> pd.DataFrame:
    """Apply documented imputations and derive 4 binary behavioral indicators."""
    out = abt.copy()
    out["has_review"] = out["avg_review_score"].notnull().astype(int)
    for col in ["avg_review_score", "min_review_score", "n_bad_reviews", "n_text_reviews"]:
        out[col] = out[col].fillna(0)

    out["avg_delivery_days"] = out["avg_delivery_days"].fillna(out["avg_delivery_days"].median())
    out["avg_delay_days"] = out["avg_delay_days"].fillna(out["avg_delay_days"].median())

    out["n_payment_types"] = out["n_payment_types"].fillna(out["n_payment_types"].mode()[0])
    out["avg_installments"] = out["avg_installments"].fillna(out["avg_installments"].median())
    out["max_installments"] = out["max_installments"].fillna(out["max_installments"].median())

    out["is_repeat_customer"] = (out["frequency"] > 1).astype(int)
    out["had_late_delivery"] = (out["n_late_deliveries"] > 0).astype(int)
    out["left_bad_review"] = (out["n_bad_reviews"] > 0).astype(int)
    return out


# ---------------------------------------------------------------------------
# 3. Leakage-Free Temporal ABT (Pre-Aggregated Per order_id — Zero Fan-Out!)
# ---------------------------------------------------------------------------

def build_temporal_abt(
    datasets: Dict[str, pd.DataFrame],
    cutoff_date: str | pd.Timestamp = "2018-07-01",
) -> pd.DataFrame:
    """Build temporal churn ABT with per-order pre-aggregation and review-date filtering."""
    cutoff = pd.to_datetime(cutoff_date)
    orders = parse_order_dates(datasets["orders"])
    customers = datasets["customers"][["customer_id", "customer_unique_id"]]
    items = datasets["order_items"]
    reviews = datasets["order_reviews"].copy()
    reviews["review_answer_timestamp"] = pd.to_datetime(
        reviews["review_answer_timestamp"], errors="coerce"
    )
    payments = datasets["order_payments"]

    orders_before = orders[
        (orders["order_purchase_timestamp"] < cutoff)
        & (orders["order_status"] == "delivered")
    ].merge(customers, on="customer_id", how="inner")

    orders_after = orders[
        (orders["order_purchase_timestamp"] >= cutoff)
        & (orders["order_status"] == "delivered")
    ].merge(customers, on="customer_id", how="inner")

    returned_customers = set(orders_after["customer_unique_id"].unique())

    # Aggregate each child table to order_id grain FIRST (eliminates Cartesian fan-out)
    items_ord = items.groupby("order_id", as_index=False).agg(
        order_price=("price", "sum"),
        order_freight=("freight_value", "sum"),
        n_items=("order_item_id", "count"),
        avg_item_price=("price", "mean"),
    )

    # Strict temporal filter: exclude reviews answered on/after cutoff
    reviews_pre = reviews[
        reviews["review_answer_timestamp"].isna()
        | (reviews["review_answer_timestamp"] < cutoff)
    ].copy()
    reviews_pre["has_text"] = reviews_pre["review_comment_message"].notnull().astype(int)
    reviews_pre["is_bad"] = (reviews_pre["review_score"] <= 2).astype(int)
    reviews_ord = reviews_pre.groupby("order_id", as_index=False).agg(
        review_score=("review_score", "mean"),
        has_text_review=("has_text", "sum"),
        is_bad_review=("is_bad", "max"),
    )

    payments_ord = payments.assign(
        is_credit_card=(payments["payment_type"] == "credit_card").astype(int)
    ).groupby("order_id", as_index=False).agg(
        n_payment_types=("payment_type", "nunique"),
        avg_installments=("payment_installments", "mean"),
        uses_credit_card=("is_credit_card", "max"),
    )

    # One-to-one merge at order_id grain
    order_level = (
        orders_before.merge(items_ord, on="order_id", how="inner")
        .merge(reviews_ord, on="order_id", how="left")
        .merge(payments_ord, on="order_id", how="left")
    )

    # Mask delivery timestamps that occurred on/after cutoff (no future leakage)
    delivered_pre = order_level["order_delivered_customer_date"].where(
        order_level["order_delivered_customer_date"] < cutoff
    )
    order_level["delivery_days"] = (
        delivered_pre - order_level["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    order_level["delay_days"] = (
        delivered_pre - order_level["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400.0
    order_level["is_late"] = (order_level["delay_days"] > 0).astype(int)

    abt_temp = order_level.groupby("customer_unique_id").agg(
        recency_days=("order_purchase_timestamp", lambda x: (cutoff - x.max()).days),
        frequency=("order_id", "nunique"),
        total_revenue=("order_price", "sum"),
        total_freight=("order_freight", "sum"),
        avg_item_price=("avg_item_price", "mean"),
        total_items=("n_items", "sum"),
        avg_delivery_days=("delivery_days", "mean"),
        avg_delay_days=("delay_days", "mean"),
        had_late_delivery=("is_late", "max"),
        avg_review_score=("review_score", "mean"),
        n_text_reviews=("has_text_review", "sum"),
        left_bad_review=("is_bad_review", "max"),
        n_payment_types=("n_payment_types", "max"),
        avg_installments=("avg_installments", "mean"),
        uses_credit_card=("uses_credit_card", "max"),
        customer_lifetime_days=("order_purchase_timestamp", lambda x: (x.max() - x.min()).days),
    )

    abt_temp["has_review"] = abt_temp["avg_review_score"].notnull().astype(int)
    abt_temp["avg_review_score"] = abt_temp["avg_review_score"].fillna(0.0)
    abt_temp["n_text_reviews"] = abt_temp["n_text_reviews"].fillna(0).astype(int)
    abt_temp["left_bad_review"] = abt_temp["left_bad_review"].fillna(0).astype(int)
    abt_temp["avg_delivery_days"] = abt_temp["avg_delivery_days"].fillna(
        abt_temp["avg_delivery_days"].median()
    )
    abt_temp["avg_delay_days"] = abt_temp["avg_delay_days"].fillna(
        abt_temp["avg_delay_days"].median()
    )
    abt_temp["n_payment_types"] = abt_temp["n_payment_types"].fillna(1)
    abt_temp["avg_installments"] = abt_temp["avg_installments"].fillna(1.0)
    abt_temp["uses_credit_card"] = abt_temp["uses_credit_card"].fillna(0).astype(int)
    abt_temp = abt_temp.round(2)
    abt_temp["churned"] = (~abt_temp.index.isin(returned_customers)).astype(int)
    return abt_temp


# ---------------------------------------------------------------------------
# 4. RFM Segmentation
# ---------------------------------------------------------------------------

def assign_rfm_segment(row: pd.Series) -> str:
    r, f, m = row["R_score"], row["F_score"], row["M_score"]
    if r >= 4 and f >= 3 and m >= 4:
        return "Champions"
    if r >= 4 and m >= 3:
        return "Loyal / High Value"
    if r >= 4:
        return "Recent Customers"
    if r >= 3 and m >= 3:
        return "Potential Loyalists"
    if r == 2 and m >= 3:
        return "At Risk — High Value"
    if r == 2:
        return "At Risk — Low Value"
    if r == 1 and m >= 3:
        return "Lost — High Value"
    return "Lost — Low Value"


def compute_rfm_segments(abt_clean: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute customer-level RFM scores/segments and aggregated segment summary."""
    cols = ["customer_unique_id", "customer_state", "recency_days", "frequency", "total_revenue", "churned"]
    existing = [c for c in cols if c in abt_clean.columns]
    rfm = abt_clean[existing].copy()
    rfm = rfm.rename(columns={"recency_days": "recency", "total_revenue": "monetary"})

    rfm["R_score"] = pd.qcut(rfm["recency"], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_score"] = rfm["frequency"].apply(
        lambda x: 5 if x >= 4 else (4 if x == 3 else (3 if x == 2 else 1))
    ).astype(int)
    rfm["M_score"] = pd.qcut(rfm["monetary"], q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
    rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]
    rfm["segment"] = rfm.apply(assign_rfm_segment, axis=1)

    summary = rfm.groupby("segment").agg(
        customers=("recency", "count"),
        avg_recency=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
        total_revenue=("monetary", "sum"),
        churn_rate=("churned", "mean"),
    ).round(2)
    summary["pct_customers"] = (summary["customers"] / len(rfm) * 100).round(1)
    summary["pct_revenue"] = (summary["total_revenue"] / rfm["monetary"].sum() * 100).round(1)
    summary = summary.sort_values("total_revenue", ascending=False)
    return rfm, summary


# ---------------------------------------------------------------------------
# 5. Geospatial Distance (Vectorized Haversine)
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in kilometers between lat/lng coordinates."""
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute_geo_distance(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute item-level seller-to-buyer Haversine distance (km) and delivery metrics."""
    geo = datasets["geolocation"].groupby("geolocation_zip_code_prefix", as_index=False).agg(
        lat=("geolocation_lat", "median"),
        lng=("geolocation_lng", "median"),
    )
    orders = parse_order_dates(datasets["orders"])
    orders = orders[orders["order_status"] == "delivered"].copy()
    orders["delivery_days"] = (
        orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    orders["delay_days"] = (
        orders["order_delivered_customer_date"] - orders["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400.0
    orders["is_late"] = (orders["delay_days"] > 0).astype(int)

    cust = datasets["customers"][
        ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_state"]
    ].merge(geo, left_on="customer_zip_code_prefix", right_on="geolocation_zip_code_prefix", how="left")
    cust = cust.rename(columns={"lat": "cust_lat", "lng": "cust_lng"}).drop(
        columns=["geolocation_zip_code_prefix"]
    )

    sell = datasets["sellers"][
        ["seller_id", "seller_zip_code_prefix", "seller_state"]
    ].merge(geo, left_on="seller_zip_code_prefix", right_on="geolocation_zip_code_prefix", how="left")
    sell = sell.rename(columns={"lat": "sell_lat", "lng": "sell_lng"}).drop(
        columns=["geolocation_zip_code_prefix"]
    )

    rev = datasets["order_reviews"].groupby("order_id", as_index=False).agg(
        review_score=("review_score", "mean")
    )

    df = (
        datasets["order_items"][["order_id", "seller_id", "price", "freight_value"]]
        .merge(
            orders[["order_id", "customer_id", "delivery_days", "delay_days", "is_late", "order_purchase_timestamp"]],
            on="order_id",
            how="inner",
        )
        .merge(cust, on="customer_id", how="left")
        .merge(sell, on="seller_id", how="left")
        .merge(rev, on="order_id", how="left")
    )
    df["distance_km"] = haversine_km(df["cust_lat"], df["cust_lng"], df["sell_lat"], df["sell_lng"])
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    df["freight_ratio"] = np.where(df["price"] > 0, df["freight_value"] / df["price"], np.nan)
    return df


# ---------------------------------------------------------------------------
# 6. Product Category & Seller Performance
# ---------------------------------------------------------------------------

def build_product_seller_summary(
    datasets: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (category_summary, seller_summary) on delivered orders."""
    orders = parse_order_dates(datasets["orders"])
    orders = orders[orders["order_status"] == "delivered"].copy()
    orders["delivery_days"] = (
        orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    orders["is_late"] = (
        orders["order_delivered_customer_date"] > orders["order_estimated_delivery_date"]
    ).astype(int)

    products = datasets["products"].merge(
        datasets["category_translation"], on="product_category_name", how="left"
    )
    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )

    rev = datasets["order_reviews"].groupby("order_id", as_index=False).agg(
        review_score=("review_score", "mean")
    )
    cust_freq = (
        orders.merge(datasets["customers"][["customer_id", "customer_unique_id"]], on="customer_id")
        .groupby("customer_unique_id")["order_id"]
        .nunique()
        .rename("cust_orders")
    )
    orders = orders.merge(
        datasets["customers"][["customer_id", "customer_unique_id"]], on="customer_id"
    ).merge(cust_freq, on="customer_unique_id", how="left")
    orders["is_repeat"] = (orders["cust_orders"] > 1).astype(int)

    items = (
        datasets["order_items"]
        .merge(orders[["order_id", "delivery_days", "is_late", "is_repeat", "customer_unique_id"]], on="order_id")
        .merge(products[["product_id", "category"]], on="product_id", how="left")
        .merge(datasets["sellers"][["seller_id", "seller_state"]], on="seller_id", how="left")
        .merge(rev, on="order_id", how="left")
    )
    items["gmv"] = items["price"] + items["freight_value"]
    items["is_bad_review"] = np.where(items["review_score"].notna(), (items["review_score"] <= 2).astype(float), np.nan)

    cat_summary = items.groupby("category").agg(
        orders=("order_id", "nunique"),
        items=("product_id", "count"),
        revenue=("price", "sum"),
        freight=("freight_value", "sum"),
        gmv=("gmv", "sum"),
        avg_price=("price", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
        avg_review_score=("review_score", "mean"),
        bad_review_rate=("is_bad_review", "mean"),
        repeat_buyer_rate=("is_repeat", "mean"),
    )
    cat_summary["freight_to_price"] = cat_summary["freight"] / cat_summary["revenue"].replace(0, np.nan)
    cat_summary = cat_summary.sort_values("gmv", ascending=False).round(4)

    seller_summary = items.groupby(["seller_id", "seller_state"]).agg(
        orders=("order_id", "nunique"),
        gmv=("gmv", "sum"),
        avg_price=("price", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
        late_rate=("is_late", "mean"),
        avg_review_score=("review_score", "mean"),
        bad_review_rate=("is_bad_review", "mean"),
    ).reset_index().sort_values("gmv", ascending=False).round(4)
    return cat_summary, seller_summary


# ---------------------------------------------------------------------------
# 7. Monthly Cohort Retention & Revenue Trend
# ---------------------------------------------------------------------------

def build_cohort_matrix(
    datasets: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (retention_pct_matrix, cohort_sizes, monthly_gmv_trend)."""
    orders = parse_order_dates(datasets["orders"])
    orders = orders[orders["order_status"] == "delivered"].merge(
        datasets["customers"][["customer_id", "customer_unique_id"]], on="customer_id"
    )
    items_ord = datasets["order_items"].groupby("order_id", as_index=False).agg(
        gmv=("price", "sum"), freight=("freight_value", "sum")
    )
    items_ord["total_gmv"] = items_ord["gmv"] + items_ord["freight"]
    orders = orders.merge(items_ord, on="order_id", how="inner")

    orders["order_month"] = orders["order_purchase_timestamp"].dt.to_period("M")
    orders["cohort_month"] = orders.groupby("customer_unique_id")["order_month"].transform("min")
    orders["cohort_index"] = (
        (orders["order_month"].dt.year - orders["cohort_month"].dt.year) * 12
        + (orders["order_month"].dt.month - orders["cohort_month"].dt.month)
    )

    cohort_counts = (
        orders.groupby(["cohort_month", "cohort_index"])["customer_unique_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    cohort_sizes = cohort_counts.iloc[:, 0]
    retention = cohort_counts.divide(cohort_sizes, axis=0) * 100.0

    monthly_trend = orders.groupby("order_month").agg(
        orders=("order_id", "nunique"),
        customers=("customer_unique_id", "nunique"),
        revenue=("gmv", "sum"),
        total_gmv=("total_gmv", "sum"),
    ).reset_index()
    monthly_trend["order_month_str"] = monthly_trend["order_month"].astype(str)
    return retention, cohort_sizes, monthly_trend


# ---------------------------------------------------------------------------
# 8. Order-Level Actionable ML Dataset (Bad Review 1–2★ & Late Delivery)
# ---------------------------------------------------------------------------

def build_order_ml_dataset(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build clean order-level dataset for Bad Review (1–2★) & Late Delivery ML."""
    geo_df = compute_geo_distance(datasets)
    products = datasets["products"].merge(
        datasets["category_translation"], on="product_category_name", how="left"
    )
    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )
    products["volume_cm3"] = (
        products["product_length_cm"]
        * products["product_height_cm"]
        * products["product_width_cm"]
    )

    # Order-level physical/pricing/distance aggregation
    items_ext = datasets["order_items"].merge(
        products[["product_id", "category", "product_weight_g", "volume_cm3", "product_photos_qty"]],
        on="product_id",
        how="left",
    )
    items_ord = items_ext.groupby("order_id", as_index=False).agg(
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        total_weight_g=("product_weight_g", "sum"),
        avg_volume_cm3=("volume_cm3", "mean"),
        avg_photos_qty=("product_photos_qty", "mean"),
        primary_category=("category", "first"),
    )

    dist_ord = geo_df.groupby("order_id", as_index=False).agg(
        avg_distance_km=("distance_km", "mean"),
        same_state=("same_state", "min"),
    )

    pay_ord = datasets["order_payments"].assign(
        is_boleto=(datasets["order_payments"]["payment_type"] == "boleto").astype(int),
        is_cc=(datasets["order_payments"]["payment_type"] == "credit_card").astype(int),
    ).groupby("order_id", as_index=False).agg(
        avg_installments=("payment_installments", "mean"),
        uses_boleto=("is_boleto", "max"),
        uses_cc=("is_cc", "max"),
    )

    orders = parse_order_dates(datasets["orders"])
    orders = orders[orders["order_status"] == "delivered"].copy()
    orders["estimated_window_days"] = (
        orders["order_estimated_delivery_date"] - orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    orders["delivery_days"] = (
        orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    orders["delay_days"] = (
        orders["order_delivered_customer_date"] - orders["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400.0
    orders["is_late"] = (orders["delay_days"] > 0).astype(int)
    orders["purchase_month"] = orders["order_purchase_timestamp"].dt.month
    orders["purchase_dow"] = orders["order_purchase_timestamp"].dt.dayofweek

    rev = datasets["order_reviews"].groupby("order_id", as_index=False).agg(
        review_score=("review_score", "mean")
    )

    ml_df = (
        orders[[
            "order_id", "order_purchase_timestamp", "estimated_window_days",
            "delivery_days", "delay_days", "is_late", "purchase_month", "purchase_dow",
        ]]
        .merge(items_ord, on="order_id", how="inner")
        .merge(dist_ord, on="order_id", how="left")
        .merge(pay_ord, on="order_id", how="left")
        .merge(rev, on="order_id", how="inner")
    )
    ml_df["freight_ratio"] = np.where(
        ml_df["total_price"] > 0, ml_df["total_freight"] / ml_df["total_price"], 0.0
    )
    ml_df["is_bad_review"] = (ml_df["review_score"] <= 2).astype(int)
    return ml_df


# ---------------------------------------------------------------------------
# 9. Portuguese Review Text NLP (Offline TF-IDF + Complaint Theme Classifier)
# ---------------------------------------------------------------------------

COMPLAINT_PATTERNS = {
    "Late / Not Delivered": r"\b(?:atras|demor|nao receb|não receb|nao cheg|não cheg|prazo|entreg|correios|sumiu|extravio)\w*",
    "Damaged / Defective": r"\b(?:quebr|defeit|danific|estraga|amass|rasg|arranh|nao funcion|não funcion|parou)\w*",
    "Wrong / Missing Item": r"\b(?:errad|trocad|falt|incomplet|diferente|veio outro|outro produto|nao veio|não veio|peça|peca)\w*",
    "Quality / Disappointed": r"\b(?:pessim|péssim|horrivel|horrível|lixo|porcaria|fráge|fragil|decepc|ruim|fake|fals)\w*",
    "Cancel / Refund / Support": r"\b(?:cancel|estorno|reembols|devol|resposta|atendimento|reclam|suporte|contato)\w*",
}

PORTUGUESE_STOPWORDS = [
    "a", "o", "e", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "um", "uma", "uns", "umas", "que", "com", "por", "para", "pra", "se", "ao",
    "aos", "ou", "mas", "foi", "sao", "são", "eu", "ele", "ela", "me", "meu",
    "minha", "seu", "sua", "mais", "muito", "muita", "ja", "já", "bem", "todo",
    "toda", "tudo", "ate", "até", "isso", "esse", "essa", "este", "esta", "ser",
    "ter", "foi", "está", "esta", "estava", "estou", "era", "pelo", "pela", "num",
    "numa", "tambem", "também", "como", "ainda", "sem", "sobre", "só", "so",
    "no", "na", "os", "as", "foi", "vou", "vai",
]


def analyze_portuguese_reviews(
    order_reviews: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Classify 1–2★ Portuguese review themes and extract discriminative TF-IDF n-grams."""
    txt = order_reviews[order_reviews["review_comment_message"].notna()].copy()
    txt["clean_text"] = (
        txt["review_comment_message"]
        .astype(str)
        .str.lower()
        .str.replace(r"[^\w\sáàâãéêíóôõúç]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    txt["is_bad"] = (txt["review_score"] <= 2).astype(int)
    txt["msg_len"] = txt["clean_text"].str.len()

    bad_txt = txt[txt["is_bad"] == 1].copy()
    theme_rows = []
    for theme, pattern in COMPLAINT_PATTERNS.items():
        hits = bad_txt["clean_text"].str.contains(pattern, regex=True, na=False)
        theme_rows.append({
            "theme": theme,
            "count": int(hits.sum()),
            "pct_of_bad_reviews": round(hits.mean() * 100.0, 2),
        })
    theme_df = pd.DataFrame(theme_rows).sort_values("count", ascending=False).reset_index(drop=True)

    # Discriminative TF-IDF Logistic Regression (1–2★ vs 4–5★)
    binary = txt[txt["review_score"].isin([1, 2, 4, 5])].copy()
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=20,
        max_features=4000,
        stop_words=PORTUGUESE_STOPWORDS,
    )
    X_tfidf = vec.fit_transform(binary["clean_text"])
    y_bin = binary["is_bad"].values
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_tfidf, y_bin)
    acc = float(clf.score(X_tfidf, y_bin))

    feats = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    top_neg_idx = np.argsort(coefs)[-12:][::-1]
    top_pos_idx = np.argsort(coefs)[:12]

    ngram_rows = []
    for i in top_neg_idx:
        ngram_rows.append({"term": feats[i], "coef": round(float(coefs[i]), 3), "sentiment": "Negative (1–2★)"})
    for i in top_pos_idx:
        ngram_rows.append({"term": feats[i], "coef": round(float(coefs[i]), 3), "sentiment": "Positive (4–5★)"})
    ngram_df = pd.DataFrame(ngram_rows)
    return theme_df, ngram_df, acc


# ---------------------------------------------------------------------------
# 10. Right-Censored Survival Dataset (Time-to-Second-Order)
# ---------------------------------------------------------------------------

def build_survival_dataset(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build right-censored customer survival table (time-to-second-order in days)."""
    orders = parse_order_dates(datasets["orders"])
    orders = orders[orders["order_status"] == "delivered"].merge(
        datasets["customers"][["customer_id", "customer_unique_id", "customer_state"]],
        on="customer_id",
        how="inner",
    )
    items_ord = datasets["order_items"].groupby("order_id", as_index=False).agg(
        order_revenue=("price", "sum"),
        order_freight=("freight_value", "sum"),
    )
    rev_ord = datasets["order_reviews"].groupby("order_id", as_index=False).agg(
        review_score=("review_score", "mean")
    )
    orders = orders.merge(items_ord, on="order_id", how="inner").merge(
        rev_ord, on="order_id", how="left"
    )
    orders = orders.sort_values(["customer_unique_id", "order_purchase_timestamp"])
    orders["delivery_days"] = (
        orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    orders["is_late"] = (
        orders["order_delivered_customer_date"] > orders["order_estimated_delivery_date"]
    ).astype(int)
    orders["order_rank"] = orders.groupby("customer_unique_id").cumcount() + 1

    obs_end = orders["order_purchase_timestamp"].max()
    first = orders[orders["order_rank"] == 1].copy()
    second = (
        orders[orders["order_rank"] == 2][["customer_unique_id", "order_purchase_timestamp"]]
        .rename(columns={"order_purchase_timestamp": "second_purchase_ts"})
    )
    surv = first.merge(second, on="customer_unique_id", how="left")
    surv["event"] = surv["second_purchase_ts"].notna().astype(int)
    end_ts = surv["second_purchase_ts"].fillna(obs_end)
    surv["duration_days"] = (
        (end_ts - surv["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.5)
    surv["is_bad_review"] = (surv["review_score"] <= 2).astype(int)
    surv["has_review"] = surv["review_score"].notna().astype(int)
    surv["first_review_score"] = surv["review_score"].fillna(surv["review_score"].median())
    surv["delivery_days"] = surv["delivery_days"].fillna(surv["delivery_days"].median()).clip(0.5, 120.0)
    surv["purchase_month_num"] = (
        (surv["order_purchase_timestamp"].dt.year - 2016) * 12
        + surv["order_purchase_timestamp"].dt.month
    )
    surv["high_value"] = (surv["order_revenue"] >= surv["order_revenue"].quantile(0.80)).astype(int)
    surv["first_order_value_log"] = np.log1p(surv["order_revenue"] + surv["order_freight"])
    return surv[[
        "customer_unique_id", "customer_state", "duration_days", "event",
        "delivery_days", "is_late", "first_review_score", "is_bad_review",
        "has_review", "high_value", "first_order_value_log", "purchase_month_num",
    ]].reset_index(drop=True)

