"""Automated tests for the Olist E-Commerce data pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    analyze_portuguese_reviews,
    build_abt_sql,
    build_cohort_matrix,
    build_order_ml_dataset,
    build_product_seller_summary,
    build_sqlite_db,
    build_survival_dataset,
    build_temporal_abt,
    clean_abt,
    compute_geo_distance,
    compute_rfm_segments,
    get_project_paths,
    haversine_km,
    load_raw_datasets,
)


@pytest.fixture(scope="module")
def datasets():
    _, data_dir, _ = get_project_paths()
    return load_raw_datasets(data_dir)


def test_haversine_sanity():
    assert haversine_km(-23.5505, -46.6333, -23.5505, -46.6333) == pytest.approx(0.0, abs=1e-6)
    # Sao Paulo to Rio de Janeiro ~357 km
    d = haversine_km(-23.5505, -46.6333, -22.9068, -43.1729)
    assert 350.0 < d < 370.0


def test_raw_schemas(datasets):
    assert len(datasets) == 9
    assert len(datasets["orders"]) == 99_441
    assert datasets["customers"]["customer_unique_id"].nunique() == 96_096
    assert "product_category_name" in datasets["category_translation"].columns


def test_abt_and_cleaning(datasets):
    conn = build_sqlite_db(datasets)
    ref_date = pd.to_datetime(datasets["orders"]["order_purchase_timestamp"]).max().strftime("%Y-%m-%d")
    abt = build_abt_sql(conn, ref_date)
    cleaned = clean_abt(abt)
    assert len(cleaned) == 93_358
    assert cleaned.isnull().sum().sum() == 0
    assert cleaned["is_repeat_customer"].sum() == 2_801


def test_temporal_abt_no_fanout(datasets):
    cutoff = pd.to_datetime("2018-07-01")
    abt_t = build_temporal_abt(datasets, cutoff_date=cutoff)
    assert abt_t.isnull().sum().sum() == 0

    # Independently sum delivered item price before cutoff (true total, zero fan-out)
    orders = datasets["orders"].copy()
    orders["ts"] = pd.to_datetime(orders["order_purchase_timestamp"])
    pre_ids = orders[(orders["ts"] < cutoff) & (orders["order_status"] == "delivered")]["order_id"]
    true_price_sum = datasets["order_items"][datasets["order_items"]["order_id"].isin(pre_ids)]["price"].sum()
    assert abt_t["total_revenue"].sum() == pytest.approx(true_price_sum, rel=1e-3)


def test_rfm_conservation(datasets):
    conn = build_sqlite_db(datasets)
    ref_date = pd.to_datetime(datasets["orders"]["order_purchase_timestamp"]).max().strftime("%Y-%m-%d")
    cleaned = clean_abt(build_abt_sql(conn, ref_date))
    rfm, summary = compute_rfm_segments(cleaned)
    assert len(rfm) == 93_358
    assert summary["customers"].sum() == 93_358


def test_cohort_m0_is_100(datasets):
    retention, sizes, trend = build_cohort_matrix(datasets)
    assert np.allclose(retention[0].values, 100.0)
    assert sizes.sum() == 93_358
    assert len(trend) > 15


def test_product_seller_and_geo(datasets):
    cat_sum, sell_sum = build_product_seller_summary(datasets)
    assert len(cat_sum) >= 70
    assert len(sell_sum) >= 2900
    geo_df = compute_geo_distance(datasets)
    assert geo_df["distance_km"].median() > 100


def test_portuguese_nlp(datasets):
    theme_df, ngram_df, acc = analyze_portuguese_reviews(datasets["order_reviews"])
    assert len(theme_df) == 5
    assert len(ngram_df) == 24
    assert acc > 0.80


def test_survival_and_order_ml_datasets(datasets):
    surv = build_survival_dataset(datasets)
    assert len(surv) == 93_358
    assert surv["event"].sum() == 2_801
    assert (surv["duration_days"] > 0).all()

    ml_df = build_order_ml_dataset(datasets)
    assert len(ml_df) > 90_000
    assert 0.08 < ml_df["is_bad_review"].mean() < 0.18
    assert 0.05 < ml_df["is_late"].mean() < 0.15
