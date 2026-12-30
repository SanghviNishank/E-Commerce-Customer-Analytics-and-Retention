"""Interactive Streamlit + Plotly Dashboard for Olist E-Commerce Analysis."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_pipeline import (
    analyze_portuguese_reviews,
    build_abt_sql,
    build_cohort_matrix,
    build_product_seller_summary,
    build_sqlite_db,
    clean_abt,
    compute_geo_distance,
    compute_rfm_segments,
    get_project_paths,
    load_raw_datasets,
    parse_order_dates,
)

st.set_page_config(
    page_title="Olist E-Commerce Retention Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-title { font-size: 1.9rem; font-weight: 700; color: #1B2A4A; margin-bottom: 0.1rem; }
        .sub-title  { font-size: 0.95rem; color: #5C6B82; margin-bottom: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading Olist relational dataset (1.55M rows)...")
def load_all_artifacts():
    _, data_dir, _ = get_project_paths(ROOT)
    datasets = load_raw_datasets(data_dir)
    orders_parsed = parse_order_dates(datasets["orders"])
    ref_date = orders_parsed["order_purchase_timestamp"].max().strftime("%Y-%m-%d")
    conn = build_sqlite_db(datasets)
    abt_clean = clean_abt(build_abt_sql(conn, ref_date))
    conn.close()

    rfm, rfm_summary = compute_rfm_segments(abt_clean)
    cat_summary, seller_summary = build_product_seller_summary(datasets)
    retention, cohort_sizes, monthly_trend = build_cohort_matrix(datasets)
    geo_items = compute_geo_distance(datasets)
    theme_df, ngram_df, nlp_acc = analyze_portuguese_reviews(datasets["order_reviews"])

    # State centroids from geolocation table
    state_geo = datasets["geolocation"].groupby("geolocation_state", as_index=False).agg(
        lat=("geolocation_lat", "median"),
        lng=("geolocation_lng", "median"),
    )
    # Build customer-primary-category lookup for category filter
    prod_cat = datasets["products"].merge(
        datasets["category_translation"], on="product_category_name", how="left"
    )
    prod_cat["category"] = (
        prod_cat["product_category_name_english"]
        .fillna(prod_cat["product_category_name"])
        .fillna("unknown")
    )
    ord_cat = (
        datasets["order_items"][["order_id", "product_id"]]
        .merge(prod_cat[["product_id", "category"]], on="product_id", how="left")
        .groupby("order_id", as_index=False)["category"]
        .first()
    )
    cust_cat = (
        orders_parsed[orders_parsed["order_status"] == "delivered"][["order_id", "customer_id"]]
        .merge(datasets["customers"][["customer_id", "customer_unique_id"]], on="customer_id")
        .merge(ord_cat, on="order_id", how="left")
        .groupby("customer_unique_id", as_index=False)["category"]
        .first()
        .rename(columns={"category": "primary_category"})
    )

    master_cust = (
        abt_clean.merge(
            rfm[["customer_unique_id", "R_score", "F_score", "M_score", "RFM_score", "segment"]],
            on="customer_unique_id",
            how="left",
        )
        .merge(cust_cat, on="customer_unique_id", how="left")
    )
    master_cust["last_purchase_dt"] = pd.to_datetime(master_cust["last_purchase"], errors="coerce")
    master_cust["primary_category"] = master_cust["primary_category"].fillna("unknown")

    return {
        "master_cust": master_cust,
        "rfm_summary": rfm_summary,
        "cat_summary": cat_summary.reset_index(),
        "seller_summary": seller_summary,
        "retention": retention,
        "cohort_sizes": cohort_sizes,
        "monthly_trend": monthly_trend,
        "geo_items": geo_items,
        "state_geo": state_geo,
        "theme_df": theme_df,
        "ngram_df": ngram_df,
        "nlp_acc": nlp_acc,
    }


data = load_all_artifacts()
master_cust = data["master_cust"]

# ---- Header ----
st.markdown('<div class="main-title">Olist E-Commerce Retention & Churn Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Interactive explorer across 93,358 delivered-order customers, 71+ categories, 27 states, RFM tiers, and NLP review themes</div>',
    unsafe_allow_html=True,
)

# ---- Sidebar Filters ----
st.sidebar.header("Filters")
all_states = sorted(master_cust["customer_state"].dropna().unique())
sel_states = st.sidebar.multiselect("Customer State(s)", all_states, default=[])

all_segments = sorted(master_cust["segment"].dropna().unique())
sel_segments = st.sidebar.multiselect("RFM Segment(s)", all_segments, default=[])

top_cats = data["cat_summary"]["category"].head(25).tolist()
sel_cats = st.sidebar.multiselect("Primary Category (Top 25)", top_cats, default=[])

min_dt = master_cust["last_purchase_dt"].min().date()
max_dt = master_cust["last_purchase_dt"].max().date()
sel_dates = st.sidebar.date_input("Last Purchase Date Range", value=(min_dt, max_dt), min_value=min_dt, max_value=max_dt)

# Apply filters
filtered = master_cust.copy()
if sel_states:
    filtered = filtered[filtered["customer_state"].isin(sel_states)]
if sel_segments:
    filtered = filtered[filtered["segment"].isin(sel_segments)]
if sel_cats:
    filtered = filtered[filtered["primary_category"].isin(sel_cats)]
if isinstance(sel_dates, (tuple, list)) and len(sel_dates) == 2:
    filtered = filtered[
        (filtered["last_purchase_dt"].dt.date >= sel_dates[0])
        & (filtered["last_purchase_dt"].dt.date <= sel_dates[1])
    ]

# ---- KPI Row ----
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Customers", f"{len(filtered):,}")
k2.metric("Total GMV (BRL)", f"R$ {filtered['total_revenue'].sum()/1e6:,.2f}M")
k3.metric("90-Day Churn Rate", f"{filtered['churned'].mean()*100:.1f}%" if len(filtered) else "—")
k4.metric("Repeat Buyer Rate", f"{filtered['is_repeat_customer'].mean()*100:.2f}%" if len(filtered) else "—")
k5.metric("Avg Delivery Days", f"{filtered['avg_delivery_days'].mean():.1f} d" if len(filtered) else "—")

st.divider()

# ---- Tabs ----
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview & Trends",
    "RFM & Target Export",
    "Categories & Sellers",
    "Geospatial Distance",
    "Cohorts & Review NLP",
])

with tab1:
    c1, c2 = st.columns([2, 1])
    with c1:
        trend = data["monthly_trend"]
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=trend["order_month_str"], y=trend["total_gmv"],
            name="Monthly GMV (BRL)", marker_color="#1B2A4A", opacity=0.85,
        ))
        fig_trend.add_trace(go.Scatter(
            x=trend["order_month_str"], y=trend["orders"],
            name="Orders", yaxis="y2", line=dict(color="#2ecc71", width=2.5),
            mode="lines+markers",
        ))
        fig_trend.update_layout(
            title="Monthly GMV & Order Volume (Delivered Orders)",
            xaxis_title="Order Month",
            yaxis_title="GMV (BRL)",
            yaxis2=dict(title="Orders", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12),
            height=420,
        )
        st.plotly_chart(fig_trend, use_container_width=True)
    with c2:
        if len(filtered):
            churn_ct = filtered["churned"].map({0: "Active (<=90d)", 1: "Churned (>90d)"}).value_counts().reset_index()
            churn_ct.columns = ["Status", "Customers"]
            fig_pie = px.pie(
                churn_ct, values="Customers", names="Status", hole=0.52,
                color="Status",
                color_discrete_map={"Active (<=90d)": "#2ecc71", "Churned (>90d)": "#e74c3c"},
                title="Filtered Churn Split",
            )
            fig_pie.update_layout(height=420)
            st.plotly_chart(fig_pie, use_container_width=True)

with tab2:
    if len(filtered):
        seg_agg = filtered.groupby("segment", as_index=False).agg(
            customers=("customer_unique_id", "count"),
            total_revenue=("total_revenue", "sum"),
            avg_revenue=("total_revenue", "mean"),
            churn_rate=("churned", "mean"),
        ).sort_values("total_revenue", ascending=True)
        seg_agg["churn_pct"] = seg_agg["churn_rate"] * 100

        c1, c2 = st.columns(2)
        with c1:
            fig_rfm = px.bar(
                seg_agg, x="total_revenue", y="segment", orientation="h",
                color="churn_pct", color_continuous_scale="RdYlGn_r",
                labels={"total_revenue": "Historical Revenue (BRL)", "segment": "", "churn_pct": "Churn %"},
                title="Historical Revenue by RFM Segment",
            )
            fig_rfm.update_layout(height=430)
            st.plotly_chart(fig_rfm, use_container_width=True)
        with c2:
            fig_sc = px.scatter(
                seg_agg, x="customers", y="avg_revenue", size="total_revenue",
                color="segment", hover_data=["churn_pct"],
                labels={"customers": "Customers", "avg_revenue": "Avg Revenue (BRL)"},
                title="Segment Size vs. Average Customer Value",
            )
            fig_sc.update_layout(height=430, showlegend=False)
            st.plotly_chart(fig_sc, use_container_width=True)

        st.subheader("Download Filtered Customer Target List")
        export_cols = [
            "customer_unique_id", "customer_state", "segment", "RFM_score",
            "recency_days", "frequency", "total_revenue", "avg_review_score",
            "avg_delivery_days", "primary_category", "churned",
        ]
        csv_bytes = filtered[export_cols].sort_values("total_revenue", ascending=False).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Customers (CSV)",
            data=csv_bytes,
            file_name="olist_target_customers.csv",
            mime="text/csv",
        )
        st.dataframe(filtered[export_cols].sort_values("total_revenue", ascending=False).head(50), use_container_width=True)

with tab3:
    cat_df = data["cat_summary"]
    sel_df = data["seller_summary"]
    c1, c2 = st.columns(2)
    with c1:
        top15 = cat_df.head(15).sort_values("gmv", ascending=True)
        fig_cat = px.bar(
            top15, x="gmv", y="category", orientation="h",
            color="bad_review_rate", color_continuous_scale="RdYlGn_r",
            hover_data=["freight_to_price", "repeat_buyer_rate", "avg_delivery_days"],
            title="Top 15 Categories by GMV (colored by 1–2★ Rate)",
            labels={"gmv": "GMV (BRL)", "category": "", "bad_review_rate": "Bad Rev Rate"},
        )
        fig_cat.update_layout(height=460)
        st.plotly_chart(fig_cat, use_container_width=True)
    with c2:
        sel_filt = sel_df[sel_df["orders"] >= 30]
        fig_sel = px.scatter(
            sel_filt, x="avg_delivery_days", y="bad_review_rate",
            size="gmv", color="late_rate", color_continuous_scale="Reds",
            hover_data=["seller_id", "seller_state", "orders"],
            title="Sellers (30+ Orders): Delivery Days vs. 1–2★ Rate",
            labels={"avg_delivery_days": "Avg Delivery Days", "bad_review_rate": "Bad Review Rate"},
        )
        fig_sel.update_layout(height=460)
        st.plotly_chart(fig_sel, use_container_width=True)

with tab4:
    state_stats = master_cust.groupby("customer_state", as_index=False).agg(
        customers=("customer_unique_id", "count"),
        revenue=("total_revenue", "sum"),
        churn_rate=("churned", "mean"),
        avg_delivery=("avg_delivery_days", "mean"),
    ).merge(data["state_geo"], left_on="customer_state", right_on="geolocation_state", how="left")
    state_stats["churn_pct"] = (state_stats["churn_rate"] * 100).round(1)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig_map = px.scatter_geo(
            state_stats, lat="lat", lon="lng", size="revenue",
            color="churn_pct", color_continuous_scale="RdYlGn_r",
            hover_name="customer_state",
            hover_data={"customers": ":,", "avg_delivery": ":.1f", "revenue": ":,.0f", "lat": False, "lng": False},
            scope="south america",
            title="Brazil State Revenue Exposure & Churn Rate",
        )
        fig_map.update_geos(center=dict(lat=-14.2, lon=-51.9), projection_scale=3.2, showcountries=True)
        fig_map.update_layout(height=470)
        st.plotly_chart(fig_map, use_container_width=True)
    with c2:
        geo_sample = data["geo_items"].dropna(subset=["distance_km", "delivery_days"]).copy()
        geo_sample["dist_bin"] = pd.cut(
            geo_sample["distance_km"],
            bins=[0, 100, 300, 600, 1000, 1500, 2500, 5000],
            labels=["0-100", "100-300", "300-600", "600-1k", "1k-1.5k", "1.5k-2.5k", "2.5k+"],
        )
        dist_agg = geo_sample.groupby("dist_bin", observed=True, as_index=False).agg(
            avg_delivery=("delivery_days", "mean"),
            avg_freight=("freight_value", "mean"),
            avg_review=("review_score", "mean"),
        )
        fig_dist = px.bar(
            dist_agg, x="dist_bin", y="avg_delivery", color="avg_review",
            color_continuous_scale="RdYlGn",
            title="Avg Delivery Days by Haversine Distance (km)",
            labels={"dist_bin": "Seller-to-Buyer Distance (km)", "avg_delivery": "Avg Delivery Days", "avg_review": "Avg Review"},
        )
        fig_dist.update_layout(height=470)
        st.plotly_chart(fig_dist, use_container_width=True)

with tab5:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        ret = data["retention"].copy()
        ret = ret.iloc[:, :13]
        ret.index = ret.index.astype(str)
        # Keep well-populated cohorts (2017-01 onward)
        ret = ret[ret.index >= "2017-01"]
        fig_coh = px.imshow(
            ret.round(2), text_auto=True, color_continuous_scale="Blues",
            zmin=0, zmax=2.0, aspect="auto",
            labels={"x": "Months Since First Purchase", "y": "Cohort Month", "color": "Retention %"},
            title="Monthly Cohort Retention Heatmap (M0 clipped at 2% scale)",
        )
        fig_coh.update_layout(height=480)
        st.plotly_chart(fig_coh, use_container_width=True)
    with c2:
        fig_nlp = px.bar(
            data["theme_df"].sort_values("count", ascending=True),
            x="pct_of_bad_reviews", y="theme", orientation="h",
            color="pct_of_bad_reviews", color_continuous_scale="Reds",
            text="count",
            title=f"1–2★ Portuguese Review Themes (TF-IDF Acc: {data['nlp_acc']*100:.1f}%)",
            labels={"pct_of_bad_reviews": "% of Bad Reviews Mentioning Theme", "theme": ""},
        )
        fig_nlp.update_layout(height=480, showlegend=False)
        st.plotly_chart(fig_nlp, use_container_width=True)
