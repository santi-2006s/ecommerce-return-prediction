import os
import httpx
import pandas as pd
import streamlit as st

from src.metrics import CostConfig
from src.ui_helpers import (
    BASE_RETURN_RATE,
    build_sample_csv,
    classify_risk,
    prepare_batch_payload,
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

COUNTRIES = [
    "United States",
    "China",
    "Brazil",
    "United Kingdom",
    "Germany",
    "France",
    "South Korea",
    "Spain",
    "Japan",
    "Australia",
    "Other",
]

TRAFFIC_SOURCES = ["Search", "Organic", "Facebook", "Email", "Display"]

CATEGORIES = [
    "Jeans",
    "Tops & Tees",
    "Intimates",
    "Shorts",
    "Sleep & Lounge",
    "Sweaters",
    "Fashion Hoodies & Sweatshirts",
    "Swim",
    "Outerwear & Coats",
    "Active",
    "Dresses",
    "Accessories",
]


def fetch_health() -> dict | None:
    try:
        response = httpx.get(f"{API_BASE_URL}/health", timeout=5.0)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        return None


def main() -> None:
    st.set_page_config(
        page_title="E-Commerce Return Risk Predictor",
        page_icon="📦",
        layout="wide",
    )

    st.title("E-Commerce Return Risk Predictor")
    st.caption(
        "Real-time checkout return prediction powered by FastAPI + scikit-learn/LightGBM"
    )

    # --- Sidebar: API Status & Dataset Note ---
    with st.sidebar:
        st.header("Service Status")
        health = fetch_health()
        if health and health.get("model_loaded"):
            st.success("API Online — Model Loaded")
            st.write(f"**Endpoint:** `{API_BASE_URL}`")
            st.write(f"**Model:** `{health.get('model_name', 'return_model')}`")
            st.write(f"**API Threshold:** `{health.get('threshold', 0.5)}`")
        elif health:
            st.warning("API Online — Model Not Loaded (503)")
        else:
            st.error(f"Cannot reach API at `{API_BASE_URL}`")
            st.info(
                "Start the FastAPI server first:\n\n"
                "`uvicorn src.api:app --host 0.0.0.0 --port 8000`"
            )

        st.divider()
        st.subheader("Decision Policy & Cost Simulator")
        default_cfg = CostConfig()
        return_cost = st.number_input(
            "Avg Return Cost ($)", min_value=1.0, value=float(default_cfg.return_cost), step=1.0
        )
        soft_cost = st.number_input(
            "Soft Nudge Cost ($)", min_value=0.0, value=float(default_cfg.soft_nudge_cost), step=0.25
        )
        hard_cost = st.number_input(
            "High-Friction Cost ($)",
            min_value=0.0,
            value=float(default_cfg.hard_intervention_cost),
            step=0.5,
        )
        low_thresh = st.slider("Soft Nudge Threshold", 0.05, 0.60, default_cfg.soft_break_even_prob, 0.01)
        high_thresh = st.slider(
            "High-Friction Threshold",
            min_value=float(low_thresh),
            max_value=0.95,
            value=max(float(low_thresh), default_cfg.hard_break_even_prob),
            step=0.01,
        )
        cost_cfg = CostConfig(
            return_cost=float(return_cost),
            soft_nudge_cost=float(soft_cost),
            hard_intervention_cost=float(hard_cost),
        )
        st.caption(
            f"Break-even prob — Soft: **{cost_cfg.soft_break_even_prob:.1%}**, "
            f"Hard: **{cost_cfg.hard_break_even_prob:.1%}**"
        )

        st.divider()
        st.caption(
            f"**Dataset Note:** Trained on `thelook_ecommerce` synthetic data "
            f"(uniform base return rate ≈ {BASE_RETURN_RATE:.1%}). "
            "Risk tiers below compare predicted probability against your active policy thresholds."
        )

    tab_single, tab_batch = st.tabs(["Single Order Prediction", "Batch CSV Upload"])

    # --- Tab 1: Single Order Prediction ---
    with tab_single:
        st.subheader("Score a Single Checkout Order")
        with st.form("single_order_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                product_retail_price = st.number_input(
                    "Product Retail Price ($)", min_value=0.0, value=60.0, step=1.0
                )
                sale_price = st.number_input(
                    "Sale Price ($)", min_value=0.0, value=49.99, step=1.0
                )
                order_total_items = st.number_input(
                    "Order Total Items", min_value=1, value=2, step=1
                )
                user_past_orders_count = st.number_input(
                    "User Past Orders Count", min_value=0, value=4, step=1
                )

            with col2:
                user_age = st.number_input(
                    "User Age", min_value=10, max_value=110, value=29, step=1
                )
                user_gender = st.selectbox("User Gender", ["F", "M"])
                user_country = st.selectbox("User Country", COUNTRIES)
                user_traffic_source = st.selectbox("Traffic Source", TRAFFIC_SOURCES)

            with col3:
                product_department = st.selectbox("Department", ["Women", "Men"])
                product_category = st.selectbox("Product Category", CATEGORIES)
                order_hour = st.slider("Order Hour (UTC)", 0, 23, 14)
                order_dayofweek = st.slider("Day of Week (1=Sun..7=Sat)", 1, 7, 3)

            submitted = st.form_submit_button("Predict Return Risk", type="primary")

        if submitted:
            discount_rate = (
                round((product_retail_price - sale_price) / product_retail_price, 4)
                if product_retail_price > 0
                else 0.0
            )
            discount_rate = max(-0.1, min(1.0, discount_rate))
            payload = {
                "sale_price": float(sale_price),
                "order_total_items": int(order_total_items),
                "user_age": int(user_age),
                "product_retail_price": float(product_retail_price),
                "discount_rate": float(discount_rate),
                "order_hour": int(order_hour),
                "order_dayofweek": int(order_dayofweek),
                "user_past_orders_count": int(user_past_orders_count),
                "user_gender": user_gender,
                "user_country": user_country,
                "user_traffic_source": user_traffic_source,
                "product_category": product_category,
                "product_department": product_department,
            }

            try:
                resp = httpx.post(f"{API_BASE_URL}/predict", json=payload, timeout=10.0)
                resp.raise_for_status()
                result = resp.json()
                prob = float(result["return_probability"])
                if prob >= high_thresh:
                    tier, action = classify_risk(1.0)
                    expected_net = (
                        prob * cost_cfg.return_cost * cost_cfg.hard_intervention_prevention_rate
                        - cost_cfg.hard_intervention_cost
                    )
                elif prob >= low_thresh:
                    tier, action = classify_risk(BASE_RETURN_RATE)
                    expected_net = (
                        prob * cost_cfg.return_cost * cost_cfg.soft_nudge_prevention_rate
                        - cost_cfg.soft_nudge_cost
                    )
                else:
                    tier, action = classify_risk(0.0)
                    expected_net = 0.0

                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    "Return Probability",
                    f"{prob:.2%}",
                    delta=f"{(prob - BASE_RETURN_RATE):+.2%} vs base rate",
                    delta_color="inverse",
                )
                m2.metric("Policy Zone", tier)
                m3.metric("Expected Net Impact", f"${expected_net:+.2f}")
                m4.metric("API High-Risk Flag", str(result["is_high_risk"]))

                st.info(f"**Recommended Action:** {action}")
            except httpx.HTTPError as exc:
                st.error(f"Prediction request failed: {exc}")

    # --- Tab 2: Batch CSV Upload ---
    with tab_batch:
        st.subheader("Score New Orders from CSV")
        st.download_button(
            label="Download Sample CSV Template",
            data=build_sample_csv(),
            file_name="sample_orders.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader("Upload orders CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                st.write(f"Loaded **{len(raw_df):,}** rows from `{uploaded_file.name}`")
                chunks = prepare_batch_payload(raw_df)
            except Exception as exc:
                st.error(f"Invalid CSV input: {exc}")
                return

            if st.button("Run Batch Prediction", type="primary"):
                all_predictions: list[dict] = []
                try:
                    with st.spinner("Scoring orders via FastAPI..."):
                        for chunk in chunks:
                            resp = httpx.post(
                                f"{API_BASE_URL}/predict/batch",
                                json={"orders": chunk},
                                timeout=30.0,
                            )
                            resp.raise_for_status()
                            all_predictions.extend(resp.json()["predictions"])
                except httpx.HTTPError as exc:
                    st.error(f"Batch prediction request failed: {exc}")
                    return

                result_df = raw_df.copy()
                probs = [float(item["return_probability"]) for item in all_predictions]

                tiers: list[str] = []
                actions: list[str] = []
                expected_nets: list[float] = []
                for p in probs:
                    if p >= high_thresh:
                        t, a = classify_risk(1.0)
                        net = (
                            p * cost_cfg.return_cost * cost_cfg.hard_intervention_prevention_rate
                            - cost_cfg.hard_intervention_cost
                        )
                    elif p >= low_thresh:
                        t, a = classify_risk(BASE_RETURN_RATE)
                        net = (
                            p * cost_cfg.return_cost * cost_cfg.soft_nudge_prevention_rate
                            - cost_cfg.soft_nudge_cost
                        )
                    else:
                        t, a = classify_risk(0.0)
                        net = 0.0
                    tiers.append(t)
                    actions.append(a)
                    expected_nets.append(round(net, 2))

                result_df["return_probability"] = probs
                result_df["is_high_risk"] = [
                    bool(item["is_high_risk"]) for item in all_predictions
                ]
                result_df["risk_tier"] = tiers
                result_df["recommended_action"] = actions
                result_df["expected_net_savings_usd"] = expected_nets

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Orders", f"{len(result_df):,}")
                k2.metric("Avg Return Prob", f"{result_df['return_probability'].mean():.2%}")
                k3.metric("High Risk", int((result_df["risk_tier"] == "High").sum()))
                k4.metric("Expected Net Savings", f"${sum(expected_nets):+,.2f}")

                tier_counts = (
                    result_df["risk_tier"]
                    .value_counts()
                    .reindex(["Low", "Medium", "High"], fill_value=0)
                )
                st.bar_chart(tier_counts)
                st.dataframe(result_df, use_container_width=True)

                st.download_button(
                    label="Download Predictions CSV",
                    data=result_df.to_csv(index=False),
                    file_name="return_predictions.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
