"""
DemandCast: Multi-Horizon Demand Forecasting & Inventory Intelligence
Internship Major Project | Industry: Retail / FMCG / Logistics
Tech Stack: Python, Pandas, NumPy, Scikit-learn, PyTorch (LSTM), TFT-ready Quantiles, SHAP, Streamlit
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor

# Optional deep learning & explainability imports with safe fallbacks
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# ---------------------------------------------------------------------------
# 1. DATA GENERATION & LOADING (Module 1 & Module 2)
# ---------------------------------------------------------------------------
@st.cache_data
def generate_fmcg_dataset(n_days: int = 365, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic multi-SKU, multi-DC FMCG demand dataset."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")

    sku_catalog = [
        {"sku_id": "SKU_101", "category": "Beverages", "base_demand": 220, "unit_price": 4.5, "holding_cost": 0.35},
        {"sku_id": "SKU_102", "category": "Snacks", "base_demand": 180, "unit_price": 3.2, "holding_cost": 0.25},
        {"sku_id": "SKU_103", "category": "Dairy", "base_demand": 140, "unit_price": 5.8, "holding_cost": 0.60},
        {"sku_id": "SKU_104", "category": "Personal Care", "base_demand": 75, "unit_price": 9.5, "holding_cost": 0.45},
        {"sku_id": "SKU_105", "category": "Household", "base_demand": 55, "unit_price": 12.0, "holding_cost": 0.50},
    ]
    dcs = ["DC_North", "DC_South", "DC_West"]

    rows = []
    for sku in sku_catalog:
        for dc in dcs:
            dc_factor = {"DC_North": 1.15, "DC_South": 1.0, "DC_West": 0.85}[dc]
            for i, dt in enumerate(dates):
                day_of_week = dt.dayofweek
                is_weekend = 1 if day_of_week >= 5 else 0
                is_holiday = 1 if (dt.month == 11 and dt.day in [24, 25, 26]) or (dt.month == 12 and dt.day in [24, 25, 31]) else 0
                promo_flag = int(rng.random() < 0.18)
                competitor_price_idx = round(float(rng.normal(1.0, 0.06)), 3)
                web_trend_idx = round(float(50 + 15 * np.sin(2 * np.pi * i / 30) + rng.normal(0, 5)), 2)
                macro_idx = round(float(100 + 0.02 * i + rng.normal(0, 0.5)), 2)

                seasonality = 1.0 + 0.20 * np.sin(2 * np.pi * i / 90)
                promo_lift = 1.38 if promo_flag else 1.0
                holiday_lift = 1.45 if is_holiday else 1.0
                weekend_lift = 1.12 if is_weekend else 1.0
                comp_effect = 1.0 + (competitor_price_idx - 1.0) * 0.8

                expected = (
                    sku["base_demand"]
                    * dc_factor
                    * seasonality
                    * promo_lift
                    * holiday_lift
                    * weekend_lift
                    * comp_effect
                )
                units_sold = max(0, int(round(expected + rng.normal(0, expected * 0.12))))
                inventory_on_hand = max(0, int(round(expected * rng.uniform(0.75, 1.35))))

                rows.append({
                    "date": dt,
                    "sku_id": sku["sku_id"],
                    "category": sku["category"],
                    "dc_id": dc,
                    "unit_price": sku["unit_price"],
                    "holding_cost": sku["holding_cost"],
                    "promo_flag": promo_flag,
                    "is_holiday": is_holiday,
                    "is_weekend": is_weekend,
                    "competitor_price_idx": competitor_price_idx,
                    "web_trend_idx": web_trend_idx,
                    "macro_idx": macro_idx,
                    "inventory_on_hand": inventory_on_hand,
                    "units_sold": units_sold,
                })

    df = pd.DataFrame(rows)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean data and create time-series lag & rolling features (Module 2 & 3)."""
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["sku_id", "dc_id", "date"]).reset_index(drop=True)

    # Handle any missing numeric values cleanly
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    data[numeric_cols] = data[numeric_cols].ffill().bfill().fillna(0)

    # Calendar & lag features
    data["day_of_week"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month
    data["lag_1"] = data.groupby(["sku_id", "dc_id"])["units_sold"].shift(1)
    data["lag_7"] = data.groupby(["sku_id", "dc_id"])["units_sold"].shift(7)
    data["rolling_mean_7"] = (
        data.groupby(["sku_id", "dc_id"])["units_sold"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    )
    data["rolling_std_7"] = (
        data.groupby(["sku_id", "dc_id"])["units_sold"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).std())
        .fillna(0)
    )
    data = data.dropna(subset=["lag_1", "lag_7"]).reset_index(drop=True)
    return data


def compute_wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Mean Absolute Percentage Error (target KPI: 15-20% reduction)."""
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0)


# ---------------------------------------------------------------------------
# 2. SKU SEGMENTATION USING K-MEANS (Module 3)
# ---------------------------------------------------------------------------
def segment_skus(df: pd.DataFrame, n_clusters: int = 3) -> pd.DataFrame:
    """Cluster SKUs by demand volume, volatility, and promo responsiveness."""
    sku_summary = (
        df.groupby("sku_id", as_index=False)
        .agg(
            avg_daily_sales=("units_sold", "mean"),
            sales_std=("units_sold", "std"),
            promo_rate=("promo_flag", "mean"),
            avg_inventory=("inventory_on_hand", "mean"),
        )
    )
    features = ["avg_daily_sales", "sales_std", "promo_rate"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sku_summary[features])

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    sku_summary["cluster"] = kmeans.fit_predict(X_scaled)

    # Rank clusters by avg_daily_sales so labels are human-readable
    rank_map = (
        sku_summary.groupby("cluster")["avg_daily_sales"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    tier_names = ["Tier A: High-Velocity", "Tier B: Moderate / Seasonal", "Tier C: Slow-Moving"]
    label_dict = {c: tier_names[idx] if idx < len(tier_names) else f"Cluster {c}" for idx, c in enumerate(rank_map)}
    sku_summary["segment"] = sku_summary["cluster"].map(label_dict)
    return sku_summary


# ---------------------------------------------------------------------------
# 3. PYTORCH LSTM FORECASTER (Core AI Technology)
# ---------------------------------------------------------------------------
if TORCH_AVAILABLE:
    class LSTMForecaster(nn.Module):
        def __init__(self, input_size: int, hidden_size: int = 32, num_layers: int = 1):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])


def train_lstm_model(X_train_sc: np.ndarray, y_train: np.ndarray, X_test_sc: np.ndarray, epochs: int = 25):
    """Train a lightweight PyTorch LSTM on sequence-reshaped features."""
    torch.manual_seed(42)
    X_tr_seq = torch.tensor(X_train_sc, dtype=torch.float32).unsqueeze(1)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_te_seq = torch.tensor(X_test_sc, dtype=torch.float32).unsqueeze(1)

    model = LSTMForecaster(input_size=X_train_sc.shape[1], hidden_size=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        preds = model(X_tr_seq)
        loss = loss_fn(preds, y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(X_te_seq).squeeze(1).numpy()
    return np.maximum(0, y_pred)


# ---------------------------------------------------------------------------
# 4. STREAMLIT APPLICATION UI
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="DemandCast | Multi-Horizon Forecasting", layout="wide")
    st.title("DemandCast: Multi-Horizon Demand Forecasting & Inventory Intelligence")
    st.caption("Retail / FMCG / Logistics | Python, Scikit-learn, LSTM, TFT-Style Quantiles & SHAP")

    # Sidebar controls
    st.sidebar.header("Data & Model Controls")
    uploaded_file = st.sidebar.file_uploader("Upload Retail CSV (optional)", type=["csv"])
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        raw_df = generate_fmcg_dataset(n_days=365)

    df = engineer_features(raw_df)

    selected_sku = st.sidebar.selectbox("Select SKU", sorted(df["sku_id"].unique()))
    selected_dc = st.sidebar.selectbox("Select Distribution Center", sorted(df["dc_id"].unique()))
    horizon_days = st.sidebar.slider("Forecast Horizon (Days Ahead)", min_value=7, max_value=28, value=14)
    tree_depth = st.sidebar.slider("Decision Tree max_depth", min_value=2, max_value=12, value=6)

    sub_df = df[(df["sku_id"] == selected_sku) & (df["dc_id"] == selected_dc)].copy()

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. EDA & SKU Segmentation",
        "2. Model Benchmarking",
        "3. Multi-Horizon Forecast & Inventory",
        "4. SHAP Explainability",
    ])

    # ---------------- TAB 1: EDA & K-MEANS ----------------
    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Units Sold", f"{int(sub_df['units_sold'].sum()):,}")
        col2.metric("Avg Daily Demand", f"{sub_df['units_sold'].mean():.1f}")
        promo_avg = sub_df.loc[sub_df["promo_flag"] == 1, "units_sold"].mean()
        non_promo_avg = sub_df.loc[sub_df["promo_flag"] == 0, "units_sold"].mean()
        promo_lift_pct = ((promo_avg / non_promo_avg) - 1) * 100 if non_promo_avg else 0
        col3.metric("Promo Demand Lift", f"+{promo_lift_pct:.1f}%")
        stockout_days = int((sub_df["inventory_on_hand"] < sub_df["units_sold"]).sum())
        col4.metric("Historical Stockout Days", f"{stockout_days}")

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(sub_df["date"], sub_df["units_sold"], label="Units Sold", color="#1f77b4", linewidth=1.5)
        ax.plot(sub_df["date"], sub_df["inventory_on_hand"], label="Inventory On Hand", color="#ff7f0e", alpha=0.65)
        ax.set_title(f"Daily Sales vs. Inventory — {selected_sku} ({selected_dc})")
        ax.legend()
        st.pyplot(fig)

        st.subheader("K-Means SKU Segmentation (Module 3)")
        seg_df = segment_skus(df, n_clusters=3)
        st.dataframe(seg_df, use_container_width=True)

    # ---------------- TAB 2: MODEL BENCHMARKING ----------------
    feature_cols = [
        "promo_flag", "is_holiday", "is_weekend", "competitor_price_idx",
        "web_trend_idx", "macro_idx", "day_of_week", "month",
        "lag_1", "lag_7", "rolling_mean_7", "rolling_std_7",
    ]
    X = sub_df[feature_cols]
    y = sub_df["units_sold"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # Baseline 1: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_sc, y_train)
    pred_lr = np.maximum(0, lr.predict(X_test_sc))

    # Baseline 2: Decision Tree Regressor
    dt = DecisionTreeRegressor(max_depth=tree_depth, random_state=42)
    dt.fit(X_train, y_train)
    pred_dt = np.maximum(0, dt.predict(X_test))

    # Advanced: Quantile / Gradient Boosting (TFT-style P10/P50/P90 proxy)
    gbr_p50 = GradientBoostingRegressor(loss="quantile", alpha=0.50, n_estimators=120, max_depth=4, random_state=42)
    gbr_p10 = GradientBoostingRegressor(loss="quantile", alpha=0.10, n_estimators=120, max_depth=4, random_state=42)
    gbr_p90 = GradientBoostingRegressor(loss="quantile", alpha=0.90, n_estimators=120, max_depth=4, random_state=42)
    gbr_p50.fit(X_train, y_train)
    gbr_p10.fit(X_train, y_train)
    gbr_p90.fit(X_train, y_train)
    pred_p50 = np.maximum(0, gbr_p50.predict(X_test))

    results = [
        {
            "Model": "Linear Regression (Baseline)",
            "MAE": round(mean_absolute_error(y_test, pred_lr), 2),
            "R2": round(r2_score(y_test, pred_lr), 3),
            "WMAPE (%)": round(compute_wmape(y_test, pred_lr), 2),
        },
        {
            "Model": f"Decision Tree (max_depth={tree_depth})",
            "MAE": round(mean_absolute_error(y_test, pred_dt), 2),
            "R2": round(r2_score(y_test, pred_dt), 3),
            "WMAPE (%)": round(compute_wmape(y_test, pred_dt), 2),
        },
        {
            "Model": "Quantile Gradient Boosting (P50)",
            "MAE": round(mean_absolute_error(y_test, pred_p50), 2),
            "R2": round(r2_score(y_test, pred_p50), 3),
            "WMAPE (%)": round(compute_wmape(y_test, pred_p50), 2),
        },
    ]

    if TORCH_AVAILABLE:
        pred_lstm = train_lstm_model(X_train_sc, y_train, X_test_sc, epochs=30)
        results.append({
            "Model": "PyTorch LSTM",
            "MAE": round(mean_absolute_error(y_test, pred_lstm), 2),
            "R2": round(r2_score(y_test, pred_lstm), 3),
            "WMAPE (%)": round(compute_wmape(y_test, pred_lstm), 2),
        })

    with tab2:
        st.subheader("Model Performance Comparison (MAE, R², WMAPE)")
        res_df = pd.DataFrame(results)
        st.dataframe(res_df, use_container_width=True)
        if not TORCH_AVAILABLE:
            st.info("Install `torch` to enable the PyTorch LSTM benchmark row.")

    # ---------------- TAB 3: MULTI-HORIZON FORECAST & INVENTORY ----------------
    with tab3:
        st.subheader(f"{horizon_days}-Day Probabilistic Forecast (P10 / P50 / P90)")
        last_row = sub_df.iloc[-1].copy()
        future_dates = pd.date_range(last_row["date"] + pd.Timedelta(days=1), periods=horizon_days, freq="D")

        future_rows = []
        rolling_hist = list(sub_df["units_sold"].tail(7).values)
        for dt in future_dates:
            lag_1 = rolling_hist[-1]
            lag_7 = rolling_hist[-7] if len(rolling_hist) >= 7 else rolling_hist[0]
            row_feat = pd.DataFrame([{
                "promo_flag": 1 if dt.dayofweek == 5 else 0,
                "is_holiday": 0,
                "is_weekend": 1 if dt.dayofweek >= 5 else 0,
                "competitor_price_idx": float(last_row["competitor_price_idx"]),
                "web_trend_idx": float(last_row["web_trend_idx"]),
                "macro_idx": float(last_row["macro_idx"]),
                "day_of_week": dt.dayofweek,
                "month": dt.month,
                "lag_1": lag_1,
                "lag_7": lag_7,
                "rolling_mean_7": float(np.mean(rolling_hist[-7:])),
                "rolling_std_7": float(np.std(rolling_hist[-7:])),
            }])
            p10 = max(0.0, float(gbr_p10.predict(row_feat)[0]))
            p50 = max(0.0, float(gbr_p50.predict(row_feat)[0]))
            p90 = max(p50, float(gbr_p90.predict(row_feat)[0]))
            rolling_hist.append(p50)
            future_rows.append({"date": dt, "P10_low": p10, "P50_median": p50, "P90_high": p90})

        fc_df = pd.DataFrame(future_rows)

        fig_fc, ax_fc = plt.subplots(figsize=(10, 3.5))
        recent = sub_df.tail(30)
        ax_fc.plot(recent["date"], recent["units_sold"], label="Historical Sales", color="#1f77b4")
        ax_fc.plot(fc_df["date"], fc_df["P50_median"], label="Forecast (P50)", color="#2ca02c", marker="o", markersize=3)
        ax_fc.fill_between(fc_df["date"], fc_df["P10_low"], fc_df["P90_high"], color="#2ca02c", alpha=0.2, label="P10–P90 Interval")
        ax_fc.set_title(f"Multi-Horizon Demand Forecast — {selected_sku} ({selected_dc})")
        ax_fc.legend()
        st.pyplot(fig_fc)

        current_inv = float(last_row["inventory_on_hand"])
        total_p50 = float(fc_df["P50_median"].sum())
        safety_stock = float((fc_df["P90_high"] - fc_df["P50_median"]).mean() * 1.5)
        recommended_order = max(0.0, total_p50 + safety_stock - current_inv)

        c1, c2, c3 = st.columns(3)
        c1.metric("Current Inventory", f"{current_inv:.0f} units")
        c2.metric(f"{horizon_days}-Day Expected Demand (P50)", f"{total_p50:.0f} units")
        c3.metric("Recommended Reorder Qty", f"{recommended_order:.0f} units")

    # ---------------- TAB 4: SHAP EXPLAINABILITY ----------------
    with tab4:
        st.subheader("Forecast Driver Explainability (SHAP / Feature Importance)")
        if SHAP_AVAILABLE:
            explainer = shap.TreeExplainer(gbr_p50)
            shap_vals = explainer.shap_values(X_test)
            mean_abs_shap = np.abs(shap_vals).mean(axis=0)
            imp_df = pd.DataFrame({"Feature": feature_cols, "Mean |SHAP|": mean_abs_shap}).sort_values("Mean |SHAP|", ascending=True)
            title_txt = "Global SHAP Feature Impact on Demand Forecast"
        else:
            imp_df = pd.DataFrame({
                "Feature": feature_cols,
                "Importance": gbr_p50.feature_importances_,
            }).sort_values("Importance", ascending=True)
            title_txt = "Feature Importance (install `shap` for exact SHAP values)"

        fig_sh, ax_sh = plt.subplots(figsize=(8, 4))
        val_col = imp_df.columns[1]
        ax_sh.barh(imp_df["Feature"], imp_df[val_col], color="#636efa")
        ax_sh.set_title(title_txt)
        ax_sh.set_xlabel(val_col)
        st.pyplot(fig_sh)


if __name__ == "__main__":
    main()