# DemandCast: Multi-Horizon Demand Forecasting & Inventory Intelligence

**Industry:** Retail / FMCG / Logistics  
**Core AI Stack:** Temporal Fusion Transformer (TFT), LSTM, SHAP, Scikit-learn  
**Deployment:** Streamlit (Live UI) | FastAPI | AWS Free Tier (SageMaker Studio Lab, EC2, S3)

---

## Business Problem

An FMCG retailer managing **500+ SKUs across 50 distribution centers** faces two costly forecasting failures:
- **Chronic Stockouts:** Losing an estimated **\$15M annually** on high-velocity items.
- **Excess Inventory:** Tying up **\$25M in working capital** on slow-moving products.

Traditional moving averages and seasonal decomposition cannot incorporate promotional calendars, competitor pricing, web search trends, or macroeconomic indicators. **DemandCast** solves this with multi-horizon, probabilistic forecasts (7–28 days ahead) targeting a **15–20% reduction in WMAPE** over baseline models, paired with **SHAP** and TFT attention explainability so supply chain teams can trust every forecast.

---

## Repository Structure

| File | Purpose |
| :--- | :--- |
| `app.py` | Live Streamlit dashboard for EDA, K-Means SKU segmentation, model benchmarking, probabilistic forecasting, and SHAP explainability |
| `train_tft.py` | End-to-end `pytorch-forecasting` Temporal Fusion Transformer training, `QuantileLoss` evaluation, and variable-importance plotting |
| `requirements.txt` | Python dependencies for data analysis, ML baselines, PyTorch/TFT, SHAP, and Streamlit |

---

## Foundations & Modeling Pipeline

1. **Python & Version Control (Module 1):** Modular pipeline functions, SKU/DC metadata structures, and GitHub version control.
2. **Data Analysis & EDA (Module 2):** Pandas & NumPy data cleaning, missing-value imputation, lag/rolling feature engineering (`lag_1`, `lag_7`, `rolling_mean_7`), and Matplotlib/Seaborn trend analysis.
3. **Machine Learning Baselines & Segmentation (Module 3):**
   - **K-Means Clustering:** Segments SKUs into *Tier A (High-Velocity)*, *Tier B (Moderate/Seasonal)*, and *Tier C (Slow-Moving)* using `StandardScaler` and `groupby().mean()`.
   - **Supervised Baselines:** `LinearRegression` and `DecisionTreeRegressor(max_depth=6)` evaluated on **MAE**, **$R^2$**, and **WMAPE**.
4. **Deep Learning & Explainability:**
   - **PyTorch LSTM:** Captures sequential temporal patterns.
   - **Temporal Fusion Transformer (TFT):** Handles static metadata (`sku_id`, `category`, `dc_id`), known future inputs (`promo_flag`, `is_holiday`, `competitor_price_idx`), and outputs 7 quantiles (P10–P90).
   - **SHAP:** Quantifies per-feature impact on demand predictions.

---

## Quickstart

### 1. Install Dependencies
```bash
git clone https://github.com/mukilkarki/demandcast-multi-horizon-demand-forecasting.git
cd demandcast-multi-horizon-demand-forecasting
pip install -r requirements.txt
```

### 2. Launch the Live Streamlit App
```bash
streamlit run app.py
```

### 3. Train the Temporal Fusion Transformer (TFT)
```bash
python train_tft.py
```
*Tip: Use **SageMaker Studio Lab (free T4 GPU)** for faster TFT training, and store datasets/checkpoints in **Amazon S3 (5GB free tier)**.*

---

## Datasets & References

- **Datasets:** M5 Forecasting (Walmart), Favorita Grocery Sales (Kaggle), UCI Time Series Datasets
- **Architecture:** `pytorch-forecasting` `TimeSeriesDataSet` + `TemporalFusionTransformer` with `QuantileLoss`
