"""
DemandCast: Temporal Fusion Transformer (TFT) Training Pipeline
Uses PyTorch Forecasting + Lightning for multi-horizon probabilistic demand forecasting.
Target: 15-20% WMAPE reduction vs. moving-average / linear baselines.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

warnings.filterwarnings("ignore")


def generate_training_data(n_days: int = 400, seed: int = 42) -> pd.DataFrame:
    """Generate multi-SKU, multi-DC retail demand data for TFT training."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")

    skus = [
        ("SKU_101", "Beverages", 220),
        ("SKU_102", "Snacks", 180),
        ("SKU_103", "Dairy", 140),
        ("SKU_104", "Personal Care", 75),
        ("SKU_105", "Household", 55),
    ]
    dcs = ["DC_North", "DC_South", "DC_West"]

    rows = []
    for sku_id, category, base_demand in skus:
        for dc_id in dcs:
            dc_mult = {"DC_North": 1.15, "DC_South": 1.0, "DC_West": 0.85}[dc_id]
            for idx, dt in enumerate(dates):
                is_weekend = int(dt.dayofweek >= 5)
                is_holiday = int((dt.month == 12 and dt.day in [24, 25, 31]) or (dt.month == 11 and dt.day in [24, 25]))
                promo_flag = int(rng.random() < 0.18)
                competitor_price_idx = float(rng.normal(1.0, 0.05))
                web_trend_idx = float(50 + 15 * np.sin(2 * np.pi * idx / 30) + rng.normal(0, 4))
                macro_idx = float(100 + 0.02 * idx + rng.normal(0, 0.4))

                seasonality = 1.0 + 0.20 * np.sin(2 * np.pi * idx / 90)
                expected = (
                    base_demand
                    * dc_mult
                    * seasonality
                    * (1.38 if promo_flag else 1.0)
                    * (1.45 if is_holiday else 1.0)
                    * (1.12 if is_weekend else 1.0)
                    * (1.0 + (competitor_price_idx - 1.0) * 0.8)
                )
                units_sold = max(0.0, float(round(expected + rng.normal(0, expected * 0.10))))

                rows.append({
                    "date": dt,
                    "time_idx": idx,
                    "sku_id": sku_id,
                    "category": category,
                    "dc_id": dc_id,
                    "series_id": f"{sku_id}_{dc_id}",
                    "day_of_week": str(dt.dayofweek),
                    "month": str(dt.month),
                    "promo_flag": str(promo_flag),
                    "is_holiday": str(is_holiday),
                    "is_weekend": str(is_weekend),
                    "competitor_price_idx": competitor_price_idx,
                    "web_trend_idx": web_trend_idx,
                    "macro_idx": macro_idx,
                    "units_sold": units_sold,
                })

    return pd.DataFrame(rows)


def compute_wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Weighted Mean Absolute Percentage Error (%)."""
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0) if denom > 0 else 0.0


def train_tft_pipeline(
    csv_path: str | None = None,
    max_encoder_length: int = 30,
    max_prediction_length: int = 14,
    max_epochs: int = 20,
    batch_size: int = 64,
    output_dir: str = "artifacts/tft_model",
):
    """End-to-end TFT dataset setup, training, evaluation, and interpretability."""
    pl.seed_everything(42, workers=True)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_path) if csv_path else generate_training_data()
    training_cutoff = df["time_idx"].max() - max_prediction_length

    training_ds = TimeSeriesDataSet(
        df[df["time_idx"] <= training_cutoff],
        time_idx="time_idx",
        target="units_sold",
        group_ids=["sku_id", "dc_id"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["sku_id", "category", "dc_id"],
        time_varying_known_categoricals=["day_of_week", "month", "promo_flag", "is_holiday", "is_weekend"],
        time_varying_known_reals=["time_idx", "competitor_price_idx", "macro_idx"],
        time_varying_unknown_reals=["units_sold", "web_trend_idx"],
        target_normalizer=GroupNormalizer(groups=["sku_id", "dc_id"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation_ds = TimeSeriesDataSet.from_dataset(
        training_ds, df, predict=True, stop_randomization=True
    )

    train_loader = training_ds.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_loader = validation_ds.to_dataloader(train=False, batch_size=batch_size * 2, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training_ds,
        learning_rate=0.03,
        hidden_size=32,
        attention_head_size=4,
        dropout=0.15,
        hidden_continuous_size=16,
        output_size=7,  # 7 quantiles for QuantileLoss()
        loss=QuantileLoss(),
        log_interval=10,
        reduce_on_plateau_patience=4,
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=5, mode="min"),
        ModelCheckpoint(dirpath=output_dir, filename="tft-best-{epoch:02d}-{val_loss:.2f}", monitor="val_loss", mode="min"),
    ]

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices=1,
        gradient_clip_val=0.1,
        callbacks=callbacks,
        enable_progress_bar=True,
    )

    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # Load best checkpoint & evaluate
    best_model_path = trainer.checkpoint_callback.best_model_path
    best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path)

    raw_preds = best_tft.predict(val_loader, mode="raw", return_x=True)
    # Index 3 corresponds to the 0.50 (median) quantile in default 7-quantile QuantileLoss
    y_pred_p50 = raw_preds.output.prediction[:, :, 3].detach().cpu().numpy().flatten()
    y_true = raw_preds.x["decoder_target"].detach().cpu().numpy().flatten()

    mae = float(np.mean(np.abs(y_true - y_pred_p50)))
    wmape = compute_wmape(y_true, y_pred_p50)
    print(f"Validation MAE: {mae:.2f} | Validation WMAPE: {wmape:.2f}%")
    print(f"Best model saved to: {best_model_path}")

    # Save TFT built-in variable importance plot
    interpretation = best_tft.interpret_output(raw_preds.output, reduction="sum")
    figs = best_tft.plot_interpretation(interpretation)
    for name, fig in figs.items():
        fig.savefig(os.path.join(output_dir, f"tft_interpret_{name}.png"), bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    train_tft_pipeline()