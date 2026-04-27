def evaluate_pred_df(
    pred_df: pd.DataFrame,
    target_metric: str,
) -> None:
    """
    Print error metrics comparing all forecast types against Actual values
    within a long-format prediction DataFrame.
    """
    y_actual = (
        pred_df[pred_df["FORECAST_TYPE"] == "Actual"]
        .sort_values("DATE")
        .set_index("DATE")["METRIC_VALUE"]
    )
    print(f"\n{'═'*55}")
    print(f"  Error Metrics — {target_metric}")
    print(f"{'═'*55}")

    # Iterate over all models/benchmarks, skipping 'Actual'
    models = [m for m in pred_df["FORECAST_TYPE"].unique() if m != "Actual"]
    
    for model_label in models:
        subset = pred_df[pred_df["FORECAST_TYPE"] == model_label]
        if subset.empty:
            print(f"  {model_label} — no data")
            continue
            
        y_pred = subset.sort_values("DATE").set_index("DATE")["METRIC_VALUE"]
        common = y_actual.index.intersection(y_pred.index)
        if not len(common):
            print(f"  {model_label} — no overlapping dates")
        else:
            print_metrics(
                model_label,
                y_actual[common].values.astype(float),
                y_pred[common].values.astype(float),
            )
    print(f"{'═'*55}")


def plot_all_horizons(
    pred_2024: pd.DataFrame,
    pred_2025: pd.DataFrame,
    target_metric: str,
    pred_2023: pd.DataFrame | None = None,
    model_label: str = "SARIMAX",
) -> None:
    """
    Render side-by-side panels — skipping 2023 if not provided.
    """
    horizon_specs = []
    if pred_2023 is not None and not pred_2023.empty:
        horizon_specs.append(("2023 Test Horizon (tuning)", pred_2023))
        
    horizon_specs.extend([
        ("2024 Test Horizon (tuning)", pred_2024),
        ("2025 Production Forecast",   pred_2025),
    ])
    
    n_panels = len(horizon_specs)
    fig, axes = plt.subplots(1, n_panels, figsize=(10 * n_panels, 6))
    fig.suptitle(target_metric, fontsize=15, fontweight="bold", y=1.01)

    # Ensure axes is iterable even if there's only 1 panel
    if not isinstance(axes, (list, np.ndarray)):
        axes = [axes]

    for ax, (title, pred_df) in zip(axes, horizon_specs):
        existing = [k for k in _PLOT_ORDER if k in pred_df["FORECAST_TYPE"].unique()]
        for k in pred_df["FORECAST_TYPE"].unique():
            if k not in existing:
                existing.append(k)

        for label in existing:
            subset = pred_df[pred_df["FORECAST_TYPE"] == label].sort_values("DATE")
            ax.plot(
                range(len(subset)),
                subset["METRIC_VALUE"].values,
                label=label,
                color=_PALETTE.get(label),
                linewidth=2,
            )

        # ── MAPE annotation ──────────────────────────────────────
        actual_vals = pred_df[pred_df["FORECAST_TYPE"] == "Actual"]["METRIC_VALUE"].values
        model_vals  = pred_df[pred_df["FORECAST_TYPE"] == model_label]["METRIC_VALUE"].values
        if len(actual_vals) and len(model_vals):
            m = float(np.mean(np.abs((actual_vals - model_vals) / actual_vals)) * 100)
            ax.set_title(f"{title}\nMAPE: {m:.2f}%", fontsize=11)
        else:
            ax.set_title(title, fontsize=11)

        anchor   = pred_df[pred_df["FORECAST_TYPE"] == existing[0]].sort_values("DATE")
        x_labels = anchor["DATE"].astype(str).tolist()
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=90, fontsize=7)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.show()

# Modify Cell 9

# ── Horizon 2023 ──────────────────────────────────────────────────
if WEIGHTED_TUNING:
    pred_df_2023, result_2023 = fit_and_forecast(
        train_y_23, test_y_23, train_x_23, test_x_23, best_params
    )
else:
    pred_df_2023, result_2023 = None, None

# ── Horizon 2024 ──────────────────────────────────────────────────
pred_df_2024, result_2024 = fit_and_forecast(
    train_y_24, test_y_24, train_x_24, test_x_24, best_params
)

# ── Horizon 2025 (production) ─────────────────────────────────────
pred_df_2025, result_2025 = fit_and_forecast(
    train_y_25, test_y_25, train_x_25, test_x_25, best_params
)
print("Horizon models processed successfully.")

# Modify Cell 10

# ── Add Benchmarks to 2024 ─────────────────────────────────────────
benchmark_frames_2024 = []
for label in ["2024 0+12", "original base case"]:
    if label in cfg["benchmark_labels"]:
        bdf = get_benchmark(
            metric_df, portfolio, sub_portfolio,
            TARGET_METRIC, test_y_24.index, label,
        )
        if not bdf.empty:
            benchmark_frames_2024.append(bdf)

pred_df_2024 = build_pred_df(
    forecast_values = pred_df_2024[pred_df_2024["FORECAST_TYPE"] == "SARIMAX"]["METRIC_VALUE"].values,
    test_series     = test_y_24,
    model_label     = "SARIMAX",
    benchmark_dfs   = benchmark_frames_2024,
)

# ── Add Benchmarks to 2025 ─────────────────────────────────────────
benchmark_frames_2025 = []
for label in cfg["benchmark_labels"]:
    bdf = get_benchmark(
        metric_df, portfolio, sub_portfolio,
        TARGET_METRIC, test_y_25.index, label,
    )
    if not bdf.empty:
        benchmark_frames_2025.append(bdf)

pred_df_2025 = build_pred_df(
    forecast_values = pred_df_2025[pred_df_2025["FORECAST_TYPE"] == "SARIMAX"]["METRIC_VALUE"].values,
    test_series     = test_y_25,
    model_label     = "SARIMAX",
    benchmark_dfs   = benchmark_frames_2025,
)

# Modify Cell 11.1

horizons = []
if WEIGHTED_TUNING and pred_df_2023 is not None:
    horizons.append(("2023 horizon", pred_df_2023))
    
horizons.extend([
    ("2024 horizon", pred_df_2024),
    ("2025 forecast", pred_df_2025),
])

for label, pred_df in horizons:
    print(f"\n{'─'*55}")
    print(f"  {label}")
    evaluate_pred_df(pred_df, TARGET_METRIC)

# Modify Cell 11.2

if WEIGHTED_TUNING and pred_df_2023 is not None:
    plot_results(pred_df_2023, f"SARIMAX · 2023 Test Horizon · {TARGET_METRIC}")

plot_results(pred_df_2024, f"SARIMAX · 2024 Test Horizon · {TARGET_METRIC}")
plot_results(pred_df_2025, f"SARIMAX · 2025 Production Forecast · {TARGET_METRIC}")

# Modify Cell 11.3

plot_all_horizons(pred_df_2024, pred_df_2025, TARGET_METRIC, pred_2023=pred_df_2023)
