# BEFORE
def plot_all_horizons(
    pred_2023: pd.DataFrame,
    pred_2024: pd.DataFrame,
    pred_2025: pd.DataFrame,
    target_metric: str,
    model_label: str = "SARIMAX",
) -> None:
    horizon_specs = [
        ("2023 Test Horizon (tuning)", pred_2023),
        ("2024 Test Horizon (tuning)", pred_2024),
        ("2025 Production Forecast",   pred_2025),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(30, 6))

# AFTER
def plot_all_horizons(
    pred_2024: pd.DataFrame,
    pred_2025: pd.DataFrame,
    target_metric: str,
    model_label: str = "SARIMAX",
    pred_2023: pd.DataFrame | None = None,   # optional
) -> None:
    horizon_specs = []
    if pred_2023 is not None:
        horizon_specs.append(("2023 Test Horizon (tuning)", pred_2023))
    horizon_specs += [
        ("2024 Test Horizon (tuning)", pred_2024),
        ("2025 Production Forecast",   pred_2025),
    ]
    n_panels = len(horizon_specs)
    fig, axes = plt.subplots(1, n_panels, figsize=(10 * n_panels, 6))
    if n_panels == 1:
        axes = [axes]   # ensure iterable when only one panel

# BEFORE
def evaluate_pred_df(
    pred_df: pd.DataFrame,
    model_label: str,
    target_metric: str,
) -> None:
    ...
    print(f"  Error Metrics — {target_metric}")
    print(f"{'═'*55}")

    subset = pred_df[pred_df["FORECAST_TYPE"] == model_label]
    if subset.empty:
        print(f"  {model_label} — no data")
    else:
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


# AFTER
def evaluate_pred_df(
    pred_df: pd.DataFrame,
    model_labels: str | list[str],          # now accepts one or many
    target_metric: str,
) -> None:
    if isinstance(model_labels, str):
        model_labels = [model_labels]

    y_actual = (
        pred_df[pred_df["FORECAST_TYPE"] == "Actual"]
        .sort_values("DATE")
        .set_index("DATE")["METRIC_VALUE"]
    )
    print(f"\n{'═'*55}")
    print(f"  Error Metrics — {target_metric}")
    print(f"{'═'*55}")

    for label in model_labels:
        subset = pred_df[pred_df["FORECAST_TYPE"] == label]
        if subset.empty:
            print(f"  {label} — no data")
            continue
        y_pred = subset.sort_values("DATE").set_index("DATE")["METRIC_VALUE"]
        common = y_actual.index.intersection(y_pred.index)
        if not len(common):
            print(f"  {label} — no overlapping dates")
            continue
        print_metrics(
            label,
            y_actual[common].values.astype(float),
            y_pred[common].values.astype(float),
        )
    print(f"{'═'*55}")

# Section 10 / 11: add benchmarks to 2024 pred_df

# After pred_df_2024 is created — add benchmarks for 2024 overlay
benchmark_frames_24 = []
for label in ["2024 0+12", "original base case"]:
    bdf = get_benchmark(
        metric_df, portfolio, sub_portfolio,
        TARGET_METRIC, test_y_24.index, label,
    )
    if not bdf.empty:
        benchmark_frames_24.append(bdf)

pred_df_2024 = build_pred_df(
    forecast_values = pred_df_2024[pred_df_2024["FORECAST_TYPE"] == "SARIMAX"]["METRIC_VALUE"].values,
    test_series     = test_y_24,
    model_label     = "SARIMAX",
    benchmark_dfs   = benchmark_frames_24,
)


# Results section: updated evaluate_pred_df calls

# BEFORE
for label, pred_df in [
    ("2023 horizon",  pred_df_2023),
    ("2024 horizon",  pred_df_2024),
    ("2025 forecast", pred_df_2025),
]:
    evaluate_pred_df(pred_df, "SARIMAX", TARGET_METRIC)

# AFTER
evaluate_pred_df(pred_df_2023, "SARIMAX", TARGET_METRIC)

evaluate_pred_df(pred_df_2024,
    ["SARIMAX", "2024 0+12", "original base case"],
    TARGET_METRIC)

evaluate_pred_df(pred_df_2025,
    ["SARIMAX", "2024 0+12", "2025 0+12", "original base case"],
    TARGET_METRIC)


# Both notebooks — Combined plot call

# BEFORE
plot_all_horizons(pred_df_2023, pred_df_2024, pred_df_2025, TARGET_METRIC)

# AFTER — pass pred_2023 only when weighted_tuning was used
plot_all_horizons(
    pred_2024     = pred_df_2024,
    pred_2025     = pred_df_2025,
    target_metric = TARGET_METRIC,
    pred_2023     = pred_df_2023 if WEIGHTED_TUNING else None,
)

