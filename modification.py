# BEFORE
def build_full_exog(
    train_df, test_df,
    train_y, test_y,
    cov_train_forecasts, cov_test_forecasts,
    dummy_cols, lag_cols, covariates,
) -> tuple:

    lag_train = build_exog_from_series(train_y)[lag_cols]

    # ← DATA LEAKAGE: uses actual test_y values to compute lags
    lag_test = build_exog_from_series(
        pd.concat([train_y, test_y])
    )[lag_cols].loc[test_y.index]

    ...

    train_exog = pd.concat([train_df[dummy_cols], cov_train_df, lag_train], axis=1)
    test_exog  = pd.concat([test_df[dummy_cols],  cov_test_df,  lag_test],  axis=1)

    # ← WRONG: bfill on test fills NaNs with future actuals
    train_exog = train_exog.bfill()
    test_exog  = test_exog.bfill()

    return train_exog, test_exog


### 

# AFTER
def build_full_exog(
    train_df, test_df,
    train_y, test_y,
    cov_train_forecasts, cov_test_forecasts,
    dummy_cols, lag_cols, covariates,
) -> tuple:
    """
    Returns
    -------
    train_exog : full exog (dummies + covariates + lag features), bfill on train only
    test_exog_base : dummies + covariates ONLY — no lag columns, no bfill.
                     Lag features for test are built step-by-step inside
                     recursive_forecast_with_exog to avoid data leakage.
    """
    # ── Covariate columns ─────────────────────────────────────────
    cov_train_parts, cov_test_parts = {}, {}
    for col, lag in covariates.items():
        col_name = f"{col}_lag{lag}" if lag else col
        if lag == 0:
            cov_train_parts[col_name] = train_df[col].values
            cov_test_parts[col_name]  = cov_test_forecasts[col].values
        else:
            full_series = pd.concat([train_df[col], test_df[col]])
            cov_train_parts[col_name] = full_series.shift(lag).loc[train_df.index].values
            # lag > 0 means we look back into training → no leakage
            cov_test_parts[col_name]  = full_series.shift(lag).loc[test_df.index].values

    cov_train_df = pd.DataFrame(cov_train_parts, index=train_df.index)
    cov_test_df  = pd.DataFrame(cov_test_parts,  index=test_df.index)

    # ── Lag features — training only ─────────────────────────────
    # bfill is safe here: fills NaN lags at the very start of training history
    lag_train = build_exog_from_series(train_y)[lag_cols].bfill()

    # ── Assemble ──────────────────────────────────────────────────
    train_exog = pd.concat(
        [train_df[dummy_cols], cov_train_df, lag_train], axis=1
    ).bfill()   # bfill only on train

    # test_exog_base has NO lag columns — lags are computed in the recursive loop
    test_exog_base = pd.concat(
        [test_df[dummy_cols], cov_test_df], axis=1
    )           # NO bfill on test

    return train_exog, test_exog_base

#### recursive_forecast_with_exog

# BEFORE — inside the loop, lag computation was hardcoded
for col in lag_cols:
    if col == "lag_1":
        lag_vals[col] = float(hist.iloc[-1])
    elif col == "lag_12":
        lag_vals[col] = float(hist.iloc[-12]) if len(hist) >= 12 else float(hist.iloc[0])
    elif col == "ma_3":
        lag_vals[col] = float(hist.iloc[-3:].mean())
    elif col == "month_num":
        lag_vals[col] = int(pd.to_datetime(dt).month)
    else:
        n = int(col.split("_")[1])
        lag_vals[col] = float(hist.iloc[-n]) if len(hist) >= n else float(hist.iloc[0])


# AFTER — generic, works for all horizons
# hist = train_y at start; grows with forecasted values each step.
# For test step t and lag k:
#   t <= k  →  hist.iloc[-k] points into training actuals  ✓
#   t >  k  →  hist.iloc[-k] points to a previously forecasted value  ✓
for col in lag_cols:
    if col == "month_num":
        lag_vals[col] = int(pd.to_datetime(dt).month)
    elif col == "quat_num":
        lag_vals[col] = int(pd.to_datetime(dt).quarter)
    elif col.startswith("ma_"):
        window = int(col.split("_")[1])
        # rolling mean over last `window` values — all from hist (no leakage)
        lag_vals[col] = float(hist.iloc[-window:].mean()) if len(hist) >= window \
                        else float(hist.mean())
    elif col.startswith("lag_"):
        k = int(col.split("_")[1])
        # hist always contains train actuals + forecasted values so far
        lag_vals[col] = float(hist.iloc[-k]) if len(hist) >= k \
                        else float(hist.iloc[0])
    else:
        raise ValueError(f"Unknown lag column: {col!r}. "
                         "Add a handler in recursive_forecast_with_exog.")



###########

# BEFORE — 2023 and 2024 used direct forecast
pred_df_2023, result_2023 = fit_and_forecast(
    train_y_23, test_y_23, train_exog_23, test_exog_23, best_params
)
pred_df_2024, result_2024 = fit_and_forecast(
    train_y_24, test_y_24, train_exog_24, test_exog_24, best_params
)


# AFTER — fit model and forecast recursively for all three horizons

def fit_and_forecast_recursive(
    train_y, test_y,
    train_exog, test_exog_base,      # note: test_exog_base has no lag cols
    params, lag_cols, dummy_cols,
    m=_M, model_label="SARIMAX",
):
    """
    Fits SARIMAX on train, then forecasts test using recursive step-by-step
    prediction to correctly handle lag features without data leakage.
    """
    p,d,q = int(params.p), int(params.d), int(params.q)
    P,D,Q = int(params.P), int(params.D), int(params.Q)

    result = SARIMAX(
        train_y, exog=train_exog,
        order=(p,d,q), seasonal_order=(P,D,Q,m),
        trend="n",
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)

    fc = recursive_forecast_with_exog(
        result_obj    = result,
        history       = train_y,
        future_index  = test_y.index,
        future_cov_df = test_exog_base,   # dummies + covariates only
        lag_cols      = lag_cols,
        dummy_cols    = dummy_cols,
    )

    pred_df = build_pred_df(fc.values, test_y, model_label=model_label)
    return pred_df, result


# ── All three horizons now use the same leakage-free function ─────
pred_df_2023, result_2023 = fit_and_forecast_recursive(
    train_y_23, test_y_23, train_exog_23, test_exog_23,
    best_params, LAG_COLS, DUMMY_COLS,
)
pred_df_2024, result_2024 = fit_and_forecast_recursive(
    train_y_24, test_y_24, train_exog_24, test_exog_24,
    best_params, LAG_COLS, DUMMY_COLS,
)
pred_df_2025, result_2025 = fit_and_forecast_recursive(
    train_y_25, test_y_25, train_exog_25, test_exog_25,
    best_params, LAG_COLS, DUMMY_COLS,
)

########

# BEFORE
train_exog_23, test_exog_23 = build_full_exog(...)
train_exog_24, test_exog_24 = build_full_exog(...)
train_exog_25, test_exog_25 = build_full_exog(...)

# AFTER — name makes clear this is the base (no lags) for test
train_exog_23, test_exog_23 = build_full_exog(...)   # test_exog_23 = base only
train_exog_24, test_exog_24 = build_full_exog(...)   # test_exog_24 = base only
train_exog_25, test_exog_25 = build_full_exog(...)   # test_exog_25 = base only
# variable names stay the same — just be aware they no longer contain lag cols
