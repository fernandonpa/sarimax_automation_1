# config.yaml

# ── Auto-ARIMA settings for covariate forecasting (Notebook 02 only) ─────────
auto_arima:
  seasonal:          true
  m:                 12
  start_p:           0
  start_q:           0
  max_p:             1
  max_q:             3
  start_P:           0
  start_Q:           0
  max_P:             2
  max_Q:             2
  d:                 null     # null → auto-select via unit-root test
  D:                 null     # null → auto-select
  stepwise:          true
  suppress_warnings: true
  error_action:      "ignore"

# ADD to the imports cell
from pmdarima import auto_arima

# BEFORE  (the whole "Auto-SARIMAX helper" cell)
_COV_GRID = list(itertools.product(...))
_M = 12

def auto_sarimax_forecast(
    train_series: pd.Series,
    steps: int,
    grid=_COV_GRID,
    m: int = _M,
) -> pd.Series:
    ...


# AFTER
_M = 12

# Load default Auto-ARIMA parameters from config
_AUTO_ARIMA_DEFAULTS: dict = cfg["auto_arima"]


def auto_arima_forecast(
    train_series: pd.Series,
    steps: int,
    arima_kwargs: dict | None = None,
) -> pd.Series:
    """
    Fit pmdarima.auto_arima on train_series and forecast `steps` ahead.

    Parameters
    ----------
    train_series  : endogenous training series
    steps         : number of periods to forecast
    arima_kwargs  : optional per-covariate overrides merged on top of the
                    config defaults (e.g. {"max_p": 2, "max_q": 2})

    Returns
    -------
    pd.Series of length `steps` with a RangeIndex (caller aligns dates).

    Auto-ARIMA selection
    ────────────────────
    pmdarima searches over (p, d, q)(P, D, Q)[m] using the AIC criterion.
    d / D = null → chosen via KPSS / CH unit-root tests automatically.
    stepwise=True uses the Hyndman-Khandakar algorithm for speed.
    """
    # Merge defaults with any per-covariate overrides
    params = {**_AUTO_ARIMA_DEFAULTS, **(arima_kwargs or {})}

    # pmdarima uses None not yaml null — already handled by yaml.safe_load
    model = auto_arima(
        train_series,
        seasonal          = params["seasonal"],
        m                 = params["m"],
        start_p           = params["start_p"],
        start_q           = params["start_q"],
        max_p             = params["max_p"],
        max_q             = params["max_q"],
        start_P           = params["start_P"],
        start_Q           = params["start_Q"],
        max_P             = params["max_P"],
        max_Q             = params["max_Q"],
        d                 = params["d"],
        D                 = params["D"],
        stepwise          = params["stepwise"],
        suppress_warnings = params["suppress_warnings"],
        error_action      = params["error_action"],
        information_criterion = "aic",
    )
    fc = model.predict(n_periods=steps)
    return pd.Series(fc)


# BEFORE
_cov_train_23 = train_2023[_COV_NAME].astype(float)
_fc_23 = auto_sarimax_forecast(_cov_train_23, steps=len(test_2023))

_cov_train_24 = train_2024[_COV_NAME].astype(float)
_fc_24 = auto_sarimax_forecast(_cov_train_24, steps=len(test_2024))

_cov_train_25 = train_2025[_COV_NAME].astype(float)
_fc_25 = auto_sarimax_forecast(_cov_train_25, steps=len(test_2025))

# AFTER
_COV_NAME = "60+ DQ Rate"

# Per-covariate overrides — remove keys to fall back to config defaults
_COV_KWARGS = {
    # "max_p": 2,   # example override
}

_cov_train_23 = train_2023[_COV_NAME].astype(float)
_fc_23 = auto_arima_forecast(_cov_train_23, steps=len(test_2023), arima_kwargs=_COV_KWARGS)
_fc_23.index = test_2023.index
cov_forecasts_2023[_COV_NAME] = _fc_23

_cov_train_24 = train_2024[_COV_NAME].astype(float)
_fc_24 = auto_arima_forecast(_cov_train_24, steps=len(test_2024), arima_kwargs=_COV_KWARGS)
_fc_24.index = test_2024.index
cov_forecasts_2024[_COV_NAME] = _fc_24

_cov_train_25 = train_2025[_COV_NAME].astype(float)
_fc_25 = auto_arima_forecast(_cov_train_25, steps=len(test_2025), arima_kwargs=_COV_KWARGS)
_fc_25.index = test_2025.index
cov_forecasts_2025[_COV_NAME] = _fc_25

print(f"{_COV_NAME!r} — selected order: {model_summary_str(_cov_train_25, _COV_KWARGS)}")

############3

def model_summary_str(train_series, kwargs):
    """Return the selected ARIMA order string for a quick sanity check."""
    params = {**_AUTO_ARIMA_DEFAULTS, **kwargs}
    m = auto_arima(train_series, seasonal=params["seasonal"], m=params["m"],
                   start_p=params["start_p"], start_q=params["start_q"],
                   max_p=params["max_p"], max_q=params["max_q"],
                   start_P=params["start_P"], start_Q=params["start_Q"],
                   max_P=params["max_P"], max_Q=params["max_Q"],
                   d=params["d"], D=params["D"],
                   stepwise=params["stepwise"],
                   suppress_warnings=True, error_action="ignore")
    return str(m.order) + str(m.seasonal_order)
