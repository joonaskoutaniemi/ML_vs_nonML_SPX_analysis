import csv
import re
import pandas as pd
import numpy as np

from itertools import combinations
from pathlib import Path
from pandas.tseries.offsets import BDay
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler


# -----------------------------
# Settings (edit as needed)
# -----------------------------
DATA_PATTERNS = ("*.xlsx", "*.xls", "*.xlsm", "*.csv")
SHEET_NAME = 0
DATE_COL = "Date"
PRICE_COL = "Close"
OPEN_COL = "Open"
HIGH_COL = "High"
LOW_COL = "Low"
MACRO_FLAG_COL = "macro_flag"
COLUMN_ALIASES = {
    DATE_COL: ["Date", "date", "DATE", "Trade Date", "Date/Time"],
    PRICE_COL: ["Close", "Adj Close", "Close/Last", "Last", "Price", "Settle", "Close Price"],
    OPEN_COL: ["Open", "Last Open", "Open Price"],
    HIGH_COL: ["High", "High Price"],
    LOW_COL: ["Low", "Low Price"],
    MACRO_FLAG_COL: ["macro_flag", "MacroFlag", "macroFlag"]
}
CSV_SNIFF_DELIMITERS = [",", ";", "|", "\t"]
CSV_SAMPLE_BYTES = 4096
CSV_DEFAULT_KWARGS = {
    "sep": ",",
    "decimal": ".",
    "engine": "python",
    "encoding": "utf-8-sig"
}
MIN_ROWS_REQUIRED = 10
PRIMARY_TARGET_FILENAME = "S&P 500 Historical Data.csv"
EXCLUDED_FILENAMES = {
    "EconomicCalendar.csv",
    "EconomicCalendar_clean.csv"
}
ECON_CALENDAR_CLEAN = "EconomicCalendar_clean.csv"
TRAIN_WINDOW = 180
VALIDATION_WINDOW = 15
ENSEMBLE_WEIGHTS = (0.65, 0.35)
HIST_PARAM_GRID = [
    {
        "learning_rate": 0.03,
        "max_depth": 4,
        "max_iter": 700,
        "l2_regularization": 5e-4,
        "max_bins": 255,
        "min_samples_leaf": 20
    },
    {
        "learning_rate": 0.05,
        "max_depth": 6,
        "max_iter": 900,
        "l2_regularization": 1e-4,
        "max_bins": 255,
        "min_samples_leaf": 20
    },
    {
        "learning_rate": 0.02,
        "max_depth": 5,
        "max_iter": 1200,
        "l2_regularization": 1e-3,
        "max_bins": 255,
        "min_samples_leaf": 30
    },
    {
        "learning_rate": 0.04,
        "max_depth": 7,
        "max_iter": 1000,
        "l2_regularization": 5e-5,
        "max_bins": 255,
        "min_samples_leaf": 15
    }
]
TOP_PARAM_COUNT = 3
FORECAST_HORIZONS = (1, 2, 3)
FORECAST_METRICS = [
    ("open", OPEN_COL, "Next Open"),
    ("high", HIGH_COL, "Next High"),
    ("low", LOW_COL, "Next Low"),
    ("close", PRICE_COL, "Next Close")
]

TARGET_ENTRIES = []
for horizon in FORECAST_HORIZONS:
    for metric_key, source_col, base_label in FORECAST_METRICS:
        model_col = f"next_{metric_key}_rel_h{horizon}"
        actual_col = f"next_{metric_key}_h{horizon}"
        display_label = f"Day {horizon} {base_label}"
        TARGET_ENTRIES.append({
            "model_col": model_col,
            "actual_col": actual_col,
            "source_col": source_col,
            "display": display_label,
            "base_label": base_label,
            "metric": metric_key,
            "horizon": horizon
        })

TARGET_COLUMN_NAMES = [entry["model_col"] for entry in TARGET_ENTRIES]
TARGET_ACTUAL_MAP = {entry["model_col"]: entry["actual_col"] for entry in TARGET_ENTRIES}
TARGET_ACTUAL_COLUMNS = [entry["actual_col"] for entry in TARGET_ENTRIES]
TARGET_DISPLAY_MAP = {entry["model_col"]: entry["display"] for entry in TARGET_ENTRIES}
TARGET_ACTUAL_DISPLAY_MAP = {entry["actual_col"]: entry["display"] for entry in TARGET_ENTRIES}
TARGET_ENTRY_LOOKUP = {entry["model_col"]: entry for entry in TARGET_ENTRIES}
TARGET_ENTRY_BY_ACTUAL = {entry["actual_col"]: entry for entry in TARGET_ENTRIES}
TARGET_GROUPS = {}
for entry in TARGET_ENTRIES:
    TARGET_GROUPS.setdefault(entry["horizon"], []).append(entry)
BASE_FEATURE_COLUMNS = [
    "sma_diff",
    "rsi_14",
    "ret_5d",
    "vol_5d",
    MACRO_FLAG_COL,
    PRICE_COL,
    "sma_20_gap",
    "sma_50_gap",
    "zscore_20",
    "vol_10d",
    "lag_ret_1",
    "lag_ret_2"
]


def clean_numeric_token(value):
    """Convert messy numeric strings like '4,123.50' or '4.123,50' to float."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return value

    text = str(value).strip()
    if not text:
        return np.nan

    text = re.sub(r"[^\d,.\-]", "", text)
    if text.count(",") and text.count("."):
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "")
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")
    elif text.count(","):
        text = text.replace(",", ".")

    try:
        return float(text)
    except ValueError:
        return np.nan


def clean_numeric_series(series):
    """Vectorised numeric cleaning for columns stored as strings."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return series.map(clean_numeric_token)


def compute_rsi(series, period=14):
    """Compute a Relative Strength Index (RSI) for the provided price series."""
    delta = series.diff()

    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)

    roll_up = up.rolling(window=period, min_periods=period).mean()
    roll_down = down.rolling(window=period, min_periods=period).mean()

    rs = roll_up / roll_down
    rsi = 100 - (100 / (1 + rs))
    return rsi


def build_features(df):
    """
    Build the technical indicators used by the MLL pipeline.
    Returns the dataframe with engineered features and targets.
    """
    df = df.copy()
    df.sort_values(DATE_COL, inplace=True)

    df["return"] = df[PRICE_COL].pct_change()
    df["sma_5"] = df[PRICE_COL].rolling(window=5, min_periods=5).mean()
    df["sma_10"] = df[PRICE_COL].rolling(window=10, min_periods=10).mean()
    df["sma_20"] = df[PRICE_COL].rolling(window=20, min_periods=20).mean()
    df["sma_50"] = df[PRICE_COL].rolling(window=50, min_periods=50).mean()
    df["sma_diff"] = df["sma_5"] - df["sma_10"]
    df["sma_20_gap"] = df[PRICE_COL] - df["sma_20"]
    df["sma_50_gap"] = df[PRICE_COL] - df["sma_50"]

    df["rsi_14"] = compute_rsi(df[PRICE_COL], period=14)
    df["ret_5d"] = df["return"].rolling(window=5, min_periods=5).sum()
    df["vol_5d"] = df["return"].rolling(window=5, min_periods=5).std()
    df["vol_10d"] = df["return"].rolling(window=10, min_periods=10).std()
    df["lag_ret_1"] = df["return"].shift(1)
    df["lag_ret_2"] = df["return"].shift(2)

    roll_std_20 = df[PRICE_COL].rolling(window=20, min_periods=20).std()
    df["zscore_20"] = (df[PRICE_COL] - df["sma_20"]) / roll_std_20.replace(0, np.nan)

    if MACRO_FLAG_COL not in df.columns:
        df[MACRO_FLAG_COL] = 0

    df["next_date"] = df[DATE_COL].shift(-1)
    price_base = df[PRICE_COL].replace(0, np.nan)
    for entry in TARGET_ENTRIES:
        source_col = entry["source_col"]
        if source_col not in df.columns:
            df[entry["actual_col"]] = np.nan
            df[entry["model_col"]] = np.nan
            continue
        df[entry["actual_col"]] = df[source_col].shift(-entry["horizon"])
        df[entry["model_col"]] = (df[entry["actual_col"]] / price_base) - 1

    drop_columns = [
        "return", "sma_5", "sma_10", "sma_20", "sma_50",
        "sma_diff", "sma_20_gap", "sma_50_gap",
        "rsi_14", "ret_5d", "vol_5d", "vol_10d",
        "lag_ret_1", "lag_ret_2", "zscore_20"
    ]
    df = df.dropna(subset=drop_columns)

    return df


def discover_data_files(base_dir):
    """Return all matching data files in the directory, skipping temp (~$) files."""
    files = []
    for pattern in DATA_PATTERNS:
        files.extend(base_dir.glob(pattern))
    return sorted(
        f for f in files
        if f.is_file()
        and not f.name.startswith("~$")
        and f.name not in EXCLUDED_FILENAMES
    )


def slugify_label(text):
    """Return a filesystem-friendly label for column prefixes."""
    label = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return label or "source"


def unique_preserve(seq):
    """Return a list with duplicates removed while preserving order."""
    seen = set()
    ordered = []
    for item in seq:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def build_feature_block(df_feat, prefix, include_target=False):
    """Return a dataframe with prefixed feature columns for merging."""
    required_cols = [DATE_COL] + BASE_FEATURE_COLUMNS
    missing = [col for col in required_cols if col not in df_feat.columns]
    if missing:
        raise KeyError(f"{prefix}: missing required feature columns: {missing}")

    block = df_feat[required_cols].copy()
    rename_map = {col: f"{prefix}__{col}" for col in BASE_FEATURE_COLUMNS}
    block.rename(columns=rename_map, inplace=True)

    target_cols = []
    if include_target:
        block["primary_price"] = df_feat[PRICE_COL].copy()
        block["next_date"] = df_feat["next_date"].copy()
        for model_col in TARGET_COLUMN_NAMES:
            if model_col in df_feat.columns:
                block[model_col] = df_feat[model_col].copy()
                target_cols.append(model_col)
                actual_col = TARGET_ACTUAL_MAP.get(model_col)
                if actual_col and actual_col in df_feat.columns:
                    block[actual_col] = df_feat[actual_col].copy()

    return block, list(rename_map.values()), target_cols


def add_cross_asset_features(df, feature_cols, records):
    """Augment combined dataframe with cross-asset spread/ratio features."""
    new_cols = []
    if len(records) < 2:
        return new_cols

    price_cols = {
        entry["prefix"]: f"{entry['prefix']}__{PRICE_COL}"
        for entry in records
        if f"{entry['prefix']}__{PRICE_COL}" in df.columns
    }
    ret_cols = {
        entry["prefix"]: f"{entry['prefix']}__ret_5d"
        for entry in records
        if f"{entry['prefix']}__ret_5d" in df.columns
    }

    for (prefix_a, col_a), (prefix_b, col_b) in combinations(price_cols.items(), 2):
        spread_col = f"spread__{prefix_a}__{prefix_b}"
        ratio_col = f"ratio__{prefix_a}__{prefix_b}"
        df[spread_col] = df[col_a] - df[col_b]
        denom = df[col_b].replace(0, np.nan)
        df[ratio_col] = df[col_a] / denom
        new_cols.extend([spread_col, ratio_col])

    for (prefix_a, col_a), (prefix_b, col_b) in combinations(ret_cols.items(), 2):
        diff_col = f"ret_spread__{prefix_a}__{prefix_b}"
        df[diff_col] = df[col_a] - df[col_b]
        new_cols.append(diff_col)

    if new_cols:
        df[new_cols] = df[new_cols].replace([np.inf, -np.inf], np.nan)
        feature_cols.extend(new_cols)
    return new_cols


def combine_feature_sets(records, primary_filename, econ_features=None):
    """Merge feature sets from multiple datasets into a single training frame."""
    if not records:
        return None, [], {}, None

    entry_map = {rec["path"].name: rec for rec in records}
    primary_entry = entry_map.get(primary_filename)
    if primary_entry is None:
        primary_entry = records[0]
        if primary_filename:
            print(f"Primary dataset '{primary_filename}' not found; using '{primary_entry['path'].name}' as target.")

    primary_block, feature_cols, target_cols = build_feature_block(
        primary_entry["df"],
        primary_entry["prefix"],
        include_target=True
    )
    if not target_cols:
        raise ValueError("Primary dataset does not contain next-day target columns.")
    combined = primary_block

    for entry in records:
        if entry["path"] == primary_entry["path"]:
            continue
        block, cols, _ = build_feature_block(
            entry["df"],
            entry["prefix"],
            include_target=False
        )
        combined = combined.merge(block, on=DATE_COL, how="inner")
        feature_cols.extend(cols)

    feature_cols = unique_preserve(feature_cols)
    combined.sort_values(DATE_COL, inplace=True)
    combined.reset_index(drop=True, inplace=True)

    add_cross_asset_features(combined, feature_cols, records)
    feature_cols = unique_preserve(feature_cols)
    combined.sort_values(DATE_COL, inplace=True)
    combined.reset_index(drop=True, inplace=True)

    if econ_features is not None and not econ_features.empty:
        econ_df = econ_features.copy()
        if DATE_COL in combined.columns:
            combined[DATE_COL] = pd.to_datetime(combined[DATE_COL], errors="coerce")
        if DATE_COL in econ_df.columns:
            econ_df[DATE_COL] = pd.to_datetime(econ_df[DATE_COL], errors="coerce")
        econ_cols = [col for col in econ_df.columns if col != DATE_COL]
        combined = combined.merge(econ_df, on=DATE_COL, how="left")
        for col in econ_cols:
            feature_cols.append(col)
        if econ_cols:
            combined[econ_cols] = combined[econ_cols].fillna(0)

    price_anchor_col = "primary_price"
    target_actual_map = {}
    target_actual_cols = []
    for col in target_cols:
        actual_col = TARGET_ACTUAL_MAP.get(col)
        if actual_col and actual_col in combined.columns:
            target_actual_map[col] = actual_col
            if actual_col not in target_actual_cols:
                target_actual_cols.append(actual_col)

    # Row used to forecast upcoming sessions (latest available feature row).
    prediction_row = None
    latest_row = combined.sort_values(DATE_COL).tail(1)
    if not latest_row.empty:
        if latest_row[feature_cols].isna().any(axis=1).iloc[0]:
            feature_complete = combined.dropna(subset=feature_cols)
            if not feature_complete.empty:
                prediction_row = feature_complete.sort_values(DATE_COL).tail(1)
        else:
            prediction_row = latest_row
    if prediction_row is not None:
        prediction_row = prediction_row.copy()

    required_cols = feature_cols + target_cols
    required_cols.extend(target_actual_cols)
    if price_anchor_col in combined.columns:
        required_cols.append(price_anchor_col)
    train_df = combined.dropna(subset=required_cols).copy()
    train_df.sort_values(DATE_COL, inplace=True)
    train_df.reset_index(drop=True, inplace=True)

    if train_df.empty:
        return None, [], {}, prediction_row

    primary_macro_col = f"{primary_entry['prefix']}__{MACRO_FLAG_COL}"
    if primary_macro_col not in train_df.columns:
        primary_macro_col = None

    ordered_entries = [TARGET_ENTRY_LOOKUP[col] for col in target_cols if col in TARGET_ENTRY_LOOKUP]
    metadata = {
        "primary_label": primary_entry["path"].name,
        "primary_prefix": primary_entry["prefix"],
        "primary_price_col": price_anchor_col,
        "primary_macro_col": primary_macro_col,
        "target_columns": target_cols,
        "target_actual_columns": target_actual_cols,
        "target_actual_map": target_actual_map,
        "target_display": {col: TARGET_DISPLAY_MAP.get(col, col) for col in target_cols},
        "target_actual_display": {col: TARGET_ACTUAL_DISPLAY_MAP.get(col, col) for col in target_actual_cols},
        "target_entries": ordered_entries,
        "forecast_horizons": FORECAST_HORIZONS,
        "forecast_metrics": FORECAST_METRICS,
        "next_date_col": "next_date"
    }

    prediction_date = None
    if prediction_row is not None and not prediction_row.empty:
        if "next_date" in prediction_row.columns:
            prediction_date = prediction_row["next_date"].iloc[0]
        if pd.isna(prediction_date):
            base_date = prediction_row[DATE_COL].iloc[0]
            prediction_date = base_date + BDay(1) if pd.notna(base_date) else None
    metadata["prediction_date"] = prediction_date

    return train_df, feature_cols, metadata, prediction_row


def detect_csv_options(path):
    """
    Detect delimiter/decimal settings for messy CSV exports (Investing.com etc.).
    Falls back to sensible defaults if sniffing fails.
    """
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            sample = fh.read(CSV_SAMPLE_BYTES)
    except UnicodeDecodeError:
        with path.open("r", encoding="latin-1", errors="ignore") as fh:
            sample = fh.read(CSV_SAMPLE_BYTES)

    if not sample:
        sample = ""

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=CSV_SNIFF_DELIMITERS)
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = CSV_DEFAULT_KWARGS["sep"]

    comma_decimal = len(re.findall(r"\d,\d", sample))
    dot_decimal = len(re.findall(r"\d\.\d", sample))

    decimal = CSV_DEFAULT_KWARGS["decimal"]
    if delimiter == ";" and comma_decimal > dot_decimal:
        decimal = ","

    options = CSV_DEFAULT_KWARGS.copy()
    options.update({"sep": delimiter, "decimal": decimal})
    return options


def load_dataframe(path):
    """Load CSV or Excel file based on its suffix."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        csv_kwargs = detect_csv_options(path)
        return pd.read_csv(path, **csv_kwargs)
    return pd.read_excel(path, sheet_name=SHEET_NAME)


def normalize_columns(df):
    """
    Rename known alias column names into the canonical names used downstream.
    Raises if required columns are still missing.
    """
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    rename_map = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                rename_map[alias] = canonical
                break
    df = df.rename(columns=rename_map)

    missing = [col for col in (DATE_COL, PRICE_COL) if col not in df.columns]
    if missing:
        raise KeyError(f"Required columns missing after alias mapping: {missing}. Available columns: {list(df.columns)}")

    return df


def prepare_dataframe(path):
    """Load, normalise, and ensure required columns exist."""
    df = load_dataframe(path)
    df = normalize_columns(df)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df[PRICE_COL] = clean_numeric_series(df[PRICE_COL])
    for col in (OPEN_COL, HIGH_COL, LOW_COL):
        if col in df.columns:
            df[col] = clean_numeric_series(df[col])
    if MACRO_FLAG_COL in df.columns:
        df[MACRO_FLAG_COL] = clean_numeric_series(df[MACRO_FLAG_COL]).fillna(0)
    else:
        df[MACRO_FLAG_COL] = 0

    df = df.dropna(subset=[DATE_COL, PRICE_COL])
    return df


def load_economic_calendar_features(path):
    """Return aggregated economic surprise features indexed by date."""
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty or "event_date" not in df.columns:
        return None

    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")
    df = df.dropna(subset=["event_date"])
    # Focus on USD events (plus holidays)
    if "currency" in df.columns:
        df["currency"] = df["currency"].fillna("").str.upper()
        currency_mask = df["currency"].isin({"USD", "US", ""})
    else:
        currency_mask = True
    if "is_holiday" in df.columns:
        holiday_mask = df["is_holiday"] == 1
    else:
        holiday_mask = False
    df = df[currency_mask | holiday_mask]

    for column in ("surprise", "surprise_pct"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        else:
            df[column] = np.nan

    if "event_name" not in df.columns:
        df["event_name"] = ""
    if "is_holiday" not in df.columns:
        df["is_holiday"] = 0

    grouped = df.groupby("event_date").agg(
        econ_event_count=("event_name", "count"),
        econ_holiday_flag=("is_holiday", "max"),
        econ_surprise_sum=("surprise", "sum"),
        econ_surprise_abs_sum=("surprise", lambda s: s.abs().sum()),
        econ_surprise_pct_sum=("surprise_pct", "sum"),
        econ_surprise_pct_abs_sum=("surprise_pct", lambda s: s.abs().sum())
    )
    grouped = grouped.fillna(0)
    grouped.reset_index(inplace=True)
    grouped.rename(columns={"event_date": DATE_COL}, inplace=True)
    return grouped


def walk_forward_mae(X, y, params, window=TRAIN_WINDOW, val_window=VALIDATION_WINDOW):
    n = len(y)
    if n < window + val_window + 1:
        return None
    scores = []
    start = window
    while start + val_window <= n:
        train_start = max(0, start - window)
        train_end = start
        X_train = X[train_start:train_end]
        y_train = y[train_start:train_end]
        X_val = X[train_end:train_end + val_window]
        y_val = y[train_end:train_end + val_window]
        if len(X_train) < 2 or len(np.unique(y_train)) < 2:
            start += val_window
            continue
        model = HistGradientBoostingRegressor(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        scores.append(mean_absolute_error(y_val, preds))
        start += val_window
    return float(np.mean(scores)) if scores else None


def select_hist_params(X, y, top_n=TOP_PARAM_COUNT):
    scored = []
    for params in HIST_PARAM_GRID:
        score = walk_forward_mae(X, y, params)
        if score is None:
            continue
        scored.append((score, params))
    if not scored:
        return [HIST_PARAM_GRID[0]]
    scored.sort(key=lambda item: item[0])
    return [params for _, params in scored[:max(1, top_n)]]


def fit_ridge_model(X_train, y_train):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_scaled, y_train)
    return ridge, scaler


def ensemble_predict(hist_models, ridge_model, scaler, X):
    w_hist, w_ridge = ENSEMBLE_WEIGHTS
    hist_preds = np.mean([model.predict(X) for model in hist_models], axis=0)
    ridge_pred = ridge_model.predict(scaler.transform(X))
    return w_hist * hist_preds + w_ridge * ridge_pred


def run_regression_analysis(dataset_label, df_feat, feature_cols, metadata, prediction_row):
    print("\n" + "=" * 70)
    print(f"Combined dataset (target: {dataset_label})")
    print("=" * 70)

    if df_feat.empty:
        print("No usable rows after merging feature sets.")
        return

    target_cols = metadata.get("target_columns", [])
    if not target_cols:
        print("No regression targets available (expected next-day OHLC columns).")
        return
    target_display = metadata.get("target_display", {})
    target_actual_display = metadata.get("target_actual_display", {})
    target_entries = metadata.get("target_entries") or [
        TARGET_ENTRY_LOOKUP[col] for col in target_cols if col in TARGET_ENTRY_LOOKUP
    ]
    forecast_horizons = metadata.get("forecast_horizons", FORECAST_HORIZONS)
    forecast_metrics = metadata.get("forecast_metrics", FORECAST_METRICS)
    target_actual_map = metadata.get("target_actual_map", {})
    target_actual_display = metadata.get("target_actual_display", {})
    price_col = metadata.get("primary_price_col", "primary_price")
    if price_col not in df_feat.columns:
        price_col = "primary_price"
    next_date_col = metadata.get("next_date_col", DATE_COL)
    macro_col = metadata.get("primary_macro_col")

    ordered_actual_cols = []
    for col in target_cols:
        actual_col = target_actual_map.get(col, col)
        ordered_actual_cols.append(actual_col)
    missing_actual = [col for col in ordered_actual_cols if col not in df_feat.columns]
    if missing_actual:
        print(f"Missing actual columns in combined dataframe: {missing_actual}")
        return

    n = len(df_feat)
    if n < MIN_ROWS_REQUIRED:
        print(f"Warning: only {n} usable rows after feature engineering. "
              "Proceeding with minimal train/test split; interpret metrics cautiously.")

    train_size = max(int(n * 0.7), 1)
    if train_size >= n:
        train_size = n - 1
    if train_size <= 0:
        print("Insufficient observations to train the model (need at least 2 rows).")
        return

    X = df_feat[feature_cols].values
    X_train_full, X_test = X[:train_size], X[train_size:]
    test_section = df_feat.iloc[train_size:].copy()
    base_values = test_section[price_col].values if not test_section.empty else np.array([])
    train_window = min(TRAIN_WINDOW, len(X_train_full))
    if train_window <= 0:
        train_window = len(X_train_full)
    prediction_features = (
        prediction_row[feature_cols].values if prediction_row is not None and not prediction_row.empty else None
    )

    metric_rows = []
    preview_predictions = {}
    importance_vectors = []
    future_predictions_rel = {}

    for entry in target_entries:
        model_col = entry["model_col"]
        actual_col = entry["actual_col"]
        label = target_display.get(model_col, target_actual_display.get(actual_col, actual_col))
        y_all = df_feat[model_col].values
        y_train_full = y_all[:train_size]

        if len(y_train_full) < 5 or np.allclose(y_train_full, y_train_full[0]):
            continue

        param_list = select_hist_params(X_train_full, y_train_full)
        X_recent = X_train_full[-train_window:]
        y_recent = y_train_full[-train_window:]
        if len(X_recent) < 2:
            continue

        hist_models = []
        for params in param_list:
            hist_model = HistGradientBoostingRegressor(**params)
            hist_model.fit(X_recent, y_recent)
            hist_models.append(hist_model)

        if not hist_models:
            continue

        ridge_model, ridge_scaler = fit_ridge_model(X_recent, y_recent)

        if X_test.size > 0 and base_values.size == len(X_test):
            y_pred_rel = ensemble_predict(hist_models, ridge_model, ridge_scaler, X_test)
            y_pred_abs = base_values * (1 + y_pred_rel)
            preview_predictions[actual_col] = y_pred_abs

            actual_values = test_section[actual_col].values
            mae = mean_absolute_error(actual_values, y_pred_abs)
            rmse = mean_squared_error(actual_values, y_pred_abs) ** 0.5
            with np.errstate(divide="ignore", invalid="ignore"):
                pct_err = np.abs((actual_values - y_pred_abs) / actual_values)
                pct_err = pct_err[np.isfinite(pct_err)]
            mape = pct_err.mean() * 100 if pct_err.size else np.nan

            metric_rows.append({
                "Target": label,
                "MAE": mae,
                "RMSE": rmse,
                "MAPE (%)": mape
            })

        for hist_model in hist_models:
            if hasattr(hist_model, "feature_importances_"):
                importance_vectors.append(hist_model.feature_importances_)

        if prediction_features is not None and prediction_features.size:
            future_rel = ensemble_predict(hist_models, ridge_model, ridge_scaler, prediction_features)[0]
            future_predictions_rel[model_col] = future_rel

    metrics_df = pd.DataFrame(metric_rows)
    for col in ("MAE", "RMSE"):
        metrics_df[col] = metrics_df[col].map(lambda val: f"{val:,.2f}")
    metrics_df["MAPE (%)"] = metrics_df["MAPE (%)"].map(
        lambda val: f"{val:,.2f}" if pd.notna(val) else "n/a"
    )
    print("\nTest-set regression metrics:")
    print(metrics_df.to_string(index=False))

    if importance_vectors:
        mean_importances = np.mean(importance_vectors, axis=0)
        ranked = sorted(
            zip(feature_cols, mean_importances),
            key=lambda item: item[1],
            reverse=True
        )
        print("\nFeature importance (higher = more influence):")
        for name, value in ranked[:25]:
            print(f"{name:40s}: {value:.4f}")

    test_preview = test_section.copy()
    for actual_col, values in preview_predictions.items():
        column_name = f"pred_{actual_col}"
        test_preview[column_name] = values

    preview_columns = [DATE_COL, next_date_col, price_col]
    if macro_col and macro_col in test_preview.columns:
        preview_columns.append(macro_col)
    preview_columns.extend(ordered_actual_cols)
    preview_columns.extend([f"pred_{col}" for col in ordered_actual_cols])

    preview_cols = test_preview[preview_columns].tail(5).copy()
    preview_cols[DATE_COL] = preview_cols[DATE_COL].dt.strftime("%Y-%m-%d")
    if next_date_col in preview_cols.columns:
        preview_cols[next_date_col] = preview_cols[next_date_col].dt.strftime("%Y-%m-%d")
    rename_map = {
        DATE_COL: "Feature Date",
        next_date_col: "Target Date",
        price_col: "Last Close"
    }
    if macro_col and macro_col in preview_cols.columns:
        rename_map[macro_col] = "Macro flag"
    preview_cols = preview_cols.rename(columns=rename_map)
    for idx, actual_col in enumerate(ordered_actual_cols):
        label = target_display.get(
            target_cols[idx],
            target_actual_display.get(actual_col, actual_col)
        )
        pred_label = f"Pred {label}"
        preview_cols.rename(columns={
            actual_col: label,
            f"pred_{actual_col}": pred_label
        }, inplace=True)

    def _format_value(val):
        if pd.isna(val):
            return "n/a"
        if isinstance(val, str):
            return val
        return f"{val:,.2f}"

    for column in preview_cols.columns:
        if column in ("Feature Date", "Target Date"):
            continue
        preview_cols[column] = preview_cols[column].map(_format_value)

    print("\nRecent predictions vs actuals (test split):")
    print(preview_cols.to_string(index=False))

    if prediction_row is not None and not prediction_row.empty:
        base_future = prediction_row[price_col].iloc[0] if price_col in prediction_row.columns else np.nan
        if pd.isna(base_future) and PRICE_COL in prediction_row.columns:
            base_future = prediction_row[PRICE_COL].iloc[0]
        prediction_date = metadata.get("prediction_date")
        if pd.isna(prediction_date) or prediction_date is None:
            base_date = prediction_row[DATE_COL].iloc[0]
            prediction_date = base_date + BDay(1) if pd.notna(base_date) else None

        if pd.isna(base_future):
            print("\nForecast for next sessions unavailable (base price missing).")
        else:
            per_horizon = {h: {} for h in forecast_horizons}
            for entry in target_entries:
                rel_value = future_predictions_rel.get(entry["model_col"])
                if rel_value is None:
                    continue
                value = base_future * (1 + rel_value)
                per_horizon.setdefault(entry["horizon"], {})[entry["base_label"]] = value

            print(f"\nForecast for next {len(forecast_horizons)} sessions:")
            for horizon in forecast_horizons:
                horizon_date = None
                if prediction_date is not None:
                    horizon_date = prediction_date + BDay(horizon - 1)
                date_str = horizon_date.strftime("%Y-%m-%d") if horizon_date is not None else "n/a"
                print(f" Day {horizon} ({date_str}):")
                for _, _, base_label in forecast_metrics:
                    val = per_horizon.get(horizon, {}).get(base_label)
                    display_val = "n/a" if val is None or pd.isna(val) else f"{val:,.2f}"
                    print(f"    {base_label:>10}: {display_val}")
    else:
        print("\nForecast for next sessions unavailable (missing feature row).")


def main():
    script_dir = Path(__file__).resolve().parent
    data_files = discover_data_files(script_dir)
    econ_features = load_economic_calendar_features(script_dir / ECON_CALENDAR_CLEAN)

    if not data_files:
        print("No Excel/CSV files found next to this script.")
        return

    prepared_records = []
    for data_path in data_files:
        try:
            df = prepare_dataframe(data_path)
            df_feat = build_features(df)
            if df_feat.empty:
                print(f"{data_path.name}: skipped (no usable rows after feature engineering).")
                continue

            prefix = slugify_label(data_path.stem)
            print(f"{data_path.name}: ready with {len(df_feat)} rows (prefix '{prefix}').")
            prepared_records.append({
                "path": data_path,
                "df": df_feat,
                "prefix": prefix
            })
        except Exception as exc:
            print(f"Analysis failed for {data_path.name}: {exc}")

    if not prepared_records:
        print("No datasets produced usable rows. Aborting.")
        return

    combined_df, feature_cols, metadata, prediction_row = combine_feature_sets(
        prepared_records,
        PRIMARY_TARGET_FILENAME,
        econ_features=econ_features
    )
    if combined_df is None or not feature_cols:
        print("Unable to build a combined dataset (check overlapping dates or feature columns).")
        return

    print(f"\nMerged {len(feature_cols)} engineered features from {len(prepared_records)} files.")
    run_regression_analysis(
        metadata.get("primary_label", "primary dataset"),
        combined_df,
        feature_cols,
        metadata,
        prediction_row
    )


if __name__ == "__main__":
    main()
