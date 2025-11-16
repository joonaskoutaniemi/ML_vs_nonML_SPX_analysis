"""
Rule-based technical analysis forecast for next-day S&P 500 OHLC values.

This script intentionally avoids any machine-learning components. It relies on
classic momentum/volatility indicators computed solely from the cash index
file `S&P 500 Historical Data.csv`, then applies transparent heuristics to
project the next session's open/high/low/close.

Run with:
    python TA_forecast.py
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay


DATE_COL = "Date"
CLOSE_COL = "Close"
OPEN_COL = "Open"
HIGH_COL = "High"
LOW_COL = "Low"
VOL_COL = "Vol."

COLUMN_ALIASES = {
    DATE_COL: ["Date", "date", "Trade Date", "Date/Time"],
    CLOSE_COL: [
        "Close", "Close/Last", "Last", "Adj Close",
        "Price", "Settle", "Close Price"
    ],
    OPEN_COL: ["Open", "Open Price"],
    HIGH_COL: ["High"],
    LOW_COL: ["Low"],
    VOL_COL: ["Vol.", "Volume"]
}

CSV_SAMPLE_BYTES = 4096
CSV_SNIFF_DELIMITERS = [",", ";", "|", "\t"]
CSV_DEFAULT_KWARGS = {
    "sep": ",",
    "decimal": ".",
    "engine": "python",
    "encoding": "utf-8-sig"
}
FORECAST_HORIZONS = (1, 2, 3)
FORECAST_KEYS = ("Next Open", "Next High", "Next Low", "Next Close")


@dataclass
class MarketData:
    name: str
    frame: pd.DataFrame

    @property
    def last_row(self) -> pd.Series:
        return self.frame.iloc[-1]


def clean_numeric(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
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


def clean_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return series.map(clean_numeric)


def detect_csv_options(path: Path) -> Dict[str, object]:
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


def load_csv(path: Path) -> pd.DataFrame:
    opts = detect_csv_options(path)
    return pd.read_csv(path, **opts)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    rename_map = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                rename_map[alias] = canonical
                break
    df = df.rename(columns=rename_map)
    missing = [DATE_COL, CLOSE_COL]
    if any(col not in df.columns for col in missing):
        raise KeyError(
            f"Missing required columns in {missing}. "
            f"Available columns: {list(df.columns)}"
        )
    for column in (CLOSE_COL, OPEN_COL, HIGH_COL, LOW_COL, VOL_COL):
        if column in df.columns:
            df[column] = clean_series(df[column])
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL, CLOSE_COL])
    df.sort_values(DATE_COL, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def prepare_market(path: Path) -> MarketData:
    df = load_csv(path)
    df = normalize_columns(df)
    return MarketData(name=path.name, frame=df)


def average_true_range(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df[HIGH_COL]
    low = df[LOW_COL]
    close = df[CLOSE_COL]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr


def simple_momentum(series: pd.Series, window: int) -> float:
    if len(series) < window:
        return 0.0
    return (series.iloc[-1] / series.iloc[-window]) - 1.0


def rolling_return(series: pd.Series, window: int) -> float:
    if len(series) < window + 1:
        return 0.0
    window_returns = series.pct_change().dropna()
    if window_returns.empty:
        return 0.0
    return window_returns.tail(window).mean()


def locate_cash_file(files):
    target_name = "s&p 500 historical data.csv"
    for path in files:
        if path.name.lower() == target_name:
            return path
    for path in files:
        name = path.name.lower()
        if "historical" in name and "future" not in name and "vix" not in name:
            return path
    raise FileNotFoundError(
        "S&P 500 Historical Data CSV not found next to this script."
    )


def load_cash_market() -> MarketData:
    script_dir = Path(__file__).resolve().parent
    files = list(script_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError("No CSV files found next to this script.")
    cash_path = locate_cash_file(files)
    return prepare_market(cash_path)


def forecast_next_days(market: MarketData, horizons: Iterable[int] = FORECAST_HORIZONS) -> List[Dict[str, float]]:
    df_ext = market.frame[[DATE_COL, OPEN_COL, HIGH_COL, LOW_COL, CLOSE_COL]].copy()
    predictions: List[Dict[str, float]] = []
    current_date = market.last_row[DATE_COL] if DATE_COL in df_ext.columns else None
    last_close = market.last_row[CLOSE_COL]

    max_horizon = max(horizons)
    for step in range(1, max_horizon + 1):
        returns = df_ext[CLOSE_COL].pct_change().dropna()
        ret_5 = returns.tail(5).mean() if len(returns) >= 1 else 0.0
        ret_10 = returns.tail(10).mean() if len(returns) >= 1 else 0.0
        trend_20 = simple_momentum(df_ext[CLOSE_COL], 20)
        last_return = returns.iloc[-1] if not returns.empty else 0.0

        predicted_close = last_close * (1 + 0.55 * ret_5 + 0.3 * ret_10 + 0.15 * trend_20)
        predicted_open = last_close * (1 + 0.4 * ret_5 + 0.3 * last_return)

        atr_series = average_true_range(df_ext, period=14)
        atr = atr_series.iloc[-1] if not atr_series.dropna().empty else 0.01 * last_close
        high_buffer = 0.5 * atr
        low_buffer = 0.5 * atr
        predicted_high = max(predicted_close, predicted_open, last_close) + high_buffer
        predicted_low = min(predicted_close, predicted_open, last_close) - low_buffer

        next_date = current_date + BDay(1) if current_date is not None else None
        result = {
            "horizon": step,
            "date": next_date.date() if next_date is not None else None,
            "Next Open": predicted_open,
            "Next High": predicted_high,
            "Next Low": predicted_low,
            "Next Close": predicted_close
        }
        if step in horizons:
            predictions.append(result)

        # Append the predicted row to extend indicators for subsequent steps.
        next_index = len(df_ext)
        df_ext.loc[next_index, DATE_COL] = next_date
        df_ext.loc[next_index, OPEN_COL] = predicted_open
        df_ext.loc[next_index, HIGH_COL] = predicted_high
        df_ext.loc[next_index, LOW_COL] = predicted_low
        df_ext.loc[next_index, CLOSE_COL] = predicted_close

        current_date = next_date
        last_close = predicted_close

    return predictions


def print_summary(market: MarketData, forecasts: List[Dict[str, float]]) -> None:
    last_row = market.last_row

    def fmt(val):
        return "n/a" if pd.isna(val) else f"{val:,.2f}"

    print("\n" + "=" * 70)
    print("Technical-analysis forecast (no ML)")
    print("=" * 70)
    print(f"Most recent session ({last_row[DATE_COL].date()}):")
    print(
        f"  Close: {fmt(last_row[CLOSE_COL])} | "
        f"High: {fmt(last_row.get(HIGH_COL, np.nan))} | "
        f"Low: {fmt(last_row.get(LOW_COL, np.nan))}"
    )
    print(f"\nData source: {market.name}")

    print(f"\nForecast for next {len(forecasts)} trading days:")
    for item in forecasts:
        date_str = item["date"].strftime("%Y-%m-%d") if item["date"] else "n/a"
        print(f"\n Day {item['horizon']} ({date_str}):")
        for key in FORECAST_KEYS:
            print(f"    {key:>10}: {item[key]:,.2f}")


def main():
    market = load_cash_market()
    forecasts = forecast_next_days(market)
    print_summary(market, forecasts)


if __name__ == "__main__":
    main()
