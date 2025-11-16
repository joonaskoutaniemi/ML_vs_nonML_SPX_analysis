"""
Run both forecasting approaches (ML-based and pure technical analysis) and
compare their outputs to the latest known actual S&P 500 OHLC values.

The script executes:
  1. .venv/MLL_laskenta        -> machine-learning ensemble forecast
  2. .venv/TA_forecast.py      -> rule-based technical analysis forecast

After running each script, it parses the forecasted Next Open/High/Low/Close
values, compares them to the provided actuals, and prints a compact summary.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


FORECAST_KEYS = ("Next Open", "Next High", "Next Low", "Next Close")
ACTUAL_SERIES = [
    ("2025-11-10", {
        "Next Open": 6785.36,
        "Next High": 6841.32,
        "Next Low": 6770.56,
        "Next Close": 6832.43
    }),
    ("2025-11-11", {
        "Next Open": 6815.64,
        "Next High": 6855.13,
        "Next Low": 6806.87,
        "Next Close": 6846.61
    }),
    ("2025-11-12", {
        "Next Open": 6867.77,
        "Next High": 6869.91,
        "Next Low": 6829.62,
        "Next Close": 6850.92
    })
]


def run_script(script_path: Path) -> Tuple[str, str]:
    """Execute a Python script and capture stdout/stderr as text."""
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=script_path.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{script_path.name} exited with code {proc.returncode}:\n{proc.stderr}"
        )
    return proc.stdout, proc.stderr


def parse_forecast(output: str) -> List[Dict[str, float]]:
    """Extract multi-day forecasted OHLC values from script stdout."""
    forecasts: List[Dict[str, float]] = []
    block_pattern = re.compile(
        r"(Day\s+\d+\s*\(.*?\):)(.*?)(?=\n\s*Day\s+\d+\s*\(|\Z)",
        flags=re.S
    )
    for block in block_pattern.finditer(output):
        body = block.group(2)
        day_values = {}
        for key in FORECAST_KEYS:
            match = re.search(rf"{re.escape(key)}:\s*([-0-9.,]+)", body)
            if match:
                token = match.group(1).replace(",", "")
                try:
                    day_values[key] = float(token)
                except ValueError:
                    pass
        if day_values:
            forecasts.append(day_values)
    if not forecasts:
        raise ValueError("Unable to parse any forecast day blocks.")
    return forecasts


def format_diff(predicted: float, actual: float) -> str:
    delta = predicted - actual
    return f"{predicted:>10.2f} | {actual:>10.2f} | {delta:>+9.2f}"


def relative_error(predicted: float, actual: float) -> float:
    if actual == 0:
        return float("inf")
    return abs(predicted - actual) / abs(actual)


def compute_accuracy(forecast: Dict[str, float], actuals: Dict[str, float]) -> float:
    errors = []
    for key in FORECAST_KEYS:
        errors.append(relative_error(forecast[key], actuals[key]))
    mean_error = sum(errors) / len(errors)
    accuracy = max(0.0, 1 - mean_error)
    return accuracy


def print_comparison(label: str, forecasts: List[Dict[str, float]]) -> None:
    print(f"\n{label}")
    print("-" * len(label))
    accuracy_values = []
    for idx, (date_label, actuals) in enumerate(ACTUAL_SERIES, start=1):
        if idx > len(forecasts):
            break
        forecast = forecasts[idx - 1]
        print(f" Day {idx} ({date_label})")
        print(" Metric     | Predicted  |   Actual   |   Diff")
        print("------------+------------+------------+-----------")
        for key in FORECAST_KEYS:
            print(f" {key:<10}| {format_diff(forecast[key], actuals[key])}")
        acc = compute_accuracy(forecast, actuals)
        accuracy_values.append(acc)
        print(f" Overall accuracy: {acc * 100:.2f}%\n")

    if accuracy_values:
        avg_acc = sum(accuracy_values) / len(accuracy_values)
        print(f"Average accuracy across {len(accuracy_values)} day(s): {avg_acc * 100:.2f}%")


def main():
    base_dir = Path(__file__).resolve().parent
    ml_script = base_dir / "ML_forecast.py"
    ta_script = base_dir / "TA_forecast.py"

    ml_output, _ = run_script(ml_script)
    ta_output, _ = run_script(ta_script)

    ml_forecast = parse_forecast(ml_output)
    ta_forecast = parse_forecast(ta_output)

    print("\nComparison against actual S&P 500 values")
    print("=" * 45)
    for date_label, values in ACTUAL_SERIES:
        print(f" {date_label}:")
        for key, value in values.items():
            print(f"    {key:<10}: {value:,.2f}")

    print_comparison("Machine-learning forecast", ml_forecast)
    print_comparison("Technical analysis forecast", ta_forecast)


if __name__ == "__main__":
    main()
