"""PulseVision: explore fitness-tracker logs and predict sleep duration.

This project is educational. It does not diagnose health conditions, and its
predictions are estimates, not medical advice or an official Fitbit sleep score.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save charts even on computers without a display.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


ACTIVITY_COLUMNS = {"Id", "ActivityDate", "TotalSteps", "Calories"}
SLEEP_COLUMNS = {"Id", "SleepDay", "TotalMinutesAsleep"}
MODEL_FEATURES = ["TotalSteps", "Calories"]
MODEL_TARGET = "TotalMinutesAsleep"


def load_health_data(file_path):
    """Read a tracker CSV file into a Pandas DataFrame."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"CSV file not found: {file_path}")
    return pd.read_csv(file_path)


def _check_columns(df, required, filename_description):
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"{filename_description} is missing required columns: {', '.join(missing)}"
        )


def _clean_numeric_column(df, column):
    """Convert invalid/non-numeric or negative sensor readings to missing."""
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df[column] = df[column].mask(df[column] < 0)


def clean_and_format_data(activity_df, sleep_df):
    """Normalize dates, handle invalid measurements, and join daily records.

    Missing measurements remain NaN (not zero). Repeated sleep sessions on the
    same day are combined, and duplicate activity-days are de-duplicated.
    """
    if activity_df.empty or sleep_df.empty:
        return pd.DataFrame()

    activity = activity_df.copy()
    sleep = sleep_df.copy()
    activity.columns = activity.columns.str.strip()
    sleep.columns = sleep.columns.str.strip()
    _check_columns(activity, ACTIVITY_COLUMNS, "Activity CSV")
    _check_columns(sleep, SLEEP_COLUMNS, "Sleep CSV")

    for frame in (activity, sleep):
        frame["Id"] = frame["Id"].astype("string").str.strip()
        frame.loc[frame["Id"] == "", "Id"] = pd.NA

    # pandas >= 2.0 can parse both '4/12/2016 12:00:00 AM' and '2026-04-12'.
    activity["ActivityDate"] = pd.to_datetime(
        activity["ActivityDate"], format="mixed", errors="coerce"
    ).dt.normalize()
    sleep["SleepDay"] = pd.to_datetime(
        sleep["SleepDay"], format="mixed", errors="coerce"
    ).dt.normalize()

    activity = activity.dropna(subset=["Id", "ActivityDate"])
    sleep = sleep.dropna(subset=["Id", "SleepDay"])

    for col in ("TotalSteps", "Calories"):
        _clean_numeric_column(activity, col)
    _clean_numeric_column(sleep, "TotalMinutesAsleep")
    if "StressScore" in activity.columns:
        _clean_numeric_column(activity, "StressScore")

    activity = activity.drop_duplicates(subset=["Id", "ActivityDate"], keep="last")
    sleep = sleep.drop_duplicates()
    sleep_daily = sleep.groupby(["Id", "SleepDay"], as_index=False)[
        "TotalMinutesAsleep"
    ].sum(min_count=1)

    merged = pd.merge(
        activity,
        sleep_daily,
        left_on=["Id", "ActivityDate"],
        right_on=["Id", "SleepDay"],
        how="inner",
        validate="one_to_one",
    )
    return merged.sort_values(["Id", "ActivityDate"]).reset_index(drop=True)


def calculate_weekly_averages(df):
    """Return average daily steps, sleep minutes and calories per ISO week/user."""
    if df.empty:
        return pd.DataFrame()
    _check_columns(df, ACTIVITY_COLUMNS | {MODEL_TARGET}, "Cleaned data")
    work = df.copy()
    work["ActivityDate"] = pd.to_datetime(work["ActivityDate"], errors="coerce")
    work = work.dropna(subset=["Id", "ActivityDate"])
    if work.empty:
        return pd.DataFrame()

    for col in ("TotalSteps", "TotalMinutesAsleep", "Calories"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    iso = work["ActivityDate"].dt.isocalendar()
    work["ISOYear"] = iso.year.astype(int)
    work["ISOWeek"] = iso.week.astype(int)
    weekly = work.groupby(["Id", "ISOYear", "ISOWeek"], as_index=False).agg(
        TotalSteps=("TotalSteps", "mean"),
        TotalMinutesAsleep=("TotalMinutesAsleep", "mean"),
        Calories=("Calories", "mean"),
        DaysRecorded=("ActivityDate", "nunique"),
    )
    return weekly


def _make_output_dir(output_filename):
    Path(output_filename).parent.mkdir(parents=True, exist_ok=True)


def generate_correlation_charts(df, output_filename="charts/steps_vs_sleep.png"):
    """Save a scatter plot of daily steps against recorded minutes asleep."""
    if df.empty:
        return False
    _check_columns(df, {"TotalSteps", MODEL_TARGET}, "Chart data")
    chart_data = df[["TotalSteps", MODEL_TARGET]].apply(pd.to_numeric, errors="coerce")
    chart_data = chart_data.dropna()
    if chart_data.empty:
        return False

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(chart_data["TotalSteps"], chart_data[MODEL_TARGET], alpha=0.65, color="teal")
    ax.set(title="Daily Steps vs. Minutes Asleep", xlabel="Daily steps", ylabel="Minutes asleep")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    _make_output_dir(output_filename)
    fig.savefig(output_filename, dpi=150)
    plt.close(fig)
    return True


def generate_dashboard(df, output_filename="charts/dashboard.png"):
    """Save a four-panel descriptive dashboard with optional stress readings."""
    if df.empty:
        return False
    _check_columns(df, {"ActivityDate", "TotalSteps", "Calories", MODEL_TARGET}, "Dashboard data")
    work = df.copy()
    work["ActivityDate"] = pd.to_datetime(work["ActivityDate"], errors="coerce")
    for col in ("TotalSteps", "Calories", MODEL_TARGET):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    paired = work[["TotalSteps", MODEL_TARGET]].dropna()
    axes[0, 0].scatter(paired["TotalSteps"], paired[MODEL_TARGET], alpha=0.6, color="teal")
    axes[0, 0].set(title="Steps vs. sleep", xlabel="Daily steps", ylabel="Minutes asleep")

    by_day = work.groupby("ActivityDate")[MODEL_TARGET].mean().dropna().sort_index()
    axes[0, 1].plot(by_day.index, by_day.values, marker="o", markersize=3, color="royalblue")
    axes[0, 1].set(title="Average recorded sleep by day", xlabel="Date", ylabel="Minutes asleep")
    axes[0, 1].tick_params(axis="x", labelrotation=35)

    duration = work[MODEL_TARGET].dropna()
    axes[1, 0].hist(duration, bins=min(12, max(1, len(duration))), color="slateblue", alpha=0.8)
    axes[1, 0].set(title="Sleep duration distribution", xlabel="Minutes asleep", ylabel="Daily records")

    optional_feature = "StressScore" if "StressScore" in work.columns else "Calories"
    optional_label = "Stress reading (device-defined)" if optional_feature == "StressScore" else "Daily calories"
    work[optional_feature] = pd.to_numeric(work[optional_feature], errors="coerce")
    extra = work[[optional_feature, MODEL_TARGET]].dropna()
    axes[1, 1].scatter(extra[optional_feature], extra[MODEL_TARGET], alpha=0.6, color="darkorange")
    axes[1, 1].set(title=f"{optional_feature} vs. sleep", xlabel=optional_label, ylabel="Minutes asleep")

    for ax in axes.flat:
        ax.grid(True, linestyle="--", alpha=0.25)
    fig.suptitle("PulseVision | Descriptive tracker dashboard (not diagnostic)", fontsize=15)
    fig.tight_layout()
    _make_output_dir(output_filename)
    fig.savefig(output_filename, dpi=150)
    plt.close(fig)
    return True


def train_sleep_predictor(df, return_metrics=False):
    """Fit linear regression to predict minutes asleep using steps/calories.

    By default return the fitted model (or None). With return_metrics=True,
    return (model, metrics) where metrics describe the held-out test set.
    """
    if df.empty:
        return (None, {}) if return_metrics else None
    _check_columns(df, set(MODEL_FEATURES + [MODEL_TARGET]), "Training data")

    training_data = df[MODEL_FEATURES + [MODEL_TARGET]].apply(pd.to_numeric, errors="coerce")
    training_data = training_data.dropna()
    training_data = training_data[(training_data >= 0).all(axis=1)]
    if len(training_data) < 5:
        return (None, {}) if return_metrics else None

    X = training_data[MODEL_FEATURES]
    y = training_data[MODEL_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "mae_minutes": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)) if len(X_test) >= 2 else None,
    }
    return (model, metrics) if return_metrics else model


def predict_sleep_score(model, steps, calories):
    """Predict sleep *minutes*, not a commercial 0-100 sleep score.

    The function name is kept for compatibility with the original project.
    """
    if model is None:
        return 0.0
    if not (0 <= steps < float("inf") and 0 <= calories < float("inf")):
        raise ValueError("Steps and calories must be finite, non-negative numbers.")
    inputs = pd.DataFrame([[steps, calories]], columns=MODEL_FEATURES)
    predicted_minutes = float(model.predict(inputs)[0])
    return min(1440.0, max(0.0, predicted_minutes))


def main(argv=None):
    parser = argparse.ArgumentParser(description="PulseVision fitness-tracker analytics")
    parser.add_argument("--activity", default="data/dailyActivity_merged.csv", help="Daily activity CSV path")
    parser.add_argument("--sleep", default="data/sleepDay_merged.csv", help="Daily sleep CSV path")
    parser.add_argument("--output", default="output", help="Folder for output CSVs and PNG charts")
    parser.add_argument("--steps", type=float, help="Steps for an optional sleep prediction")
    parser.add_argument("--calories", type=float, help="Calories for an optional sleep prediction")
    args = parser.parse_args(argv)
    if (args.steps is None) != (args.calories is None):
        parser.error("Provide --steps and --calories together.")

    print("PulseVision Running...")
    try:
        activity_raw = load_health_data(args.activity)
        sleep_raw = load_health_data(args.sleep)
        cleaned = clean_and_format_data(activity_raw, sleep_raw)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if cleaned.empty:
        print("No matching activity and sleep records were found.")
        return 1

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output / "cleaned_health_data.csv", index=False)
    weekly = calculate_weekly_averages(cleaned)
    weekly.to_csv(output / "weekly_averages.csv", index=False)
    generate_correlation_charts(cleaned, str(output / "steps_vs_sleep.png"))
    generate_dashboard(cleaned, str(output / "dashboard.png"))

    model, metrics = train_sleep_predictor(cleaned, return_metrics=True)
    print(f"Matched daily records: {len(cleaned)}")
    print(f"Weekly summaries: {len(weekly)}")
    print(f"Charts and CSV reports saved in: {output.resolve()}")
    if model is None:
        print("Not enough complete records (minimum 5) to train a sleep predictor.")
    else:
        print(f"Test mean absolute error: {metrics['mae_minutes']:.1f} minutes")
        if metrics["r2"] is not None:
            print(f"Test R²: {metrics['r2']:.3f}")
        else:
            print("Test R²: unavailable (fewer than 2 test records)")
        if args.steps is not None:
            try:
                minutes = predict_sleep_score(model, args.steps, args.calories)
            except ValueError as error:
                print(f"Prediction error: {error}", file=sys.stderr)
                return 1
            print(f"Estimated sleep: {minutes:.1f} minutes ({minutes / 60:.2f} hours)")
    print("Reminder: trends do not establish causation or medical risk.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
