"""Unit and integration tests for the PulseVision project."""

import pandas as pd
import pytest

from main import (
    calculate_weekly_averages,
    clean_and_format_data,
    generate_correlation_charts,
    generate_dashboard,
    main,
    predict_sleep_score,
    train_sleep_predictor,
)


def test_clean_and_format_data_empty():
    result = clean_and_format_data(pd.DataFrame(), pd.DataFrame())
    assert result.empty


def test_clean_and_format_data_merging():
    activity_data = {
        "Id": [1, 2],  # Fixed: the original test omitted these values.
        "ActivityDate": ["2026-04-12", "2026-04-13"],
        "TotalSteps": [10000, 5000],
        "Calories": [2200, 1900],
    }
    sleep_data = {
        "Id": [1, 2],
        "SleepDay": ["4/12/2026 12:00:00 AM", "4/14/2026"],
        "TotalMinutesAsleep": [480, 500],
    }
    result = clean_and_format_data(pd.DataFrame(activity_data), pd.DataFrame(sleep_data))
    assert len(result) == 1
    assert result.iloc[0]["TotalSteps"] == 10000
    assert result.iloc[0]["TotalMinutesAsleep"] == 480


def test_multiple_sleep_sessions_are_summed_without_repeating_activity():
    activity = pd.DataFrame({
        "Id": [1], "ActivityDate": ["2026-04-12"],
        "TotalSteps": [8000], "Calories": [2100],
    })
    sleep = pd.DataFrame({
        "Id": [1, 1], "SleepDay": ["2026-04-12", "2026-04-12"],
        "TotalMinutesAsleep": [300, 150],
    })
    result = clean_and_format_data(activity, sleep)
    assert len(result) == 1
    assert result.iloc[0]["TotalMinutesAsleep"] == 450


def test_missing_values_remain_missing_not_fake_zeros():
    activity = pd.DataFrame({
        "Id": [1], "ActivityDate": ["2026-04-12"],
        "TotalSteps": [None], "Calories": [-1],
    })
    sleep = pd.DataFrame({
        "Id": [1], "SleepDay": ["2026-04-12"],
        "TotalMinutesAsleep": [480],
    })
    result = clean_and_format_data(activity, sleep)
    assert pd.isna(result.iloc[0]["TotalSteps"])
    assert pd.isna(result.iloc[0]["Calories"])


def test_missing_required_column_reports_helpful_error():
    activity = pd.DataFrame({"Id": [1], "ActivityDate": ["2026-04-12"]})
    sleep = pd.DataFrame({
        "Id": [1], "SleepDay": ["2026-04-12"], "TotalMinutesAsleep": [460]
    })
    with pytest.raises(ValueError, match="TotalSteps"):
        clean_and_format_data(activity, sleep)


def test_calculate_weekly_averages_math():
    mock_data = {
        "Id": [1, 1],
        "ActivityDate": pd.to_datetime(["2026-04-13", "2026-04-14"]),
        "TotalSteps": [10000, 12000],
        "TotalMinutesAsleep": [420, 480],
        "Calories": [2000, 2400],
    }
    result = calculate_weekly_averages(pd.DataFrame(mock_data))
    assert len(result) == 1
    assert result.iloc[0]["TotalSteps"] == 11000.0
    assert result.iloc[0]["TotalMinutesAsleep"] == 450.0
    assert result.iloc[0]["Calories"] == 2200.0
    assert result.iloc[0]["DaysRecorded"] == 2


def test_isoyear_prevents_week_mixups():
    data = pd.DataFrame({
        "Id": [1, 1], "ActivityDate": ["2025-01-02", "2026-01-01"],
        "TotalSteps": [1000, 3000], "TotalMinutesAsleep": [420, 480],
        "Calories": [2000, 2400],
    })
    result = calculate_weekly_averages(data)
    assert len(result) == 2  # Both week 1, different ISO years.


def test_predict_sleep_score_none_model():
    assert predict_sleep_score(None, 10000, 2200) == 0.0


def test_train_predictor_and_metrics():
    df = pd.DataFrame({
        "TotalSteps": [3000 + i * 450 for i in range(20)],
        "Calories": [1700 + (i * 97) % 850 for i in range(20)],
        "TotalMinutesAsleep": [380 + i * 3 + (i % 3) * 5 for i in range(20)],
    })
    model, metrics = train_sleep_predictor(df, return_metrics=True)
    assert model is not None
    assert metrics["training_rows"] == 16
    assert metrics["testing_rows"] == 4
    assert metrics["mae_minutes"] >= 0
    prediction = predict_sleep_score(model, 8500, 2100)
    assert 0 <= prediction <= 1440
    with pytest.raises(ValueError, match="non-negative"):
        predict_sleep_score(model, -2, 2100)


def test_train_predictor_insufficient_data():
    df = pd.DataFrame({
        "TotalSteps": [3000, 4000], "Calories": [1800, 2000],
        "TotalMinutesAsleep": [450, 470],
    })
    assert train_sleep_predictor(df) is None


def test_charts_save_when_filename_has_no_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({
        "ActivityDate": pd.to_datetime(["2026-04-12", "2026-04-13"]),
        "TotalSteps": [5000, 9000], "Calories": [2000, 2500],
        "TotalMinutesAsleep": [440, 470], "StressScore": [60, 35],
    })
    assert generate_correlation_charts(df, "scatter.png")
    assert (tmp_path / "scatter.png").is_file()
    assert generate_dashboard(df, "charts/dashboard.png")
    assert (tmp_path / "charts" / "dashboard.png").is_file()


def test_full_main_workflow(tmp_path):
    activity = pd.DataFrame({
        "Id": [1] * 8,
        "ActivityDate": pd.date_range("2026-04-01", periods=8).strftime("%Y-%m-%d"),
        "TotalSteps": [3000 + i * 1000 for i in range(8)],
        "Calories": [1800 + i * 110 for i in range(8)],
    })
    sleep = pd.DataFrame({
        "Id": [1] * 8,
        "SleepDay": pd.date_range("2026-04-01", periods=8).strftime("%Y-%m-%d"),
        "TotalMinutesAsleep": [400 + i * 10 for i in range(8)],
    })
    activity_path = tmp_path / "activity.csv"
    sleep_path = tmp_path / "sleep.csv"
    output = tmp_path / "reports"
    activity.to_csv(activity_path, index=False)
    sleep.to_csv(sleep_path, index=False)

    result = main([
        "--activity", str(activity_path), "--sleep", str(sleep_path),
        "--output", str(output), "--steps", "9000", "--calories", "2400",
    ])
    assert result == 0
    for name in ("cleaned_health_data.csv", "weekly_averages.csv", "steps_vs_sleep.png", "dashboard.png"):
        assert (output / name).is_file()
