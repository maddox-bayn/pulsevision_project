# PulseVision

PulseVision is a Python project that cleans fitness-tracker activity and sleep data, combines it by person and day, summarizes weekly averages, creates visual reports, and trains a simple linear-regression model to estimate sleep duration.

The project is educational and is not intended to diagnose health conditions or provide medical advice.

## Features

- Loads activity and sleep records from CSV files
- Normalizes dates and device identifiers
- Converts invalid or negative numeric readings to missing values
- Handles multiple sleep sessions on one day
- Removes duplicate activity records
- Joins activity and sleep data by user and date
- Calculates ISO-week averages for steps, calories, and sleep
- Generates scatter plots and a descriptive dashboard
- Trains a linear-regression sleep-duration estimator
- Reports held-out test MAE and R-squared metrics
- Supports custom input and output paths through command-line arguments

## Preview

![PulseVision dashboard](output/dashboard.png)

![Steps versus sleep](output/steps_vs_sleep.png)

## Project Structure

```text
pulsevision_project/
├── data/
│   ├── dailyActivity_merged.csv
│   └── sleepDay_merged.csv
├── output/
│   ├── cleaned_health_data.csv
│   ├── weekly_averages.csv
│   ├── dashboard.png
│   └── steps_vs_sleep.png
├── main.py
├── test_main.py
└── README.md
```

## Requirements

- Python 3.10 or newer
- pandas
- matplotlib
- scikit-learn
- pytest

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/maddox-bayn/pulsevision_project.git
cd pulsevision_project
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

macOS or Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install pandas matplotlib scikit-learn pytest
```

## Usage

Run PulseVision with the included data:

```bash
python main.py
```

By default, the program:

- Reads `data/dailyActivity_merged.csv`
- Reads `data/sleepDay_merged.csv`
- Writes reports and charts to `output/`
- Trains a model using daily steps and calories

### Optional Sleep Estimation

Provide both steps and calories to request an estimated sleep duration:

```bash
python main.py --steps 9000 --calories 2400
```

Both arguments are required together. The result is returned in minutes and hours.

### Custom Paths

```bash
python main.py \
  --activity path/to/activity.csv \
  --sleep path/to/sleep.csv \
  --output path/to/report-folder \
  --steps 9000 \
  --calories 2400
```

Run `python main.py --help` to view the command-line options.

## Input Data

### Activity CSV

The activity file must contain:

- `Id`
- `ActivityDate`
- `TotalSteps`
- `Calories`

`StressScore` is optional and will be used in the dashboard when present.

### Sleep CSV

The sleep file must contain:

- `Id`
- `SleepDay`
- `TotalMinutesAsleep`

## Output Files

The program creates:

| File | Description |
|---|---|
| `cleaned_health_data.csv` | Activity and sleep records joined by user and date |
| `weekly_averages.csv` | User-level ISO-week averages |
| `steps_vs_sleep.png` | Scatter plot of daily steps and sleep duration |
| `dashboard.png` | Four-panel visual summary of the data |

If a custom output directory is supplied, these files are written there instead.

## How It Works

1. Reads and validates both CSV files.
2. Trims column and identifier whitespace.
3. Parses activity and sleep dates.
4. Converts invalid negative measurements to missing values.
5. Removes duplicate records and combines repeated sleep sessions.
6. Merges activity and sleep records by `Id` and date.
7. Aggregates averages by user and ISO year/week.
8. Creates visual reports with Matplotlib.
9. Trains a linear regression model using `TotalSteps` and `Calories`.
10. Evaluates the model with a held-out test set and optional user input.

## Testing

Run the test suite from the repository root:

```bash
pytest -q
```

The tests cover data cleaning, date parsing, duplicate and missing values, ISO-week aggregation, chart generation, model training, predictions, validation, and the full command-line workflow.

## Model Notes

The predictor is a deliberately simple linear-regression model. It:

- Uses daily steps and calories as features
- Predicts recorded sleep minutes
- Requires at least five complete records
- Uses 20% of the data as a test set
- Reports mean absolute error in minutes
- Reports R-squared when at least two test rows are available
- Caps predictions between 0 and 1,440 minutes

Correlation in this project does not establish causation. A low R-squared value or a large error can indicate that the available features do not explain sleep duration well.

## Disclaimer

PulseVision is a data-exploration and machine-learning educational project. Its charts and predictions should not be used for medical diagnosis, treatment decisions, or health-risk assessment.
