# 🍽️ Babcock Campus Meal Demand Forecasting

A supervised machine learning project that predicts daily meal demand across **Babcock University cafeterias** (*Main Cafeteria (BUSA)*, *Bethel/Welch Cafeteria*, and *Iperu Campus Cafeteria*) to help kitchen managers cook the right number of portions—**minimizing both food waste and student stockouts**. It includes two executed analysis notebooks, a saved scikit-learn pipeline bundle, an operational insights report, and an interactive **Streamlit** kitchen planning dashboard.

> Course project for **BU-CSC325 (Introduction to Machine Learning)**.

---

## 📌 Project Summary

| | |
| :--- | :--- |
| **Problem** | Campus kitchens must decide how many portions to cook before each meal. Cooking too little leaves students hungry; cooking too much wastes tonnes of food. |
| **Type of ML** | Supervised learning (regression + quantile forecasting) on time-indexed operational data. |
| **Dataset** | `babcock_campus_meal_demand.csv`: **1,845 sessions** across 205 service days (3 cafeterias × 3 meal periods/day, 2025/2026 academic year). |
| **Champion Algorithm** | `GradientBoostingRegressor` inside a `Pipeline` + `ColumnTransformer`, predicting **attendance rate** (`total_meals_demanded / registered_students_assigned`). |
| **Features used** | 11 strictly **pre-day** inputs (`day_of_week`, `is_weekend`, `is_sabbath`, `semester`, `academic_phase`, `cafeteria_name`, `registered_students_assigned`, `meal_period`, `menu_item`, `weather_condition`, `temperature_c`). |
| **Validation** | Chronological 80/20 hold-out split (cutoff `2026-03-21`) **and** 5-fold expanding-window `TimeSeriesSplit` CV. |
| **Forecast Accuracy** | Hold-out **MAE = 81.89 meals**, **RMSE = 117.60**, **R² = 0.9891**, **WAPE = 3.61%** (**TS-CV MAE = 80.60**). |
| **Operational Impact** | With a calibrated **+7% cooking buffer**, cuts test-window food waste by **15.7%** while **reducing** stockout rate from **8.7% → 6.8%**. |

---

## 📊 Dataset

| Group | Columns | Used as Model Input? |
| :--- | :--- | :---: |
| **Schedule & Calendar** | `date`, `day_of_week`, `is_weekend`, `is_sabbath`, `semester`, `academic_phase` | ✅ Yes (except raw `date`) |
| **Cafeteria & Scale** | `cafeteria_name`, `cafeteria_capacity`, `registered_students_assigned` | ✅ `cafeteria_name`, `registered_students_assigned` |
| **Meal & Weather** | `meal_period` (`Breakfast`, `Lunch`, `Supper`), `menu_item`, `weather_condition`, `temperature_c` | ✅ Yes |
| **Target** | `total_meals_demanded` (transformed to `attendance_rate` during training) | 🎯 Target |
| **Post-Service Outcomes** | `three_meal_plan_scans`, `two_meal_plan_scans`, `portions_prepared`, `surplus_portions`, `unmet_demand_portions`, `estimated_food_waste_kg`, `student_satisfaction_score` | ❌ **Excluded** (prevents data leakage) |

The dataset is 100% complete (no missing values, no duplicates, exactly 9 sessions per active service day).

---

## 🔬 Method & Model Comparison

1. **Exploratory Data Analysis (`notebooks/01_eda.ipynb`):** Verify data integrity and accounting identities, inspect raw demand vs. attendance-rate distributions, analyze cafeteria/meal/Sabbath/phase/weather effects, and quantify historical kitchen waste (~0.37 kg per surplus portion).
2. **Leakage Prevention & Temporal Validation (`notebooks/02_demand_model.ipynb`):** Strictly separate pre-day predictors from post-service outcomes; evaluate via both a chronological 80/20 hold-out split and 5-fold `TimeSeriesSplit` across unique dates.
3. **Target Engineering (`Attendance Rate`):** Because assigned student headcounts hit new highs during Second Semester Exam Week, raw-count tree models suffer negative extrapolation bias. Predicting `attendance_rate = total_meals_demanded / registered_students_assigned` and multiplying back by `registered_students_assigned` removes extrapolation bias and shares statistical strength across all three cafeterias.
4. **Model Benchmarking:**

| Model | Hold-Out MAE | Hold-Out RMSE | Hold-Out R² | WAPE (%) | 5-Fold TS-CV MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (rate, full pre-day) — chosen** | **81.89** | **117.60** | **0.9891** | **3.61%** | **80.60** |
| Gradient Boosting (rate, core 8 features) | 85.26 | 117.53 | 0.9891 | 3.76% | 85.10 |
| Random Forest (rate, regularized) | 87.08 | 123.83 | 0.9879 | 3.84% | 82.96 |
| HistGradientBoosting (raw demand) | 89.67 | 130.78 | 0.9865 | 3.95% | 102.08 |
| Random Forest (raw demand, original baseline) | 107.34 | 151.59 | 0.9819 | 4.73% | 104.26 |
| Naive Baseline (`cafeteria + meal + day` mean) | 159.64 | 222.21 | 0.9610 | 7.04% | 144.07 |
| Ridge Regression (raw demand) | 270.85 | 347.67 | 0.9046 | 11.94% | 265.15 |

5. **Operational Buffer & Quantile Optimization:** Simulated cooking policies on the 41-day held-out test window (`369` meal sessions) against the actual historical kitchen:

| Cooking Policy | Surplus Portions | Waste Change | Est. Waste (kg) | Unmet Portions | Stockout Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Historical Kitchen (Actual)** | 70,648 | — | 25,968 kg | 1,132 | 8.7% |
| Original RF + 5% Buffer | 41,836 | -40.8% | 15,470 kg | 7,162 | 24.1% |
| **Champion GBR + 7% Buffer (recommended)** | **59,556** | **-15.7%** | **22,023 kg** | **1,202** | **6.8%** |
| Champion GBR + 8% Buffer | 67,395 | -4.6% | 24,921 kg | 781 | 4.3% |
| Champion GBR Quantile (`q = 0.90`) | 55,362 | -21.6% | 20,472 kg | 1,808 | 11.7% |

Full operational findings and kitchen playbooks are documented in [`docs/insights_report.md`](docs/insights_report.md).

---

## 📁 Project Structure

```text
babcock-meals-demand/
├── app/
│   └── streamlit_app.py                  # Interactive Streamlit kitchen planner & analytics dashboard
├── data/
│   ├── babcock_campus_meal_demand.csv    # Raw historical dataset (never edited)
│   └── meal_demand_predictions.csv       # Dataset enriched with Train/Test predictions & residuals
├── docs/
│   └── insights_report.md                # EDA, modeling, and kitchen operations insights report
├── export/
│   └── models/
│       └── meal_demand_model.joblib      # Saved production model bundle (see below)
├── notebooks/
│   ├── 01_eda.ipynb                      # Executed exploratory data analysis notebook
│   └── 02_demand_model.ipynb             # Executed modeling, CV, buffer optimization & export notebook
├── README.md
└── requirements.txt
```

### What is inside `meal_demand_model.joblib`?

The file is a **model bundle** (a Python dictionary saved with `joblib`) containing everything required for leak-free, phase-aware inference:

| Key | Contents |
| :--- | :--- |
| `mean_model` | Fitted scikit-learn `Pipeline` (`ColumnTransformer` + `GradientBoostingRegressor`) predicting expected `attendance_rate` |
| `quantile_model` | Fitted 90th-percentile quantile `Pipeline` (`loss="quantile", alpha=0.90`) for data-driven upper-bound planning |
| `features` | Ordered list of the 11 pre-day feature names |
| `student_headcount_lookup` | Phase-aware mapping `(cafeteria_name, academic_phase) -> registered_students_assigned` |
| `weather_temp_lookup` | Weather-matched mapping `weather_condition -> mean temperature_c` |
| `menu_lookup` | Default weekly menu mapping `(day_of_week, meal_period) -> menu_item` |
| `capacity_lookup` | Seated capacity per cafeteria |
| `metrics`, `model_comparison`, `policy_comparison`, `feature_importances` | Saved evaluation benchmarks used by the Streamlit dashboard |

Example: forecast one meal session programmatically:

```python
import joblib
import numpy as np
import pandas as pd

bundle = joblib.load("export/models/meal_demand_model.joblib")

row = pd.DataFrame([{
    "day_of_week": "Monday",
    "is_weekend": 0,
    "is_sabbath": 0,
    "semester": "Second Semester",
    "academic_phase": "Regular Lectures",
    "cafeteria_name": "Main Cafeteria (BUSA)",
    "registered_students_assigned": bundle["student_headcount_lookup"][("Main Cafeteria (BUSA)", "Regular Lectures")],
    "meal_period": "Lunch",
    "menu_item": bundle["menu_lookup"][("Monday", "Lunch")],
    "weather_condition": "Rainy",
    "temperature_c": bundle["weather_temp_lookup"]["Rainy"],
}])

expected_rate = bundle["mean_model"].predict(row[bundle["features"]])[0]
expected_meals = round(expected_rate * row["registered_students_assigned"].iloc[0])
cook_portions = int(np.ceil(expected_meals * 1.07 / 10) * 10)
print(f"Expected demand: {expected_meals:,} | Recommended cook (+7%): {cook_portions:,}")
```

---

## 🚀 How to Run Locally

**1. Clone the repository**

```bash
git clone <your-repo-url>
cd babcock-meals-demand
```

**2. Install dependencies** (Python 3.10+ recommended)

```bash
pip install -r requirements.txt
```

**3. Launch the Streamlit dashboard** (run from the repository root)

```bash
python -m streamlit run app/streamlit_app.py
```

*(If `streamlit` is on your `PATH`, `streamlit run app/streamlit_app.py` also works.)*

### Re-running the notebooks

Start Jupyter from inside `notebooks/` and run them in order:

```bash
cd notebooks
python -m jupyter notebook
```

1. `01_eda.ipynb`: explores the dataset and historical kitchen waste (saves no files).
2. `02_demand_model.ipynb`: benchmarks models, optimizes the cooking buffer, and writes `export/models/meal_demand_model.joblib` and `data/meal_demand_predictions.csv`.

---

## ☁️ Deployment

The dashboard is ready for **Streamlit Community Cloud** directly from this repository (branch `main`, main file `app/streamlit_app.py`). Keep `requirements.txt`, `export/models/meal_demand_model.joblib`, and `data/meal_demand_predictions.csv` committed in the repository so the deployed app loads immediately.

---

## ⚠️ Limitations & Future Improvements

- **Single academic year:** Trained on one 2025/2026 academic session (205 days); multi-year history would better capture year-over-year enrollment trends and seasonal weather anomalies.
- **Unplanned disruptions:** Cannot anticipate sudden shocks such as power/water outages, unscheduled public holidays, or campus-wide special events (e.g., convocation, Week of Spiritual Emphasis).
- **Fixed weekly menu cycle:** In this dataset, `menu_item` maps 1-to-1 to `(day_of_week, meal_period)`. If menus begin rotating dynamically, retraining with menu popularity history will unlock additional accuracy gains.
- **Possible improvements:** Integrate campus calendar event flags, live weather API forecasts, and periodic monthly retraining to handle student-habit drift.

---

## 📚 Tech Stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Plotly · joblib · Streamlit
