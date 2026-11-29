# Babcock Campus Meal Demand Prediction

A machine learning project that predicts daily meal demand across Babcock University cafeterias to help kitchen staff prepare the right number of portions—minimizing both food waste and unmet student demand.

## Repository Contents

- `Babcock_Meals_Easy.ipynb` — Jupyter / Google Colab notebook containing the full data loading, model training, evaluation, and meal-planning workflow.
- `babcock_campus_meal_demand.csv` — Historical dataset where each row represents one cafeteria, one meal period, on one day.
- `documentation.md` — This documentation file.

## How It Works

The notebook follows a 4-step workflow using `pandas`, `numpy`, `matplotlib`, and `scikit-learn`:

### 1. Load the Records
- Reads `babcock_campus_meal_demand.csv` with `date` parsed as a datetime column (falling back to Google Colab file upload if the CSV is not in the working directory).
- Key columns in the dataset include:
  - **Schedule & Context:** `date`, `day_of_week`, `is_weekend`, `is_sabbath`, `semester`, `academic_phase`
  - **Cafeteria:** `cafeteria_name`, `cafeteria_capacity`, `registered_students_assigned`
  - **Meal & Weather:** `meal_period` (`Breakfast`, `Lunch`, `Supper`), `menu_item`, `weather_condition`, `temperature_c`
  - **Demand & Outcomes:** `three_meal_plan_scans`, `two_meal_plan_scans`, `total_meals_demanded`, `portions_prepared`, `surplus_portions`, `unmet_demand_portions`, `estimated_food_waste_kg`, `student_satisfaction_score`

### 2. Teach the Computer (Train/Test Split & Model Training)
- **Features (`inputs`):** Only information known *before* the day begins:
  - `day_of_week`
  - `semester`
  - `academic_phase`
  - `cafeteria_name`
  - `registered_students_assigned`
  - `meal_period`
  - `weather_condition`
  - `temperature_c`
- **Target (`answer`):** `total_meals_demanded`
- **Chronological Split:** The dataset is split by date at the 80th percentile (`cutoff`). Older records (`date < cutoff`) are used for training (`teach`), and the newest 20% of records (`date >= cutoff`) are held out for testing (`exam`).
- **Encoding & Model:** Categorical features are one-hot encoded with `pd.get_dummies()`, and a `RandomForestRegressor(n_estimators=100, random_state=42)` is trained on the training set.

### 3. Test & Evaluate
- The trained model predicts `total_meals_demanded` on the unseen `exam` set.
- Performance is measured using Mean Absolute Error (`mistake`) and Mean Absolute Percentage Error relative to the mean real demand (`mistake_pct`), with a `< 10%` threshold for success.
- Outputs a sample comparison table (`REAL meals` vs `GUESSED meals`) and a scatter plot of real vs. predicted meals against a `y = x` reference line.

### 4. Use It (Kitchen Portion Planning)
- Configure three variables in Step 4:
  - `DATE` (e.g., `"2026-05-04"`)
  - `PHASE` (`"Resumption Week"`, `"Regular Lectures"`, or `"Exam Week"`)
  - `WEATHER` (`"Sunny"`, `"Cloudy"`, `"Rainy"`, or `"Harmattan Haze"`)
- The notebook generates predictions for every cafeteria and meal period (`Breakfast`, `Lunch`, `Supper`) using the latest `registered_students_assigned` per cafeteria and the dataset's average `temperature_c`.
- **Safety Buffer:** Adds a **5% buffer** to the predicted demand and rounds up to the nearest 10 (`ceil(guess * 1.05 / 10) * 10`) to produce the final `COOK THIS MANY` recommendation.

## Running the Notebook

1. **Google Colab:** Upload `Babcock_Meals_Easy.ipynb` to Colab, click **Runtime → Run all**, and upload `babcock_campus_meal_demand.csv` when prompted.
2. **Local Jupyter:** Place `Babcock_Meals_Easy.ipynb` and `babcock_campus_meal_demand.csv` in the same directory, install dependencies (`pandas`, `numpy`, `matplotlib`, `scikit-learn`), and run all cells.

## Limitations

- Trained on a single academic year of data.
- Cannot account for unexpected events such as power outages, special campus events, or sudden schedule changes.
