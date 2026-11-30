# 📊 Babcock Campus Meal Demand — EDA, Modeling & Operations Insights

## 1. Executive Summary
An end-to-end exploratory data analysis (EDA), supervised regression modeling, and operational buffer optimization pipeline was executed on the **Babcock Campus Meal Demand dataset (1,845 cafeteria meal sessions across 205 service days and 21 attributes)** to forecast daily portion demand and reduce kitchen food waste without increasing student stockouts.

* **Data Integrity & Leakage Control:** 100% complete dataset with zero missing values and zero duplicate records. All post-service outcome columns (`three_meal_plan_scans`, `two_meal_plan_scans`, `portions_prepared`, `surplus_portions`, `unmet_demand_portions`, `estimated_food_waste_kg`, `student_satisfaction_score`) are strictly excluded from model inputs to prevent data leakage.
* **Optimal Model Selection:** A **Gradient Boosting Regressor predicting `attendance_rate` (`total_meals_demanded / registered_students_assigned`)** on 11 pre-day features achieves the best generalization across both the chronological 80/20 hold-out split (**MAE = 81.89 meals, RMSE = 117.60, R² = 0.9891, WAPE = 3.61%**) and 5-fold expanding-window `TimeSeriesSplit` CV (**MAE = 80.60 meals**), outperforming the naive group-mean baseline by **48.7%** and the original raw-count Random Forest by **23.7%**.
* **Actionable Operational Outcome:** Pairing the champion model with a **+7% calibrated safety buffer** (rounded up to the nearest 10 portions) reduces test-window food waste by **15.7% (~3,945 kg saved over 41 days)** while simultaneously **lowering** the session stockout rate from the historical **8.7%** down to **6.8%**.

---

## 2. Exploratory Data Analysis (EDA) Key Findings

### 2.1 Dataset Overview & Coverage
* **Span:** `2025-09-15` to `2026-04-30` (205 active service days covering First Semester and Second Semester, with a realistic winter break between `2025-12-19` and `2026-01-12`).
* **Balanced Panel:** Exactly **9 records per day** (3 cafeterias × 3 meal periods: Breakfast, Lunch, Supper).
* **Exact Accounting Identities:** `three_meal_plan_scans + two_meal_plan_scans == total_meals_demanded` holds on 100% of rows; `surplus_portions` and `unmet_demand_portions` reconcile exactly with `portions_prepared - total_meals_demanded`.

### 2.2 Structural & Behavioral Patterns
* **Meal Period Dominance:** Lunch is the primary campus peak (~80–90% turnout), followed by Supper (~55–65%) and Breakfast (~30–35%).
* **Cafeteria Scale vs. Turnout Consistency:** Raw meal volume scales sharply with cafeteria size (`Main Cafeteria (BUSA)` > `Bethel/Welch Cafeteria` > `Iperu Campus Cafeteria`), yet **attendance rates (`total_meals_demanded / registered_students_assigned`) are nearly identical across all three cafeterias**.
* **Academic Phase Enrollment Shifts:** Assigned student populations step up substantially across phases:

| Semester | Academic Phase | Main Cafeteria (BUSA) | Bethel/Welch Cafeteria | Iperu Campus Cafeteria |
| :--- | :--- | :---: | :---: | :---: |
| **First Semester** | Resumption Week | 4,470 | 2,915 | 2,332 |
| **First Semester** | Regular Lectures | 5,198 | 3,390 | 2,712 |
| **First Semester** | Exam Week | 5,613 | 3,661 | 2,928 |
| **Second Semester** | Resumption Week | 4,574 | 2,983 | 2,386 |
| **Second Semester** | Regular Lectures | 5,198 | 3,390 | 2,712 |
| **Second Semester** | Exam Week | **5,665** | **3,695** | **2,956** |

* **Sabbath Rhythm:** Saturday (`is_sabbath = 1`) displays the lowest daily attendance across the week (~11% below weekday peaks), reflecting Babcock University's Seventh-day Adventist campus schedule.
* **Fixed Weekly Menu Cycle:** There are 21 unique `menu_item` values mapping **1-to-1** to `(day_of_week, meal_period)`.
* **Weather-Temperature Coupling:** `Rainy` days are strictly cooler (`22.5–26.3°C`, mean `24.25°C`) than `Sunny` (`29.19°C`), `Cloudy` (`29.39°C`), and `Harmattan Haze` (`28.54°C`), meaning production inference must pair each weather condition with realistic temperatures rather than a global mean.
* **Historical Food Waste Benchmark:** Across all 205 service days, kitchens accumulated **~0.370 kg of food waste per surplus portion** (over **113 tonnes** across the academic year) while still encountering stockouts in ~9–10% of sessions.

---

## 3. Modeling, Target Engineering & Validation Insights

### 3.1 Why Target Formulation Matters (`Attendance Rate` vs. Raw Count)
In the chronological 80/20 split (cutoff `2026-03-21`), Second Semester Exam Week falls entirely inside the unseen test window—where `registered_students_assigned` reaches **new highs never observed during training** (`5,665` vs. `5,613` at BUSA).
1. **Additive Linear Models Fail:** Ridge Regression on raw demand achieves `MAE = 270.85` (worse than the `159.64` naive group-mean baseline) because demand is **multiplicative** (`students × turnout_rate`), not purely additive.
2. **Raw-Count Trees Cannot Extrapolate:** Default `RandomForestRegressor` on raw counts suffers both overfitting (`Train MAE = 33.91` vs. `Test MAE = 107.34`) and negative extrapolation bias (`-23.25` overall; `-72.36` during Exam Week).
3. **Attendance-Rate Formulation Solves Both:** Predicting `attendance_rate = total_meals_demanded / registered_students_assigned` and multiplying back by `registered_students_assigned` allows tree models to extrapolate smoothly to higher enrollments and share statistical strength across all three cafeterias.

### 3.2 Benchmark Summary (Hold-Out ≥ `2026-03-21` & 5-Fold TimeSeriesSplit)

| Model | Train MAE | Hold-Out MAE | Hold-Out RMSE | Hold-Out R² | WAPE (%) | Bias | 5-Fold TS-CV MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (rate, full pre-day) ✓** | **67.78** | **81.89** | **117.60** | **0.9891** | **3.61%** | **-5.50** | **80.60** |
| Gradient Boosting (rate, core) | 72.92 | 85.26 | 117.53 | 0.9891 | 3.76% | -10.13 | 85.10 |
| Random Forest (rate, regularized) | 53.22 | 87.08 | 123.83 | 0.9879 | 3.84% | -2.44 | 82.96 |
| HistGradientBoosting (raw) | 57.92 | 89.67 | 130.78 | 0.9865 | 3.95% | -17.20 | 102.08 |
| Random Forest (raw, original) | 33.91 | 107.34 | 151.59 | 0.9819 | 4.73% | -23.25 | 104.26 |
| Naive Baseline (Cafeteria+Meal+Day Mean) | 127.97 | 159.64 | 222.21 | 0.9610 | 7.04% | -116.76 | 144.07 |
| Ridge Regression (raw) | 264.99 | 270.85 | 347.67 | 0.9046 | 11.94% | -3.95 | 265.15 |

### 3.3 Feature Importance (Permutation on Test Attendance Rate)
Once student headcount is factored out into the target rate, `cafeteria_name` and `registered_students_assigned` contribute nearly zero residual error—confirming turnout invariance across cafeterias. The dominant drivers of **student turnout rate** are:
1. **`meal_period`** (+22.37 percentage-point MAE increase when shuffled)
2. **`menu_item`** (+1.50 pp)
3. **`day_of_week`** (+1.28 pp)
4. **`weather_condition`** (+0.95 pp)
5. **`is_sabbath`** (+0.27 pp) & **`is_weekend`** (+0.09 pp)

---

## 4. Operational Calibration: Waste vs. Stockout Trade-Off

Evaluating cooking policies on the **41-day held-out test window (369 meal sessions)** exposes why forecasting accuracy alone is not enough:

| Cooking Policy | Surplus Portions | Waste Change | Est. Waste (kg) | Unmet Portions | Stockout Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Historical Kitchen (Actual)** | 70,648 | — | 25,968 kg | 1,132 | **8.7%** |
| Original RF + 5% Buffer | 41,836 | -40.8% | 15,470 kg | 7,162 | **24.1%** ⚠️ |
| Champion GBR + 5% Buffer | 44,376 | -37.2% | 16,409 kg | 2,902 | 13.3% |
| Champion GBR + 6% Buffer | 51,814 | -26.7% | 19,160 kg | 1,870 | 9.2% |
| **Champion GBR + 7% Buffer ✓** | **59,556** | **-15.7%** | **22,023 kg** | **1,202** | **6.8%** |
| Champion GBR + 8% Buffer | 67,395 | -4.6% | 24,921 kg | 781 | 4.3% |
| Champion GBR Quantile (`q = 0.90`) | 55,362 | -21.6% | 20,472 kg | 1,808 | 11.7% |

### Strategic Kitchen Recommendations
1. **Adopt the +7% Calibrated Buffer as Default:** Cuts food waste by **15.7%** (~3.9 tonnes saved per 41 days, or ~19+ tonnes projected per academic year) while reducing student stockout frequency from **8.7% → 6.8%**.
2. **Use Phase-Matched Headcounts, Never Carryover Counts:** Transitioning from Exam Week into next semester's Resumption Week drops assigned students by ~19%. Always update headcount per academic phase.
3. **Plan Wave Serving for Exam Week Lunches:** On peak Exam Week lunches, demand at Main Cafeteria (BUSA) exceeds seated capacity (5,200); prepare staggered batch replenishment rather than holding all portions warm simultaneously.
4. **Scale Down Sabbath Batches Automatically:** Saturday turnout dips consistently across all cafeterias—locking in immediate weekly savings without risking shortages.

---

## 5. Exported Artifacts Ready for Streamlit Integration
The modeling pipeline persists two production-ready assets consumed by `app/streamlit_app.py`:
1. **Trained Model Bundle:** `export/models/meal_demand_model.joblib` (contains both the full-data `mean_model` and `quantile_model` scikit-learn `Pipeline`s, phase-matched headcount lookup, weather-matched temperature lookup, menu mapping, and benchmark metrics).
2. **Enriched Predictions Dataset:** `data/meal_demand_predictions.csv` (1,845 sessions enriched with `split`, `predicted_demand`, `residual`, `recommended_cook_7pct`, and `quantile_90_cook` for interactive inspection).
