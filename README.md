# Data-Driven Revenue Forecasting and Pattern Recognition in Corporate Financial Statements

Course project for **MIS444: Predictive Analytics in Business**.

## Overview

This project uses a company's financial statement for year *t* to predict its revenue in year *t+1*, and looks for patterns and unusual company-years in the data. It is a regression problem.

## Dataset

[Financial Statements of Major Companies (2009–2023)](https://www.kaggle.com/datasets/rish59/financial-statements-of-major-companies2009-2023) from Kaggle.

- 161 company-year rows and 23 original columns
- 12 companies across 8 categories
- No duplicate company-year rows; one missing market cap value

## Method

1. **Cleaning:** standardise column names, data types and category labels.
2. **Feature engineering:** previous-year revenue, revenue growth, gross margin, EBITDA margin and next-year revenue (target).
3. **EDA:** distributions, trends, correlations, and anomaly detection (|z| > 3).
4. **Split:** train on 2009–2019 (125 rows), test on 2020–2022 (24 rows). Years refer to the input statement.
5. **Preprocessing:** median imputation, signed log for skewed features, outlier capping, scaling and one-hot encoding. These are fitted on training data only.
6. **Feature selection:** remove highly correlated features, then vote across six methods.
7. **PCA:** 10 components explain at least 90% of numeric variance.
8. **Modelling:** Linear Regression, Lasso, Decision Tree, Random Forest and Neural Network, compared with a naive benchmark (next year = this year).
9. **Tuning:** grid search with time-ordered cross-validation.

**Selected features:** `market_cap_in_b_usd`, `revenue`, `gross_profit`, `ebitda`, `number_of_employees`, `revenue_growth`

## Results

Tuned models using the selected features, evaluated on the test years. MAE and RMSE are in the dataset’s revenue units.

| Model | MAE | MAPE (%) | RMSE | R² |
|---|---:|---:|---:|---:|
| Naive benchmark | 19,961 | 13.43 | 33,321 | 0.954 |
| Linear Regression | 15,456 | 12.35 | 26,867 | 0.970 |
| **Lasso (chosen)** | **15,387** | **12.42** | **26,456** | **0.971** |
| Decision Tree | 30,024 | 18.57 | 55,769 | 0.871 |
| Random Forest | 28,826 | 16.18 | 56,583 | 0.867 |
| Neural Network | 115,438 | 60.52 | 251,698 | -1.629 |

Lasso (`alpha = 0.001`) was chosen for its lowest cross-validation RMSE (0.0872, log scale). Its test MAPE is about 1 percentage point better than the naive benchmark.

Linear Regression has a slightly lower test MAPE (12.35%). Tuning also did not improve Lasso on the test years (11.99% before, 12.42% after).

## Key findings

- Revenue is highly skewed (2.44); a log transform reduces the skew to -0.06.
- Current revenue is very strongly correlated with next year's revenue (0.99).
- 16 company-years were flagged as unusual.
- The simpler linear models outperformed the tree-based models and the neural network.

## How to run

1. Install the dependencies:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn kagglehub jupyter
   ```

2. Open the notebook:

   ```bash
   jupyter notebook Data_Driven_Revenue_Forecasting_and_Pattern_Recognition_in_Corporate_Financial_Statements.ipynb
   ```

3. Run all cells from top to bottom.

The notebook uses the first CSV it finds in its folder, so keep only the dataset CSV there. If there is none, it downloads the data from Kaggle, with a manual upload fallback for Google Colab.

**Note:** the last notebook cell writes its own `README.md` and will overwrite this file. Remove or skip that cell to keep this version.

## Output files

| File | Contents |
|---|---|
| `outputs/cleaned_data.csv` | Cleaned data with engineered features |
| `outputs/model_comparison.csv` | Test metrics for the tuned models |
| `outputs/forecast.csv` | Next-year revenue forecast for each company |

## Recommendations

- Use the forecast as a baseline to compare with budgets, not as a replacement for judgement.
- Present it as a range based on typical error.
- Retrain each year as new financial reports arrive.

## Limitations

- The dataset is small, with only 12 companies and 24 test rows, so results may change with a different test period.
- Feature selection and the number of PCA components were chosen on the full training set before cross-validation, so validation scores may be optimistic.
- Past financial statements cannot anticipate sudden shocks.
- Forecasts start from each company’s latest available year, which differs between companies (SHLDQ ends in 2018).
- Feature importance shows association, not causation.
