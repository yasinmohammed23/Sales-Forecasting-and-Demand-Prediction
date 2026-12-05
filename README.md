# Rossmann Store Sales Forecasting and Demand Prediction

A machine learning project forecasting daily total sales across Rossmann stores using historical sales, calendar patterns, store activity, and promotional information.

## Project Overview

This project builds an end-to-end retail forecasting workflow, covering data exploration, time-series analysis, feature engineering, model development, and MLOps components.

* **Target:** Daily aggregated `Total_Sales` across stores
* **Selected model:** Tuned XGBoost regressor
* **Forecasting setup:** Day-ahead (one-step-ahead) prediction

## Project Milestones

### Milestone 1 — Data Collection and Exploratory Data Analysis

* Load and join the Rossmann sales and store datasets.
* Inspect data quality and handle missing values.
* Explore sales, customer, store-opening, and promotion patterns.
* Aggregate store-level observations into daily total-sales data.

[Milestone 1 notebook](notebooks/01_Data_Collection_and_EDA.ipynb)

### Milestone 2 — Advanced Analysis and Feature Engineering

* Analyze stationarity, autocorrelation, and time-series patterns.
* Create calendar, cyclical, lag, and rolling-window features.
* Use chronological data splits and past-only historical features.

[Milestone 2 notebook](notebooks/02_Advanced_Analysis_and_Feature_Engineering.ipynb)

### Milestone 3 — Model Development and Optimization

* Compare forecasting and regression approaches.
* Tune and evaluate the selected XGBoost model.
* Save the final model and its metadata.

[Milestone 3 notebook](notebooks/03_Model_Development_and_Optimization_%281%29.ipynb)

### Milestone 4 — MLOps, Deployment and Monitoring

The implementation includes FastAPI endpoints, a Streamlit dashboard, MLflow integration, monitoring and retraining modules, Docker configuration, and automated tests.

[Milestone 4 notebook](notebooks/04_MLOps_Deployment_and_Monitoring.ipynb)  
[MLOps application and setup guide](milestone4_mlops/milestone4_mlops/README.md)

> The repository contains the implementation and test suite. Running the services and verifying a live deployment must be done in the target environment; code availability alone does not establish production operation.

## Model Performance

The following values are recorded in the saved Milestone 3 model metadata and represent the hold-out test evaluation.

|Metric|Test result|
|-|-:|
|MAE|301,728.54|
|RMSE|472,129.65|
|MAPE|5.63%|
|WAPE|4.44%|
|R²|0.9757|

The model was trained through **2015-07-31**. Historical test metrics are not a guarantee of future live forecasting accuracy.

## Feature Engineering

The final model uses 20 features:

* Calendar: year, month, quarter, day of week, day of year, weekend indicator.
* Cyclical encodings for month and day of week.
* Store and promotion features: open stores, open promotional stores, promotion coverage.
* Sales lags: 1, 7, 14, and 30 days.
* Rolling statistics: 7-day and 30-day means, and 7-day standard deviation.

Customer counts are excluded from future prediction inputs because they are not available in the competition test data.

## Technologies

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · XGBoost · FastAPI · Streamlit · MLflow · Docker · Pytest · Git/GitHub

## Repository Structure

```text
Sales-Forecasting-and-Demand-Prediction/
├── data/processed/
│   ├── final\\\\\\\_model\\\\\\\_metadata.json
│   └── final\\\\\\\_sales\\\\\\\_model.pkl
├── notebooks/
│   ├── 01\\\\\\\_Data\\\\\\\_Collection\\\\\\\_and\\\\\\\_EDA.ipynb
│   ├── 02\\\\\\\_Advanced\\\\\\\_Analysis\\\\\\\_and\\\\\\\_Feature\\\\\\\_Engineering.ipynb
│   ├── 03\\\\\\\_Model\\\\\\\_Development\\\\\\\_and\\\\\\\_Optimization\\\\\\\_(1).ipynb
│   └── 04\\\\\\\_MLOps\\\\\\\_Deployment\\\\\\\_and\\\\\\\_Monitoring.ipynb
├── milestone4\\\\\\\_mlops/milestone4\\\\\\\_mlops/
│   ├── app/
│   ├── src/
│   ├── tests/
│   ├── docs/
│   ├── models/
│   ├── reports/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── requirements.txt
└── reports/
    └── MLOps\\\\\\\_Report.docx
```

## Dataset

The project uses the [Rossmann Store Sales dataset on Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data). Download the competition files separately; raw competition data is not included in this repository.

## Run the MLOps Application

From the repository root:

```bash
cd milestone4\\\\\\\_mlops/milestone4\\\\\\\_mlops
pip install -r requirements.txt
```

Follow the [Milestone 4 README](milestone4_mlops/milestone4_mlops/README.md) for data/model setup, model import or training, API startup, dashboard startup, MLflow, monitoring, and tests.

Start the API after completing that setup:

```bash
uvicorn app.api:app --reload --port 8000
```

API documentation: http://localhost:8000/docs

Start the dashboard in a separate terminal:

```bash
streamlit run app/dashboard.py
```

## Potential Business Applications

* Daily sales and demand planning.
* Inventory and replenishment support.
* Workforce and staffing preparation.
* Promotion planning.
* Monitoring changes in sales patterns.

These are potential use cases; financial savings and causal business impact have not been independently quantified.

## Reports

* [MLOps Report](reports/MLOps_Report.docx)
* Final consolidated project report: to be added.

## Acknowledgement

Developed as part of the IBM Data Science Track — Round 2, Project 5.

