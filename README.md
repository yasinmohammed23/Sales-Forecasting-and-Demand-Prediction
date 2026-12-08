# Rossmann Store Sales Forecasting and Demand Prediction

**IBM Data Science Track**  
**DEPI — Data Scientist — Round 5 — Project 5**

An end-to-end machine-learning project forecasting daily aggregated sales across Rossmann stores using historical sales, calendar patterns, store activity and promotion information.

## Project scope

* **Target:** Daily chain-level `Total_Sales` across stores.
* **Forecast horizon:** One day ahead (validated primary horizon).
* **Selected model:** Tuned XGBoost regressor with 20 engineered features.
* **Dataset:** 1,017,209 store-day records from 1,115 stores, 1 January 2013–31 July 2015 (approximately 2.6 years).
* **Out of scope:** Product-level and individual-store forecasts; no causal financial-return claim is made.

## Reported hold-out test results

|Metric|Test result|
|-|-:|
|MAE|301,728.54|
|RMSE|472,129.65|
|MAPE|5.63%|
|WAPE|4.44%|
|R²|0.9757|

These are historical hold-out metrics, not live production accuracy.

## Milestones

1. Data collection and EDA — `notebooks/01_Data_Collection_and_EDA.ipynb`
2. Advanced analysis and feature engineering — `notebooks/02_Advanced_Analysis_and_Feature_Engineering.ipynb`
3. Model development and optimization — `notebooks/03_Model_Development_and_Optimization_(1).ipynb`
4. MLOps, deployment and monitoring — `notebooks/04_MLOps_Deployment_and_Monitoring.ipynb`

## Application components

* **FastAPI:** `/health`, `/model-info`, `/predict`, `/forecast`, `/actuals`
* **Streamlit:** Forecast, Accuracy, Monitoring and Model views
* **MLOps:** MLflow integration, monitoring and retraining modules
* **Packaging/testing:** Docker configuration and pytest suite

The repository contains implementation code and tests. A live deployment or successful test run must be verified in the target environment before claiming it is operational.

## Run locally

From the repository root:

```bash
cd milestone4_mlops/milestone4_mlops
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Follow the Milestone 4 README for model/data setup. Run the API and dashboard in separate terminals:

```bash
uvicorn app.api:app --reload --port 8000
```

```bash
streamlit run app/dashboard.py
```

API docs: `http://localhost:8000/docs`

Run tests:

```bash
pytest -q
```

## Repository

https://github.com/yasinmohammed23/Sales-Forecasting-and-Demand-Prediction

## Reports

* `reports/Final Report – Sales Forecasting and Demand Prediction (Non-Technical Sections).docx`
* `reports/MLOps_Report.docx`
* `reports/Project_Infographic.png`
* `Final_Presentation.pptx` (repository root)

## Team

* Jan Micheal Bekhit Abdelsayed —  MLOps , Documentation & Presentation
* Youssef Wael Mohamed — data collection, cleaning and EDA , advanced analysis, feature engineering, Documentation & Presentation
* Yassin Mohamed Gaber — model development , Documentation & Presentation

## Submission notes

Lecturer review entries must be completed from actual feedback. Team-size and organization-account requirements must be confirmed with the trainer. Test results should be reported from an actual `pytest -q` run.

