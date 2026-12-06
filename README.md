Rossmann Store Sales Forecasting and Demand Prediction
IBM Data Science Track  
DEPI — Data Scientist — Round 5 — Project 5
An end-to-end machine-learning project forecasting daily aggregated sales across Rossmann stores using historical sales, calendar patterns, store activity and promotion information.
Project scope
Target: Daily chain-level `Total\_Sales` across stores.
Forecast horizon: One day ahead (validated primary horizon).
Selected model: Tuned XGBoost regressor with 20 engineered features.
Dataset: 1,017,209 store-day records from 1,115 stores, 1 January 2013–31 July 2015 (approximately 2.6 years).
Out of scope: Product-level and individual-store forecasts; no causal financial-return claim is made.
Reported hold-out test results
Metric	Test result
MAE	301,728.54
RMSE	472,129.65
MAPE	5.63%
WAPE	4.44%
R²	0.9757
These are historical hold-out metrics, not live production accuracy.
Milestones
Data collection and EDA — `notebooks/01\_Data\_Collection\_and\_EDA.ipynb`
Advanced analysis and feature engineering — `notebooks/02\_Advanced\_Analysis\_and\_Feature\_Engineering.ipynb`
Model development and optimization — `notebooks/03\_Model\_Development\_and\_Optimization\_(1).ipynb`
MLOps, deployment and monitoring — `notebooks/04\_MLOps\_Deployment\_and\_Monitoring.ipynb`
Application components
FastAPI: `/health`, `/model-info`, `/predict`, `/forecast`, `/actuals`
Streamlit: Forecast, Accuracy, Monitoring and Model views
MLOps: MLflow integration, monitoring and retraining modules
Packaging/testing: Docker configuration and pytest suite
The repository contains implementation code and tests. A live deployment or successful test run must be verified in the target environment before claiming it is operational.
Run locally
From the repository root:
```bash
cd milestone4\_mlops/milestone4\_mlops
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
Repository
https://github.com/yasinmohammed23/Sales-Forecasting-and-Demand-Prediction
Reports
`reports/Final Report – Sales Forecasting and Demand Prediction (Non-Technical Sections).docx`
`reports/MLOps\_Report.docx`
`reports/Project\_Infographic.png`
`Final\_Presentation.pptx` (repository root)
Team
Jan Micheal Bekhit Abdelsayed — model development and MLOps
Youssef Wael Mohamed — advanced analysis, feature engineering, documentation and presentation
Yassin Mohamed Gaber — data collection, cleaning and EDA
Submission notes
Lecturer review entries must be completed from actual feedback. Team-size and organization-account requirements must be confirmed with the trainer. Test results should be reported from an actual `pytest -q` run.
