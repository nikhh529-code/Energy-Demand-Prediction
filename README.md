An end-to-end Machine Learning regression project that predicts building energy consumption (EnergyConsumption) from environmental and operational features, packaged with an interactive Streamlit web application.

Live Demo

Streamlit App: https://energy-demand-prediction-6wtv6utkbdupmz97evkeu6.streamlit.app/

Dataset Overview
Source file: Energy_consumption.csv (1,000 hourly records × 11 columns, 2022-01-01 to 2022-02-11)
Target: EnergyConsumption (mean 77.06, std 8.14, range 53.26 – 99.20)
Features: Temperature, Humidity, SquareFootage, Occupancy, HVACUsage, LightingUsage, RenewableEnergy, DayOfWeek, Holiday
Key EDA Findings: Temperature (r = +0.70), HVACUsage (r = +0.29), and Occupancy (r = +0.19) are the strongest drivers of energy demand.
Machine Learning Pipeline
Data Inspection & EDA: Checked distributions, missing values (0), duplicates (0), correlations, and operational state boxplots using pandas, matplotlib, and seaborn.
Leakage-Safe Preprocessing: Built a scikit-learn ColumnTransformer inside a Pipeline using SimpleImputer + StandardScaler for numeric features and SimpleImputer + OneHotEncoder(drop="if_binary", handle_unknown="ignore") for categorical features.
Model Selection & Tuning: Benchmarked multiple regression models (LinearRegression, Ridge, Lasso, ElasticNet, SVR, RandomForestRegressor, GradientBoostingRegressor) using 5-fold cross-validation and tuned top candidates with GridSearchCV.
Best Model: Tuned Ridge Regression (alpha=10.0) achieved the lowest 5-fold CV RMSE (5.0962), outperforming unregularized LinearRegression (5.1022) and GradientBoostingRegressor (5.1603).
Model Persistence: Saved the complete preprocessing + estimator Pipeline to best_energy_demand_model.joblib via joblib.
Project Structure

├── Energy_consumption.csv          # Input dataset
├── energy_demand_prediction.py     # Training, evaluation & model export script
├── best_energy_demand_model.joblib # Saved scikit-learn Pipeline
├── streamlit_app.py                # Interactive Streamlit frontend (single & batch CSV)
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation


Run Locally

# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Retrain the model
python energy_demand_prediction.py

# 3. Launch the Streamlit app
streamlit run streamlit_app.py


Tech Stack
Data & Visualization: pandas, numpy, matplotlib, seaborn
Machine Learning: scikit-learn, joblib
Frontend & Deployment: streamlit, GitHub, Streamlit Community Cloud
