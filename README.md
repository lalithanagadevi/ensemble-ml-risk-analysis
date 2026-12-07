# Performance Analysis of Ensemble Machine Learning Models & REST API Deployment

## 📌 Project Overview
Benchmarks 6 **Ensemble ML models** on the UCI Adult Census Income Dataset with SHAP interpretability and a Flask REST API deployment.

## ⚙️ End-to-End Pipeline
1. **Data Preprocessing:** Handled missing values, encoded categorical features, and standardized numerical features.
2. **Model Benchmarking:** Evaluated 6 ensemble models using ROC-AUC, Precision-Recall, and Confusion Matrices.
3. **Explainable AI (SHAP):** Analyzed key predictive drivers.
4. **REST API Deployment:** Built a `/predict` POST endpoint via Flask and `joblib`.

## 📊 Key Results & Visuals
* **Top Performers:** XGBoost, LightGBM, and the Voting Classifier led with a **0.93 ROC-AUC**.
* **Visualizations:** Includes ROC curves, PR curves, Confusion Matrices, SHAP importance plots, and Postman test outputs.

## 🛠️ Tech Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, SHAP, Flask, Joblib, Postman.
