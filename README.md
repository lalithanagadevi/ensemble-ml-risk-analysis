# ensemble-ml-risk-analysis # Performance Analysis of Ensemble Machine Learning Models & REST API Deployment

## 📌 Project Overview
This project benchmarks multiple **Ensemble Machine Learning models**—**Random Forest (Bagging)**, **Gradient Boosting**, **AdaBoost**, **XGBoost**, **LightGBM**, and a **Voting Classifier**—on the **UCI Adult Census Income Dataset** (32,561 records) to predict whether an individual's income exceeds $50K/year. 

Beyond predictive accuracy, the study evaluates **AI Model Governance, Interpretability (SHAP)**, and **Computational Trade-offs (Training/Inference Time & Memory)**, followed by deploying the ensemble model as a real-time **Flask REST API**.

---

## ⚙️ End-to-End Pipeline
1. **Data Preprocessing:** Replaced `?` missing tokens with `NaN` and cleaned records, encoded target labels (`LabelEncoder`), applied one-hot encoding (`pd.get_dummies`) to categorical columns, and standardized numerical features (`StandardScaler`).
2. **Model Benchmarking:** Trained 6 ensemble models using an 80/20 train-test split and evaluated them on ROC-AUC, Precision-Recall, and Confusion Matrix metrics.
3. **Explainable AI (SHAP):** Identified top feature drivers (`marital-status`, `age`, `education-num`, `capital-gain`, `hours-per-week`) to ensure transparent, auditable predictions.
4. **REST API Deployment:** Built a `/predict` POST endpoint (`app.py`) using Flask and `joblib` and validated real-time JSON inference via Postman.

---

## 📊 Key Results & Visuals

### 1. Model Performance (ROC-AUC & Precision-Recall)
* **XGBoost, LightGBM, and Voting Classifier** achieved the highest **ROC-AUC score of 0.93**, outperforming standalone Random Forest (0.90) and AdaBoost (0.91).

| ROC Curve Comparison | Precision-Recall Curve |
| :---: | :---: |
| ![ROC Curve](roc_curve.png) | ![PR Curve](pr_curve.png) |

### 2. Voting Classifier Confusion Matrix
* Evaluated on the test set: **4,234 True Negatives**, **1,009 True Positives**, **269 False Positives**, and **521 False Negatives**.

![Confusion Matrix](confusion_matrix.png)

### 3. Model Interpretability & Risk Governance (SHAP)
* SHAP analysis confirmed that **marital status, age, education level, capital gain, and working hours** are the primary drivers of model decisions.

![SHAP Feature Importance](shap_importance.png)

### 4. Computational Efficiency (Latency & Memory)
* **LightGBM** recorded the lowest training time and memory footprint, whereas the **Voting Classifier** required higher training time due to multi-model aggregation while maintaining fast inference.

| Training & Inference Time | Memory Usage vs Dataset Size |
| :---: | :---: |
| ![Time Comparison](time_comparison.png) | ![Memory Usage](memory_usage.png) |

---

## 🚀 Live REST API Testing (Postman)
Tested `POST http://127.0.0` with sample user attributes, returning `200 OK` along with the predicted class (`1`) and probability score (`0.7068`).

![Postman API Test](postman_test.png)

---

## 🛠️ Tech Stack
* **Language & Libraries:** Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM
* **Explainable AI:** SHAP
* **Deployment & Testing:** Flask, Joblib, Postman API
