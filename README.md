# Telco Customer Churn Prediction Pipeline

## 📌 Project Overview
This repository delivers an end-to-end Data Science and Machine Learning pipeline designed to predict customer churn for a telecommunications provider. In subscription-based industries, customer retention is a critical financial driver—acquiring a new subscriber is significantly more expensive than retaining an existing one. 

This project solves this challenge by leveraging predictive modeling to identify high-risk customers, enabling product and marketing teams to execute proactive, targeted retention strategies before revenue leak occurs.

---

## 📂 Architecture & Pipeline Workflow

The project is structured following modular software engineering standards, establishing a sequential data pipeline from source data ingestion to performance validation:

1. **`INGESTA_DE_DATOS.PY` (Data Ingestion)**
   * Manages connection, automated retrieval, and raw storage workflows leveraging the `WA_Fn-UseC_-Telco-Customer-Churn.csv` source dataset.

2. **`EXTRAACCION_Y_LIMPIEZA.PY` (Data Extraction & Cleaning)**
   * Eliminates data anomalies, corrects syntax errors, manages missing values, and enforces strict type casting (such as standardizing text features into proper numerical profiles).
   * Generates the optimized baseline dataset: `data_limpia_churn.csv`.

3. **`churn_analisys.py` (Exploratory Data Analysis)**
   * Conducts deep statistical exploration regarding target distributions and correlates customer behavior attributes.
   * Maps client demographics, billing structures, and service types to establish robust predictive features.

4. **`ENTRENAMIENTO_DECISION_TREE.PY` & `churn_model.py` (Model Training & Optimization)**
   * Implements end-to-end preprocessing pipelines including categorical encoding and feature scaling while addressing class desbalance.
   * Trains and fits tree-based classification models to isolate complex, non-linear churn risk factors.
   * Exports key diagnostic graphs: `curva_roc.png` and `matriz_confusion.png`.

---

## 📊 Performance Evaluation & Business Insights

### 1. Model Discriminatory Power (ROC Curve)
The model achieves an **AUC (Area Under the Curve) of 0.834**, indicating an excellent capacity to separate loyal customers from those at risk of abandonment.

* **Technical Interpretation:** There is an 83.4% probability that a randomly chosen customer who will churn receives a higher risk score from the model than a randomly chosen customer who will stay.
* **Business Benefit:** The steep curve demonstrates high true-positive extraction velocity while maintaining strict boundaries on false-alarm growth.

![ROC Curve](curva_roc.png)

### 2. Confusion Matrix & Commercial KPIs
Evaluating model metrics on the test partition using a baseline decision threshold of 0.5 yielded the following distribution:
* **True Negatives:** 923 | **False Positives:** 110
* **False Negatives:** 185 | **True Positives:** 189

![Confusion Matrix](matriz_confusion.png)

| Metric | Score | Financial & Operational Impact |
| :--- | :---: | :--- |
| **Precision** | **63.2%** | Out of 100 customers flagged by the pipeline as "High Risk", 63 genuinely churn. This ensures retention incentives (promotions, contract discounts) are tightly targeted, protecting profit margins. |
| **Recall (Sensitivity)** | **50.5%** | The pipeline successfully flags and intercepts 50.5% of the total churn volume, acting as an automated safety net for over half of the leaking customer asset base. |
| **Specificity** | **89.3%** | High accuracy in filtering stable users (923 correct classifications), preventing the business from diluting resources or causing unnecessary friction with satisfied customers. |

---

## 🚀 Production Deployment & Next Sprints
To shift the model from a solid technical baseline to an aggressive corporate retention tool, next deployment phases will focus on:
1. **Decision Threshold Optimization:** Tuning the classification cutoff down (e.g., to 0.35 or 0.40) to scale **Recall**. For a telecommunications firm, capturing more churners outweighs the minor operational cost of increased false positives.
2. **Advanced Imbalance Mitigation:** Evaluating SMOTE (Synthetic Minority Over-sampling) algorithms and tuning tree-specific hyperparameters (`class_weight='balanced'`) to optimize feature space extraction on the minority churn class.

---

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Core Libraries:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
* **Data Context:** Telecommunications Subscriber Base
