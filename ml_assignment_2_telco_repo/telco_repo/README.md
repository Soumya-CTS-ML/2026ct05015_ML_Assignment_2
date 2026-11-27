# Customer Churn Prediction — Kaggle Telco Customer Churn Dataset

## Problem Statement
Telecom companies lose revenue every time a customer cancels their service, and winning back a lost customer is far more expensive than keeping an existing one. The objective of this project is to build, train, and compare five supervised machine learning classification models—**Logistic Regression**, **Decision Tree Classifier**, **K-Nearest Neighbors (kNN)**, **Gaussian Naive Bayes**, and **Random Forest (Ensemble)**—to predict whether a customer will churn (`Churn`: `1` = `"Yes"`, `0` = `"No"`) from account, service and billing information, so that retention offers can be targeted at the customers most likely to leave.

---

## Dataset Description
- **Dataset:** Telco Customer Churn (`Telco-Customer-Churn.csv`, stored as `data/telco_customer_churn.csv`)
- **Source:** Kaggle — `blastchar/telco-customer-churn`
- **Why Selected:** Contains **7,043 rows** and **21 columns** (19 input features + 1 customer ID + 1 binary target), exceeding the assignment's minimums of 1,000 instances and 12 features. It is a realistic business problem with a mix of numeric and categorical features, **hidden missing values** (blank text in `TotalCharges`) and a clear **class imbalance**, so every preprocessing requirement is genuinely exercised.
- **Duplicate Handling:** The `customerID` column is a unique identifier with no predictive value, so it was dropped. After that, **22** rows were exact duplicates of another customer's feature values and were removed prior to splitting, leaving **7,021** records (`X_train`: 5,616 rows; `X_test`: 1,405 rows exported to `test_data.csv`).
- **Target Variable (`Churn`):** Mapped `"No"` → `0` and `"Yes"` → `1` (`1` = customer left; this is the positive class for Precision, Recall and F1)
- **Feature Types:**
  - **Numerical features (4):** `tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen` (0/1 flag).
  - **Categorical features (15):** `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.
- **Missing Values & Preprocessing:** `TotalCharges` is stored as text and contains **11** blank entries (0.16%) that Python does not report as missing; all 11 belong to brand-new customers with `tenure = 0`. Blank strings were converted to `NaN` and `TotalCharges` to a numeric type. A leak-free `ColumnTransformer` inside each model `Pipeline`, fitted strictly on `X_train`, applies `SimpleImputer(strategy="median")` (+ `StandardScaler()` for Logistic Regression and kNN only) to numerical features and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` to categorical features. Scaling is skipped for Decision Tree, Random Forest and Gaussian Naive Bayes. The split is a stratified 80:20 train-test split (`random_state=5132`).
- **Class Distribution:** Class `0` (`No`, stayed) has **5,174** instances (**73.46%**) and class `1` (`Yes`, churned) has **1,869** instances (**26.54%**) in the raw data (imbalance ratio **2.77**). Stratified splitting preserves the ratio: **26.44%** churn in train and **26.48%** in test (372 churners among the 1,405 test customers).

---

## GitHub Repository Link
- **Repository URL:** `https://github.com/Soumya-CTS-ML/2026ct05015_ML_Assignment_2.git`
- **Expected Structure:**
  ```text
  project-folder/
  ├── ML_Assignment_2_Telco_Churn.ipynb
  ├── requirements.txt
  ├── README.md
  ├── test_data.csv
  ├── data/
  │   └── telco_customer_churn.csv
  ├── model/
  │   ├── logistic_regression.ipynb
  │   ├── decision_tree.ipynb
  │   ├── k_nearest_neighbors.ipynb
  │   ├── naive_bayes.ipynb
  │   └── random_forest.ipynb
  └── results/
      ├── metrics_comparison.csv
      ├── metrics_bar_chart.png
      ├── metrics_heatmap.png
      ├── roc_comparison.png
      ├── confusion_matrices.png
      └── class_distribution.png
  ```

---

## Execution Instructions
1. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `ML_Assignment_2_Telco_Churn.ipynb` in Jupyter Notebook, JupyterLab, Google Colab or the BITS Virtual Lab (`SEED = 5132`; use **Restart & Run All**). Keep `data/telco_customer_churn.csv` next to the notebook, or change `CSV_PATH` in the first code cell.
3. The notebook examines missing values and class balance, removes duplicates, creates the stratified 80:20 split, saves `test_data.csv`, trains all five model pipelines, prints the comparison table, and generates the evaluation charts in `results/`.
4. Each notebook in `model/` is self-contained for one model and reproduces that model's row of the table; set `SAVE_PIPELINES = True` in any of them to also save the fitted pipeline with `joblib`.

---

## Model Configurations & Evaluation Metrics Comparison Table
Configurations: Logistic Regression (`C=0.5`, `class_weight="balanced"`, `max_iter=3000`, scaled inputs) · Decision Tree (`max_depth=6`, `min_samples_leaf=25`, `class_weight="balanced"`) · kNN (`k=25`, scaled inputs) · Gaussian Naive Bayes (`var_smoothing=1e-6`) · Random Forest (`n_estimators=400`, `max_depth=10`, `min_samples_leaf=3`, `class_weight="balanced_subsample"`). AUC uses predicted churn probabilities; Precision, Recall and F1 are for the churn class (`1`); the decision threshold is 0.5. All metrics are computed on the 1,405-row hold-out test set.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7466 | 0.8431 | 0.5137 | 0.8091 | 0.6284 | 0.4772 |
| Decision Tree | 0.7146 | 0.8250 | 0.4772 | 0.8172 | 0.6026 | 0.4386 |
| kNN | 0.7957 | 0.8334 | 0.6261 | 0.5672 | 0.5952 | 0.4600 |
| Naive Bayes | 0.7516 | 0.7882 | 0.5254 | 0.6398 | 0.5770 | 0.4075 |
| Random Forest (Ensemble) | 0.7808 | 0.8458 | 0.5635 | 0.7634 | 0.6484 | 0.5064 |

---

## Graph Representation (Visualizations)
- **Grouped Bar Chart (`results/metrics_bar_chart.png`):** Compares `Accuracy`, `AUC`, `Precision`, `Recall`, `F1`, and `MCC` across all five classification models.
- **Metric Heatmap (`results/metrics_heatmap.png`):** All 30 metric values in one view.
- **ROC Curves (`results/roc_comparison.png`):** True Positive Rate against False Positive Rate with the AUC of each model relative to a random classifier baseline.
- **Confusion Matrices (`results/confusion_matrices.png`)** and **Class Distribution / Churn by Contract (`results/class_distribution.png`)** support the observations below.

![Metrics bar chart](results/metrics_bar_chart.png)
![ROC curves](results/roc_comparison.png)
![Metrics heatmap](results/metrics_heatmap.png)
![Confusion matrices](results/confusion_matrices.png)
![Class distribution](results/class_distribution.png)

---

## Observations on Model Performance

| ML Model Name | Observation about model performance |
| :--- | :--- |
| Logistic Regression | Strong ranking quality (**AUC = 0.8431**) and high sensitivity (**Recall = 0.8091**): it catches 301 of the 372 churners. With `class_weight="balanced"` it trades Precision (**0.5137**) and Accuracy (**0.7466**) for recall, flagging 586 customers as likely churners (285 false alarms), with **F1 = 0.6284** and **MCC = 0.4772**. A simple linear model is very competitive on this mostly categorical data. |
| Decision Tree | Highest **Recall (0.8172)**, catching 304 churners, but the lowest **Precision (0.4772)**, **Accuracy (0.7146)** and second-lowest **MCC (0.4386)** because it raises the most false alarms (333). Limiting `max_depth=6` and `min_samples_leaf=25` keeps it from overfitting, yet a single tree's coarse leaf probabilities trail the ensemble on **AUC (0.8250)**. |
| kNN | Records the highest **Accuracy (0.7957)** and **Precision (0.6261)** but the lowest **Recall (0.5672)**: it misses 161 of 372 churners. kNN has no class weighting, so with a 73/27 split its neighbourhood votes lean towards the majority "stay" class, which lifts accuracy but limits **F1 (0.5952)** and **MCC (0.4600)**. |
| Naive Bayes | Lowest **AUC (0.7882)**, **F1 (0.5770)** and **MCC (0.4075)**. Its independence assumption is a poor fit for the one-hot columns, which are strongly dependent (for example, every internet add-on column repeats the "No internet service" information), so the probabilities it produces are unreliable. It still reaches **Recall = 0.6398**. |
| Random Forest (Ensemble) | Best overall balance: first in **AUC (0.8458)**, **F1 (0.6484)** and **MCC (0.5064)**, with **Recall = 0.7634** (284 of 372 churners caught) and **Accuracy = 0.7808**. Averaging 400 regularised trees with `class_weight="balanced_subsample"` captures non-linear feature interactions while reducing variance. |
| Overall Winner for your dataset? | **Random Forest (Ensemble)** is the overall winner because it has the highest **MCC (0.5064)**, **F1 Score (0.6484)** and **AUC (0.8458)** on imbalanced data while keeping recall at **0.7634**. Its AUC lead over Logistic Regression is small (0.0027), so the two are close on ranking quality; kNN's higher accuracy comes at the cost of missing many churners. Accuracy alone is misleading here, since always predicting "stay" would score about 0.735. Results come from a single seeded split at the default 0.5 threshold. |
