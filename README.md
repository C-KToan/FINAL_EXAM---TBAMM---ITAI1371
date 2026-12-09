# Telecom Customer Churn Prediction

## Final Machine Learning Project

**Course:** ITAI 1371 – Machine Learning  
**Class Section:** 14599  
**Group:** TBAMM  
**Semester:** Fall 2026

## 1. Project Overview

This project focuses on predicting customer churn in the telecommunications industry using machine learning classification techniques. The primary objective is to identify customers who are likely to discontinue their services based on their demographic information, service subscriptions, account details, and billing information.

This final project extends our midterm project by implementing improved data preprocessing, hyperparameter tuning, model validation, testing, and ensemble learning techniques.

## 2. Dataset

The original dataset contains 7,043 customer records and 21 columns. After applying data cleaning and midterm corrections, 6,043 customer records remained for the final machine learning pipeline.

The target variable is `Churn`:

- `0` — Customer did not churn.
- `1` — Customer churned.

### Dataset Distribution

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 4,230 | 70% |
| Validation | 906 | 15% |
| Testing | 907 | 15% |
| Total | 6,043 | 100% |

After applying SMOTE, the training dataset contains 6,214 records with balanced target classes.

## 3. Data Preprocessing

The following preprocessing techniques were implemented:

- Removal of the customer ID column.
- Removal of records with missing InternetService values.
- Handling missing numerical values using median imputation.
- Handling selected missing categorical values using mode imputation.
- Feature engineering using customer tenure groups.
- One-hot encoding of categorical variables.
- Feature scaling using StandardScaler.
- Stratified training, validation, and testing splits.
- Class balancing using SMOTE on the training dataset only.

Preprocessing parameters were learned from the training dataset and applied to the validation and testing datasets to reduce the risk of data leakage.

## 4. Machine Learning Models

Six classification algorithms were trained, tuned, validated, and tested:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Gradient Boosting Classifier
5. K-Nearest Neighbors Classifier
6. Support Vector Classifier

Hyperparameter selection was performed using validation F1-scores.

## 5. Ensemble Learning

The three best-performing models based on validation F1-score were selected:

- Logistic Regression
- Gradient Boosting
- Support Vector Classifier

Two ensemble approaches were implemented:

### Voting Ensemble

The Voting Ensemble combines the predicted churn probabilities of the three selected models using equal weights.

### Bayesian Ensemble

The Bayesian Ensemble uses a tempered Bayesian model averaging approach. Model weights are calculated using validation log-likelihoods, allowing models with stronger validation performance to contribute more to the final predictions.

| Model | Bayesian Weight |
|---|---:|
| Logistic Regression | 25.23% |
| Gradient Boosting | 57.93% |
| Support Vector Classifier | 16.84% |

## 6. Evaluation Metrics

All six individual models and both ensemble models were evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

Precision, recall, and F1-score are calculated for the positive class (Churn = 1).

Classification reports, confusion matrices, and validation versus testing visualizations are also included in the notebook.

## 7. Final Testing Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7718 | 0.5578 | 0.6805 | 0.6131 | 0.8291 |
| Decision Tree | 0.7696 | 0.5556 | 0.6639 | 0.6049 | 0.8055 |
| Random Forest | 0.7398 | 0.5070 | **0.7552** | 0.6067 | 0.8273 |
| Gradient Boosting | **0.7927** | **0.5993** | 0.6639 | 0.6299 | 0.8301 |
| K-Nearest Neighbors | 0.7200 | 0.4817 | 0.7095 | 0.5738 | 0.7828 |
| Support Vector Classifier | 0.7630 | 0.5428 | 0.6846 | 0.6055 | 0.8204 |
| Voting Ensemble | 0.7894 | 0.5912 | 0.6722 | 0.6291 | 0.8323 |
| Bayesian Ensemble | 0.7894 | 0.5906 | 0.6763 | **0.6306** | **0.8334** |

### Key Findings

- **Highest Accuracy:** Gradient Boosting (79.27%)
- **Highest Precision:** Gradient Boosting (59.93%)
- **Highest Recall:** Random Forest (75.52%)
- **Highest F1-Score:** Bayesian Ensemble (0.6306)
- **Highest ROC-AUC:** Bayesian Ensemble (0.8334)
- **Lowest Overall Performance:** K-Nearest Neighbors

Gradient Boosting achieved the highest testing accuracy, while the Bayesian Ensemble provided the highest F1-score and ROC-AUC. The ensemble demonstrated a slightly better balance between precision and recall.

## 8. Technologies and Libraries

- Python
- Google Colaboratory
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn

## 9. Repository Contents

| File or Directory | Description |
|---|---|
| README.md | Project overview and execution instructions |
| FinalProject_TBAMM_ITAI1371_FinalExport.ipynb | Complete machine learning notebook |
| telco_data.csv | Original customer churn dataset |
| final_results/ | Processed datasets and final model evaluation results |

The `final_results` directory contains:

- `telco_final_train.csv` — Processed training dataset.
- `telco_final_train_balanced.csv` — SMOTE-balanced training dataset.
- `telco_final_validation.csv` — Processed validation dataset.
- `telco_final_test.csv` — Processed testing dataset.
- `final_model_comparison.csv` — Validation and testing metrics for all eight models.

Additional project deliverables include the model comparison report, final project report, presentation deck, and reflection journal.

## 10. How to Run the Project

1. Download or clone this GitHub repository.
2. Open the Jupyter Notebook in Google Colab.
3. Make the original `telco_data.csv` dataset available to the notebook.
4. Update the dataset path in the first code cell if necessary. The current notebook uses a Google Drive path.
5. Run all notebook cells in sequential order.
6. Review the model evaluation results and visualizations.
7. Access the generated CSV files in the `final_results` directory.

The required imbalanced-learn library is installed through the notebook. A fixed random state of 42 is used in the final machine learning pipeline to support reproducibility.

## 11. Conclusion

This project demonstrates the application of machine learning classification and ensemble learning techniques to customer churn prediction.

The final results show that Gradient Boosting achieves the highest classification accuracy, while the Bayesian Ensemble provides a competitive balance between precision, recall, F1-score, and ROC-AUC.

Future improvements may include additional hyperparameter optimization, cross-validation, categorical-aware oversampling, probability calibration, and feature selection.

Machine learning models such as these can help telecommunications companies identify customers at risk of leaving and support more effective customer retention strategies.

---

**TBAMM | ITAI 1371 | Final Machine Learning Project | Fall 2026**
