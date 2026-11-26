# Credit Risk Assessment (Machine Learning Project)

**Semester:** 5th Semester ML Project  
**Task:** Categorize loan applicants into risk groups based on financial and demographic attributes.  
**Dataset:** German Credit Dataset (Statlog)  
**Algorithms Applied:** Logistic Regression, Decision Tree, and Ensemble Learning (Random Forest, Gradient Boosting, and Voting Classifier).

---

## 📌 Project Overview

Financial institutions face significant financial loss when loan applicants default. The objective of this project is to build an end-to-end Machine Learning pipeline to assess the creditworthiness of loan applicants and classify them into risk categories:
- **Good Credit Risk (Class 0):** Low risk of default (Eligible for loan approval).
- **Bad Credit Risk (Class 1):** High risk of default (Requires rejection or manual audit).

The project implements data preprocessing, handles categorical encodings & scaling, trains multiple models, compares performance metrics (Accuracy, Precision, Recall, F1-Score, and ROC-AUC), exports the champion model to `.pkl` files, and provides a comprehensive test suite for evaluating unseen borrowers.

---

## 📂 Project Structure

```text
D:\5th Semester\ML\ML Project\
├── data\
│   ├── german_credit_cleaned.csv         # Cleaned preprocessed dataset
│   ├── test_dataset.csv                  # 20% stratified test dataset
│   ├── X_test.csv                        # Test features
│   └── y_test.csv                        # Test ground truth labels
├── models\
│   ├── best_credit_risk_model.pkl        # Champion model pipeline (Preprocess + Classifier)
│   ├── logistic_regression_pipeline.pkl
│   ├── decision_tree_pipeline.pkl
│   ├── random_forest_ensemble_pipeline.pkl
│   ├── gradient_boosting_ensemble_pipeline.pkl
│   └── voting_ensemble_ensemble_pipeline.pkl
├── notebooks\
│   └── Credit_Risk_Assessment.ipynb      # Interactive Jupyter notebook
├── reports\
│   ├── model_comparison.csv              # Metrics comparison table
│   ├── confusion_matrix.png              # Confusion matrix heatmap
│   └── roc_curve.png                     # Receiver Operating Characteristic curve
├── src\
│   ├── __init__.py
│   ├── data_loader.py                    # Dataset loading & column definitions
│   ├── preprocess.py                     # StandardScaler & OneHotEncoder pipeline
│   ├── train.py                          # Training & model serialization
│   └── evaluate.py                       # Evaluation metrics & reports
├── statlog+german+credit+data\           # Original dataset folder
│   ├── german.data
│   └── german.doc
├── model.pkl                             # Top-level champion model bundle (.pkl)
├── test_model.py                         # Test suite for evaluating the .pkl model
├── predict.py                            # CLI tool for single borrower prediction
├── run_project.py                        # One-click master runner
├── requirements.txt                      # Project dependencies
└── README.md                             # Documentation
```

---

## 📊 Dataset Attributes

The dataset comprises **1000 loan applicants** with **20 input attributes** (7 numerical, 13 categorical):

| Attribute Group | Features Included |
| :--- | :--- |
| **Financial Status** | Checking account balance, Savings account balance, Credit amount, Installment rate |
| **Credit History** | Previous credit repayment track record, Number of existing credits |
| **Demographics** | Age, Personal status & gender, Housing status, Residence duration |
| **Employment** | Present employment duration, Job category, Liability for dependents |
| **Loan Specifics** | Loan duration (months), Purpose (car, furniture, business, education, etc.) |

---

## ⚙️ Installation & Setup

1. **Activate Python environment** (Python 3.10+ recommended):
   ```bash
   cd "D:\5th Semester\ML\ML Project"
   ```

2. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 How to Run the Project

### Option 1: One-Click Execution (Recommended)
Runs training, saves `.pkl`, generates evaluation plots, and executes all test suites:
```bash
python run_project.py
```

### Option 2: Train the Models & Export `.pkl`
```bash
python -m src.train
```

### Option 3: Test the Saved `.pkl` Model
Loads `models/best_credit_risk_model.pkl`, computes test metrics, prints classification report, plots confusion matrix & ROC curve, and tests sample applicants:
```bash
python test_model.py
```

### Option 4: Predict for a Single Loan Applicant
```bash
python predict.py --duration 12 --amount 2500 --age 32
```

### Option 5: Interactive Jupyter Notebook
Open and run cells in `notebooks/Credit_Risk_Assessment.ipynb`:
```bash
jupyter notebook notebooks/Credit_Risk_Assessment.ipynb
```

---

## 📈 Model Comparison & Results

Evaluated on an independent stratified test split (200 applicants: 140 Good Risk, 60 Bad Risk):

| Model | Accuracy | Precision | Recall (Bad Risk) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **75.00%** | **0.5581** | **0.8000** | **0.6575** | **0.8058** |
| Decision Tree | 57.00% | 0.3774 | 0.6667 | 0.4819 | 0.5990 |
| Random Forest (Ensemble) | 71.00% | 0.5125 | 0.6833 | 0.5857 | 0.7981 |
| Gradient Boosting (Ensemble) | 77.50% | 0.6596 | 0.5167 | 0.5794 | 0.7854 |
| Voting Classifier (Ensemble) | 69.50% | 0.4943 | 0.7167 | 0.5850 | 0.7557 |

### Key Observations:
- **Logistic Regression** achieved the highest **ROC-AUC (0.8058)** and highest **Recall for default risk (80.00%)**, identifying 48 out of 60 bad risk applicants while maintaining strong overall accuracy (75.00%). In credit scoring, high recall on default risk is critical to minimize non-performing loans (NPLs).
- **Gradient Boosting** achieved the highest overall accuracy (77.50%) and precision (65.96%).
- The final champion model pipeline with complete preprocessing was serialized to both `models/best_credit_risk_model.pkl` and `model.pkl`.
