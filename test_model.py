import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

os.makedirs(REPORTS_DIR, exist_ok=True)

MODELS = {
    '1. LOGISTIC REGRESSION': 'logistic_regression_pipeline.pkl',
    '2. DECISION TREE CLASSIFIER': 'decision_tree_pipeline.pkl',
    '3. RANDOM FOREST (BAGGING ENSEMBLE)': 'random_forest_ensemble_pipeline.pkl',
    '4. GRADIENT BOOSTING (BOOSTING ENSEMBLE)': 'gradient_boosting_ensemble_pipeline.pkl',
    '5. VOTING CLASSIFIER (SOFT VOTING ENSEMBLE)': 'voting_ensemble_ensemble_pipeline.pkl'
}

def print_detailed_metrics_for_model(name, y_true, y_pred, y_proba=None):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    
    # Class 0
    p0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    r0 = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_0 = 2 * (p0 * r0) / (p0 + r0) if (p0 + r0) > 0 else 0.0
    sup0 = tn + fp  # 140
    
    # Class 1
    p1 = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r1 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_1 = 2 * (p1 * r1) / (p1 + r1) if (p1 + r1) > 0 else 0.0
    sup1 = fn + tp  # 60
    
    total = sup0 + sup1  # 200
    acc = (tn + tp) / total
    
    # Macro
    macro_p = (p0 + p1) / 2
    macro_r = (r0 + r1) / 2
    macro_f1 = (f1_0 + f1_1) / 2
    
    # Weighted
    wt_p = (sup0 * p0 + sup1 * p1) / total
    wt_r = (sup0 * r0 + sup1 * r1) / total
    wt_f1 = (sup0 * f1_0 + sup1 * f1_1) / total
    
    # Micro
    micro_p = acc
    micro_r = acc
    micro_f1 = acc
    
    auc = roc_auc_score(y_true, y_proba) if y_proba is not None else np.nan

    print("=" * 80)
    print(f"ALGORITHM: {name.upper()}")
    print("=" * 80)
    
    print("\nA. CONFUSION MATRIX:")
    print("                         Predicted: Class 0 (Good)    Predicted: Class 1 (Bad)    Total Actual")
    print(f"Actual: Class 0 (Good)              {tn:<6} (TN)                 {fp:<6} (FP)              {sup0}")
    print(f"Actual: Class 1 (Bad)               {fn:<6} (FN)                 {tp:<6} (TP)               {sup1}")
    print(f"Total Predicted:                    {tn+fn:<6}                      {fp+tp:<6}                   {total}")

    print("\nB. STEP 1: Class-Wise Metrics")
    print("\nClass 0 (Good Credit Risk):")
    print(f"  Precision           : {tn} / ({tn} + {fn}) = {tn} / {tn+fn} = {p0:.4f} ({p0*100:.2f}%)")
    print(f"  Recall (Sensitivity): {tn} / ({tn} + {fp}) = {tn} / {sup0} = {r0:.4f} ({r0*100:.2f}%)")
    print(f"  F1-Score            : 2 * ({p0:.4f} * {r0:.4f}) / ({p0:.4f} + {r0:.4f}) = {f1_0:.4f}")
    print(f"  Support             : {sup0} applicants")

    print("\nClass 1 (Bad Credit Risk / Defaulters):")
    print(f"  Precision           : {tp} / ({tp} + {fp}) = {tp} / {tp+fp} = {p1:.4f} ({p1*100:.2f}%)")
    print(f"  Recall (Sensitivity): {tp} / ({tp} + {fn}) = {tp} / {sup1} = {r1:.4f} ({r1*100:.2f}%)")
    print(f"  F1-Score            : 2 * ({p1:.4f} * {r1:.4f}) / ({p1:.4f} + {r1:.4f}) = {f1_1:.4f}")
    print(f"  Support             : {sup1} applicants")

    print("\nC. STEP 2: Overall Metrics (Micro, Macro, Weighted)")
    print(f"  Overall Accuracy            : ({tn} + {tp}) / {total} = {tn+tp} / {total} = {acc:.4f} ({acc*100:.2f}%)")
    print("\n  Macro Average:")
    print(f"    Macro Precision           : ({p0:.4f} + {p1:.4f}) / 2 = {macro_p:.4f}")
    print(f"    Macro Recall (Sensitivity): ({r0:.4f} + {r1:.4f}) / 2 = {macro_r:.4f}")
    print(f"    Macro F1-Score            : ({f1_0:.4f} + {f1_1:.4f}) / 2 = {macro_f1:.4f}")
    print("\n  Weighted Average:")
    print(f"    Weighted Precision        : [({sup0} * {p0:.4f}) + ({sup1} * {p1:.4f})] / {total} = {wt_p:.4f}")
    print(f"    Weighted Recall           : [({sup0} * {r0:.4f}) + ({sup1} * {r1:.4f})] / {total} = {wt_r:.4f}")
    print(f"    Weighted F1-Score         : [({sup0} * {f1_0:.4f}) + ({sup1} * {f1_1:.4f})] / {total} = {wt_f1:.4f}")
    print("\n  Micro Average:")
    print(f"    Micro Precision = Micro Recall = Micro F1-Score = {micro_p:.4f} ({micro_p*100:.2f}%)")
    if not np.isnan(auc):
        print(f"\n  ROC-AUC Score               : {auc:.4f}")
    print("=" * 80 + "\n")

def run_all_tests():
    print("*" * 80)
    print("          CREDIT RISK ASSESSMENT - COMPREHENSIVE MODEL EVALUATION SUITE")
    print("*" * 80)

    x_test_path = os.path.join(DATA_DIR, 'X_test.csv')
    y_test_path = os.path.join(DATA_DIR, 'y_test.csv')

    if not os.path.exists(x_test_path) or not os.path.exists(y_test_path):
        raise FileNotFoundError("Test data files not found in data/ directory. Run train.py first.")

    X_test = pd.read_csv(x_test_path)
    y_test = pd.read_csv(y_test_path).squeeze()
    print(f"Loaded Independent Test Dataset: {len(X_test)} samples (140 Class 0, 60 Class 1)\n")

    for name, fname in MODELS.items():
        model_path = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(model_path):
            print(f"Warning: {model_path} not found.")
            continue
        pipe = joblib.load(model_path)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, 'predict_proba') else None
        
        print_detailed_metrics_for_model(name, y_test, y_pred, y_proba)

    # Sample applicant inference demo
    print("*" * 80)
    print(" [5] INFERENCE ON SAMPLE LOAN APPLICANTS (USING CHAMPION MODEL: LOGISTIC REGRESSION)")
    print("*" * 80)

    best_model_path = os.path.join(MODELS_DIR, 'best_credit_risk_model.pkl')
    champion_pipe = joblib.load(best_model_path)

    sample_applicants = pd.DataFrame([
        {
            'checking_account_status': 'A14',
            'duration_months': 12,
            'credit_history': 'A32',
            'purpose': 'A43',
            'credit_amount': 1500,
            'savings_account': 'A64',
            'employment_since': 'A75',
            'installment_rate': 2,
            'personal_status_sex': 'A93',
            'other_debtors': 'A101',
            'residence_since': 4,
            'property': 'A121',
            'age_years': 42,
            'other_installment_plans': 'A143',
            'housing': 'A152',
            'existing_credits': 1,
            'job': 'A173',
            'people_liable': 1,
            'telephone': 'A192',
            'foreign_worker': 'A201'
        },
        {
            'checking_account_status': 'A11',
            'duration_months': 48,
            'credit_history': 'A34',
            'purpose': 'A49',
            'credit_amount': 9500,
            'savings_account': 'A61',
            'employment_since': 'A71',
            'installment_rate': 4,
            'personal_status_sex': 'A92',
            'other_debtors': 'A101',
            'residence_since': 1,
            'property': 'A124',
            'age_years': 23,
            'other_installment_plans': 'A141',
            'housing': 'A151',
            'existing_credits': 3,
            'job': 'A171',
            'people_liable': 2,
            'telephone': 'A191',
            'foreign_worker': 'A201'
        }
    ])

    preds = champion_pipe.predict(sample_applicants)
    probas = champion_pipe.predict_proba(sample_applicants)

    for idx, row in sample_applicants.iterrows():
        pred_label = preds[idx]
        risk_str = "GOOD CREDIT RISK (APPROVED)" if pred_label == 0 else "BAD CREDIT RISK (REJECTED / MANUAL AUDIT)"
        print(f"\n--- Applicant #{idx + 1} Profile ---")
        print(f"  Duration: {row['duration_months']} months | Amount: {row['credit_amount']} DM | Age: {row['age_years']}")
        print(f"  Checking: {row['checking_account_status']} | Employment: {row['employment_since']}")
        print(f"  Predicted Class: {pred_label} -> {risk_str}")
        print(f"  Confidence     : Good Risk: {probas[idx][0]*100:.1f}% | Bad Risk: {probas[idx][1]*100:.1f}%")

    print("\n" + "*" * 80)
    print(" ALL TESTS AND MATHEMATICAL CALCULATIONS DISPLAYED SUCCESSFULLY!")
    print("*" * 80)

if __name__ == '__main__':
    run_all_tests()
