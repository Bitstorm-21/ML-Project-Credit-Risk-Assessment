import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_credit_risk_model.pkl')
DATA_DIR = os.path.join(BASE_DIR, 'data')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

os.makedirs(REPORTS_DIR, exist_ok=True)

def test_model():
    print("=" * 70)
    print("          CREDIT RISK ASSESSMENT - MODEL TESTING SUITE")
    print("=" * 70)

    # 1. Load trained .pkl model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model .pkl not found at: {MODEL_PATH}")

    print(f"\n[1] Loading trained model from: {MODEL_PATH}")
    pipeline = joblib.load(MODEL_PATH)
    classifier_name = type(pipeline.named_steps['classifier']).__name__
    print(f"    Loaded Pipeline successfully! Classifier: {classifier_name}")

    # 2. Load test set
    x_test_path = os.path.join(DATA_DIR, 'X_test.csv')
    y_test_path = os.path.join(DATA_DIR, 'y_test.csv')

    if not os.path.exists(x_test_path) or not os.path.exists(y_test_path):
        raise FileNotFoundError("Test data files not found in data/ directory. Run train.py first.")

    X_test = pd.read_csv(x_test_path)
    y_test = pd.read_csv(y_test_path).squeeze()
    print(f"\n[2] Loaded test data: {X_test.shape[0]} test samples, {X_test.shape[1]} features.")

    # 3. Model Evaluation on Test Data
    print("\n[3] Running inference on test dataset...")
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 50)
    print("         TEST SET PERFORMANCE METRICS")
    print("=" * 50)
    print(f" Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f" Precision: {prec:.4f}")
    print(f" Recall   : {rec:.4f}")
    print(f" F1-Score : {f1:.4f}")
    if not np.isnan(auc):
        print(f" ROC-AUC  : {auc:.4f}")

    print("\nDetailed Classification Report:")
    target_names = ['Good Risk (Low)', 'Bad Risk (High)']
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("Confusion Matrix:")
    print("                  Predicted: Good (0)    Predicted: Bad (1)")
    print(f" Actual: Good (0)       {cm[0][0]:<15}      {cm[0][1]:<15}")
    print(f" Actual: Bad  (1)       {cm[1][0]:<15}      {cm[1][1]:<15}")

    # 4. Generate Visualizations (Confusion Matrix & ROC Curve)
    try:
        # Confusion Matrix Heatmap
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Good Risk (0)', 'Bad Risk (1)'],
                    yticklabels=['Good Risk (0)', 'Bad Risk (1)'])
        plt.title(f'Confusion Matrix - {classifier_name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('Actual Label')
        plt.tight_layout()
        cm_path = os.path.join(REPORTS_DIR, 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=200)
        plt.close()
        print(f"\n[4] Saved Confusion Matrix plot to: {cm_path}")

        # ROC Curve
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            plt.figure(figsize=(6, 5))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - {classifier_name}')
            plt.legend(loc="lower right")
            plt.tight_layout()
            roc_path = os.path.join(REPORTS_DIR, 'roc_curve.png')
            plt.savefig(roc_path, dpi=200)
            plt.close()
            print(f"    Saved ROC Curve plot to: {roc_path}")
    except Exception as e:
        print(f"    Note: Visualization plotting skipped ({e})")

    # 5. Testing with Custom Sample Loan Applicants
    print("\n" + "=" * 70)
    print(" [5] TESTING INFERENCE ON SAMPLE LOAN APPLICANTS")
    print("=" * 70)

    sample_applicants = pd.DataFrame([
        {
            # Profile 1: Prime borrower, healthy savings, stable employment, low amount
            'checking_account_status': 'A14',  # no checking account / safe
            'duration_months': 12,
            'credit_history': 'A32',          # existing credits paid duly
            'purpose': 'A43',                 # radio/television
            'credit_amount': 1500,
            'savings_account': 'A64',         # >= 1000 DM
            'employment_since': 'A75',        # >= 7 years
            'installment_rate': 2,
            'personal_status_sex': 'A93',     # male : single
            'other_debtors': 'A101',          # none
            'residence_since': 4,
            'property': 'A121',               # real estate
            'age_years': 42,
            'other_installment_plans': 'A143',# none
            'housing': 'A152',                # own
            'existing_credits': 1,
            'job': 'A173',                    # skilled employee
            'people_liable': 1,
            'telephone': 'A192',              # registered
            'foreign_worker': 'A201'
        },
        {
            # Profile 2: High risk applicant, negative checking, critical debt, large loan
            'checking_account_status': 'A11',  # < 0 DM
            'duration_months': 48,
            'credit_history': 'A34',          # critical account / other credits
            'purpose': 'A49',                 # business
            'credit_amount': 9500,
            'savings_account': 'A61',         # < 100 DM
            'employment_since': 'A71',        # unemployed
            'installment_rate': 4,
            'personal_status_sex': 'A92',     # female : divorced/married
            'other_debtors': 'A101',          # none
            'residence_since': 1,
            'property': 'A124',               # unknown / no property
            'age_years': 23,
            'other_installment_plans': 'A141',# bank
            'housing': 'A151',                # rent
            'existing_credits': 3,
            'job': 'A171',                    # unemployed / unskilled
            'people_liable': 2,
            'telephone': 'A191',              # none
            'foreign_worker': 'A201'
        }
    ])

    preds = pipeline.predict(sample_applicants)
    probas = pipeline.predict_proba(sample_applicants) if hasattr(pipeline, "predict_proba") else None

    for idx, row in sample_applicants.iterrows():
        pred_label = preds[idx]
        risk_str = "GOOD CREDIT RISK (LOW RISK - APPROVED)" if pred_label == 0 else "BAD CREDIT RISK (HIGH RISK - REJECTED / REVIEW)"
        good_prob = probas[idx][0] * 100 if probas is not None else 0.0
        bad_prob = probas[idx][1] * 100 if probas is not None else 0.0

        print(f"\n--- Applicant #{idx + 1} Profile ---")
        print(f"  Duration: {row['duration_months']} months | Amount: {row['credit_amount']} DM | Age: {row['age_years']}")
        print(f"  Checking Account: {row['checking_account_status']} | Employment: {row['employment_since']}")
        print(f"  Predicted Class : {pred_label} -> {risk_str}")
        if probas is not None:
            print(f"  Probabilities   : Good Risk: {good_prob:.1f}% | Bad Risk: {bad_prob:.1f}%")

    print("\n" + "=" * 70)
    print(" ALL TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == '__main__':
    test_model()
