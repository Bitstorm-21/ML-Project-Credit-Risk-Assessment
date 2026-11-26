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
    '1. LOGISTIC REGRESSION': {
        'file': 'logistic_regression_pipeline.pkl',
        'color': '#1f77b4',
        'slug': 'logistic_regression'
    },
    '2. DECISION TREE CLASSIFIER': {
        'file': 'decision_tree_pipeline.pkl',
        'color': '#ff7f0e',
        'slug': 'decision_tree'
    },
    '3. RANDOM FOREST (BAGGING ENSEMBLE)': {
        'file': 'random_forest_ensemble_pipeline.pkl',
        'color': '#2ca02c',
        'slug': 'random_forest'
    },
    '4. GRADIENT BOOSTING (BOOSTING ENSEMBLE)': {
        'file': 'gradient_boosting_ensemble_pipeline.pkl',
        'color': '#d62728',
        'slug': 'gradient_boosting'
    },
    '5. VOTING CLASSIFIER (SOFT VOTING ENSEMBLE)': {
        'file': 'voting_ensemble_ensemble_pipeline.pkl',
        'color': '#9467bd',
        'slug': 'voting_ensemble'
    }
}

def generate_individual_roc_curve(name, slug, color, y_true, y_proba):
    if y_proba is None:
        return np.nan, None
    
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(7, 5.5))
    plt.plot(fpr, tpr, color=color, lw=2.2, label=f'{name} (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='black', lw=1.5, linestyle='--', label='Random Chance (AUC = 0.5000)')
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=12)
    plt.title(f'ROC Curve - {name}', fontsize=13, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    out_path = os.path.join(REPORTS_DIR, f'roc_curve_{slug}.png')
    plt.savefig(out_path, dpi=250)
    plt.close()

    return auc, out_path

def print_detailed_metrics_for_model(name, slug, color, y_true, y_pred, y_proba=None):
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
    
    # Individual ROC Curve generation
    auc, roc_file = generate_individual_roc_curve(name, slug, color, y_true, y_proba)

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

    print("\nD. STEP 3: ROC Curve & Discrimination Analysis")
    if not np.isnan(auc):
        print(f"  ROC-AUC Score               : {auc:.4f} (Area Under Curve)")
        print(f"  Discrimination Ability      : {'Excellent' if auc >= 0.8 else 'Very Good' if auc >= 0.75 else 'Moderate'}")
        print(f"  Individual ROC Plot Saved   : {roc_file}")
    else:
        print("  ROC-AUC Score               : N/A")
    print("=" * 80 + "\n")

    return {
        'name': name,
        'auc': auc,
        'acc': acc,
        'f1_1': f1_1,
        'recall_1': r1,
        'roc_file': roc_file
    }

def run_all_tests():
    print("*" * 80)
    print("      CREDIT RISK ASSESSMENT - COMPREHENSIVE 5-ALGORITHM EVALUATION & ROC SUITE")
    print("*" * 80)

    x_test_path = os.path.join(DATA_DIR, 'X_test.csv')
    y_test_path = os.path.join(DATA_DIR, 'y_test.csv')

    if not os.path.exists(x_test_path) or not os.path.exists(y_test_path):
        raise FileNotFoundError("Test data files not found in data/ directory. Run train.py first.")

    X_test = pd.read_csv(x_test_path)
    y_test = pd.read_csv(y_test_path).squeeze()
    print(f"Loaded Independent Test Dataset: {len(X_test)} samples (140 Class 0, 60 Class 1)\n")

    summary_list = []
    roc_curves_data = {}

    for name, cfg in MODELS.items():
        model_path = os.path.join(MODELS_DIR, cfg['file'])
        if not os.path.exists(model_path):
            print(f"Warning: {model_path} not found.")
            continue
        pipe = joblib.load(model_path)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, 'predict_proba') else None
        
        res = print_detailed_metrics_for_model(name, cfg['slug'], cfg['color'], y_test, y_pred, y_proba)
        summary_list.append(res)
        
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_curves_data[name] = (fpr, tpr, res['auc'], cfg['color'])

    # Generate Combined 5-Algorithm ROC Curve
    plt.figure(figsize=(9, 6.5))
    for name, (fpr, tpr, auc, color) in roc_curves_data.items():
        plt.plot(fpr, tpr, color=color, lw=2.2, label=f"{name.split('.')[1].strip()} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], color='black', lw=1.5, linestyle='--', label='Random Chance (AUC = 0.5000)')
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=12)
    plt.title('Combined ROC Curves Comparison (All 5 Algorithms)', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    comb_roc_path = os.path.join(REPORTS_DIR, 'all_models_roc_comparison.png')
    plt.savefig(comb_roc_path, dpi=250)
    plt.close()

    # Master ROC Curve Summary Table in Terminal Output
    print("=" * 80)
    print(" 📈 MASTER ROC-AUC COMPARISON TABLE ACROSS ALL 5 ALGORITHMS")
    print("=" * 80)
    print(f" {'Algorithm Name':<42} | {'ROC-AUC':<8} | {'Accuracy':<8} | {'Default Recall':<14} | {'Status'}")
    print("-" * 80)
    for s in sorted(summary_list, key=lambda x: x['auc'], reverse=True):
        tag = "⭐ Champion" if "LOGISTIC" in s['name'] else "Strong" if s['auc'] > 0.75 else "Baseline"
        print(f" {s['name']:<42} | {s['auc']:<8.4f} | {s['acc']*100:<7.2f}% | {s['recall_1']*100:<13.2f}% | {tag}")
    print("=" * 80)
    print(f" Combined 5-Algorithm ROC Curve Saved To: {comb_roc_path}")
    print("=" * 80)

    # Sample applicant inference demo
    print("\n" + "*" * 80)
    print(" [5] INFERENCE ON SAMPLE LOAN APPLICANTS (USING CHAMPION MODEL)")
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
    print(" ALL 5 ALGORITHM ROC CURVES AND METRICS COMPLETED SUCCESSFULLY!")
    print("*" * 80)

if __name__ == '__main__':
    run_all_tests()
