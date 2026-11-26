import os
import argparse
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_credit_risk_model.pkl')

DEFAULT_SAMPLE = {
    'checking_account_status': 'A12',
    'duration_months': 24,
    'credit_history': 'A32',
    'purpose': 'A40',
    'credit_amount': 2500,
    'savings_account': 'A62',
    'employment_since': 'A73',
    'installment_rate': 2,
    'personal_status_sex': 'A93',
    'other_debtors': 'A101',
    'residence_since': 2,
    'property': 'A122',
    'age_years': 30,
    'other_installment_plans': 'A143',
    'housing': 'A152',
    'existing_credits': 1,
    'job': 'A173',
    'people_liable': 1,
    'telephone': 'A191',
    'foreign_worker': 'A201'
}

def predict_single(applicant_data=None, model_path=MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    pipeline = joblib.load(model_path)

    if applicant_data is None:
        applicant_data = DEFAULT_SAMPLE

    df_input = pd.DataFrame([applicant_data])
    pred = pipeline.predict(df_input)[0]
    
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(df_input)[0]
        good_prob, bad_prob = probs[0], probs[1]
    else:
        good_prob, bad_prob = None, None

    risk_label = "Good Credit Risk (Low Risk)" if pred == 0 else "Bad Credit Risk (High Risk)"
    decision = "APPROVE LOAN" if pred == 0 else "REJECT / MANUAL RISK REVIEW"

    print("\n" + "=" * 60)
    print(" LOAN APPLICANT RISK PREDICTION")
    print("=" * 60)
    for k, v in applicant_data.items():
        print(f"  {k:<26}: {v}")
    print("-" * 60)
    print(f" Predicted Class : {pred} ({risk_label})")
    if good_prob is not None:
        print(f" Confidence      : Low Risk: {good_prob*100:.1f}% | High Risk: {bad_prob*100:.1f}%")
    print(f" Recommendation  : {decision}")
    print("=" * 60 + "\n")

    return {
        'prediction': int(pred),
        'risk_label': risk_label,
        'decision': decision,
        'probability_good': float(good_prob) if good_prob is not None else None,
        'probability_bad': float(bad_prob) if bad_prob is not None else None
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict Credit Risk for a Loan Applicant")
    parser.add_argument('--duration', type=int, default=24, help='Duration in months')
    parser.add_argument('--amount', type=int, default=2500, help='Credit amount in DM')
    parser.add_argument('--age', type=int, default=30, help='Age in years')
    args = parser.parse_args()

    sample = DEFAULT_SAMPLE.copy()
    sample['duration_months'] = args.duration
    sample['credit_amount'] = args.amount
    sample['age_years'] = args.age

    predict_single(sample)
