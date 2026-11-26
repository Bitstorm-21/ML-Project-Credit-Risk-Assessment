import os
import pandas as pd

COLUMN_NAMES = [
    'checking_account_status',
    'duration_months',
    'credit_history',
    'purpose',
    'credit_amount',
    'savings_account',
    'employment_since',
    'installment_rate',
    'personal_status_sex',
    'other_debtors',
    'residence_since',
    'property',
    'age_years',
    'other_installment_plans',
    'housing',
    'existing_credits',
    'job',
    'people_liable',
    'telephone',
    'foreign_worker',
    'credit_risk'  # 1 = Good, 2 = Bad
]

NUMERICAL_FEATURES = [
    'duration_months',
    'credit_amount',
    'installment_rate',
    'residence_since',
    'age_years',
    'existing_credits',
    'people_liable'
]

CATEGORICAL_FEATURES = [
    'checking_account_status',
    'credit_history',
    'purpose',
    'savings_account',
    'employment_since',
    'personal_status_sex',
    'other_debtors',
    'property',
    'other_installment_plans',
    'housing',
    'job',
    'telephone',
    'foreign_worker'
]

TARGET_COL = 'credit_risk'

LABEL_MAPPING = {
    0: "Good Credit Risk (Low Risk)",
    1: "Bad Credit Risk (High Risk)"
}

def load_data(data_path=None):
    """
    Loads German Credit dataset from the specified path or default project path.
    Converts target:
      1 (Good) -> 0 (Good Credit Risk)
      2 (Bad)  -> 1 (Bad Credit Risk)
    """
    if data_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_path = os.path.join(base_dir, 'statlog+german+credit+data', 'german.data')

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at: {data_path}")

    df = pd.read_csv(data_path, sep=r'\s+', names=COLUMN_NAMES)
    
    # Target conversion: 1 (Good) -> 0, 2 (Bad) -> 1
    df[TARGET_COL] = df[TARGET_COL].map({1: 0, 2: 1})
    
    return df

def save_clean_data(df, output_path=None):
    if output_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_path = os.path.join(base_dir, 'data', 'german_credit_cleaned.csv')
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[DataLoader] Cleaned dataset saved to: {output_path}")

if __name__ == '__main__':
    data = load_data()
    print("Dataset loaded successfully!")
    print(f"Shape: {data.shape}")
    print("Target distribution:\n", data[TARGET_COL].value_counts())
    save_clean_data(data)
