"""
Master Project Runner: Credit Risk Assessment
Runs end-to-end pipeline:
  1. Data Loading & Cleaning
  2. Training All Models (Logistic Regression, Decision Tree, Ensemble Models)
  3. Model Comparison & Best Model Selection
  4. Saving Trained Pipelines as .pkl files
  5. Testing on Independent Test Set & Generating Evaluation Plots
"""

import sys
from src.train import train_and_evaluate_all
from test_model import test_model

def main():
    print("*" * 80)
    print("   CREDIT RISK ASSESSMENT MACHINE LEARNING PROJECT PIPELINE")
    print("*" * 80)
    
    # Step 1: Train & Export Models
    print("\n>>> STAGE 1: TRAINING & MODEL PERSISTENCE")
    best_model_name, summary_df = train_and_evaluate_all()

    # Step 2: Testing Suite
    print("\n>>> STAGE 2: TESTING MODEL WITH INDEPENDENT TEST SET & INFERENCE")
    test_model()

    print("\n" + "*" * 80)
    print("   PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
    print(f"   Selected Champion Model: {best_model_name}")
    print("   Pickle files created in: ./models/ and ./model.pkl")
    print("   Evaluation plots saved in: ./reports/")
    print("*" * 80)

if __name__ == '__main__':
    main()
