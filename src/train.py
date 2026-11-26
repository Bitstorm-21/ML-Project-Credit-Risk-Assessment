import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier
)

from src.data_loader import load_data, save_clean_data, TARGET_COL
from src.preprocess import get_preprocessor, prepare_data
from src.evaluate import evaluate_model, print_evaluation_report

def train_and_evaluate_all():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    data_dir = os.path.join(base_dir, 'data')
    reports_dir = os.path.join(base_dir, 'reports')

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    print(">>> 1. Loading dataset...")
    df = load_data()
    save_clean_data(df)

    print(">>> 2. Splitting data into Train (80%) and Test (20%)...")
    X_train, X_test, y_train, y_test = prepare_data(df, test_size=0.2, random_state=42)
    print(f"       Train set size: {X_train.shape[0]} samples")
    print(f"       Test set size : {X_test.shape[0]} samples")

    # Save test set for independent testing
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test
    test_df.to_csv(os.path.join(data_dir, 'test_dataset.csv'), index=False)
    X_test.to_csv(os.path.join(data_dir, 'X_test.csv'), index=False)
    y_test.to_csv(os.path.join(data_dir, 'y_test.csv'), index=False)

    # Base classifiers
    classifiers = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=10,
            class_weight='balanced',
            random_state=42
        ),
        'Random Forest (Ensemble)': RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            class_weight='balanced',
            random_state=42
        ),
        'Gradient Boosting (Ensemble)': GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.08,
            max_depth=4,
            random_state=42
        )
    }

    # Add Voting Classifier Ensemble
    voting_clf = VotingClassifier(
        estimators=[
            ('lr', classifiers['Logistic Regression']),
            ('dt', classifiers['Decision Tree']),
            ('rf', classifiers['Random Forest (Ensemble)'])
        ],
        voting='soft'
    )
    classifiers['Voting Ensemble (Ensemble)'] = voting_clf

    results = []
    trained_pipelines = {}

    print("\n>>> 3. Training & Evaluating Models...")
    for name, clf in classifiers.items():
        print(f"\n---> Training: {name}...")
        preprocessor = get_preprocessor()
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])

        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline

        metrics = evaluate_model(pipeline, X_test, y_test, model_name=name)
        results.append(metrics)
        print_evaluation_report(metrics)

        # Save individual model pipeline .pkl
        file_name = name.lower().replace(' ', '_').replace('(', '').replace(')', '') + '_pipeline.pkl'
        save_path = os.path.join(models_dir, file_name)
        joblib.dump(pipeline, save_path)
        print(f"       Saved: {save_path}")

    # Comparison summary
    summary_df = pd.DataFrame([
        {
            'Model': r['model_name'],
            'Accuracy': f"{r['accuracy']:.4f}",
            'Precision': f"{r['precision']:.4f}",
            'Recall': f"{r['recall']:.4f}",
            'F1-Score': f"{r['f1_score']:.4f}",
            'ROC-AUC': f"{r['roc_auc']:.4f}"
        }
        for r in results
    ])

    summary_csv_path = os.path.join(reports_dir, 'model_comparison.csv')
    summary_df.to_csv(summary_csv_path, index=False)

    print("\n" + "=" * 70)
    print(" MODEL PERFORMANCE SUMMARY")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)

    # Select Best Model based on ROC-AUC / F1-Score
    best_result = max(results, key=lambda x: (x['roc_auc'] + x['f1_score']))
    best_model_name = best_result['model_name']
    best_pipeline = trained_pipelines[best_model_name]

    print(f"\n>>> Best Performing Model Selected: {best_model_name}")
    print(f"    ROC-AUC: {best_result['roc_auc']:.4f} | F1: {best_result['f1_score']:.4f} | Acc: {best_result['accuracy']:.4f}")

    # Save best model to models/best_credit_risk_model.pkl
    best_model_path = os.path.join(models_dir, 'best_credit_risk_model.pkl')
    joblib.dump(best_pipeline, best_model_path)
    print(f">>> Primary Best Model saved to: {best_model_path}")

    # Also save model.pkl in root directory for standard convenience
    root_model_path = os.path.join(base_dir, 'model.pkl')
    joblib.dump(best_pipeline, root_model_path)
    print(f">>> Alias saved to root: {root_model_path}")

    return best_model_name, summary_df

if __name__ == '__main__':
    train_and_evaluate_all()
