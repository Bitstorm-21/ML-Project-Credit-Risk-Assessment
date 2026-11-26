import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score

base_dir = r'D:\5th Semester\ML\ML Project'
data_dir = os.path.join(base_dir, 'data')
reports_dir = os.path.join(base_dir, 'reports')
models_dir = os.path.join(base_dir, 'models')

os.makedirs(reports_dir, exist_ok=True)

X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv'))
y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).squeeze()

models = {
    'Logistic Regression': 'logistic_regression_pipeline.pkl',
    'Decision Tree': 'decision_tree_pipeline.pkl',
    'Random Forest': 'random_forest_ensemble_pipeline.pkl',
    'Gradient Boosting': 'gradient_boosting_ensemble_pipeline.pkl',
    'Voting Ensemble': 'voting_ensemble_ensemble_pipeline.pkl'
}

loaded_models = {}
probas = {}
cms = {}
reports = {}

for name, fname in models.items():
    pipe = joblib.load(os.path.join(models_dir, fname))
    loaded_models[name] = pipe
    y_pred = pipe.predict(X_test)
    cms[name] = confusion_matrix(y_test, y_pred)
    reports[name] = classification_report(y_test, y_pred, digits=2)
    if hasattr(pipe, 'predict_proba'):
        probas[name] = pipe.predict_proba(X_test)[:, 1]
    else:
        probas[name] = None

print("=" * 60)
print("CLASSIFICATION REPORTS MATCHING YOUR FORMAT:")
print("=" * 60)
for name in models.keys():
    print(f"{name}:")
    print(reports[name])

# 1. Generate INDIVIDUAL ROC Curves for each model (sabka alag alag)
colors = {
    'Logistic Regression': '#1f77b4',
    'Decision Tree': '#ff7f0e',
    'Random Forest': '#2ca02c',
    'Gradient Boosting': '#d62728',
    'Voting Ensemble': '#9467bd'
}

for name, y_p in probas.items():
    if y_p is not None:
        fpr, tpr, _ = roc_curve(y_test, y_p)
        auc = roc_auc_score(y_test, y_p)

        plt.figure(figsize=(7, 5.5))
        plt.plot(fpr, tpr, color=colors.get(name, 'blue'), lw=2.2, label=f'{name} (AUC = {auc:.2f})')
        plt.plot([0, 1], [0, 1], color='black', lw=1.5, linestyle='--', label='Random Chance')
        plt.xlim([-0.02, 1.02])
        plt.ylim([-0.02, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - {name}', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()

        clean_slug = name.lower().replace(' ', '_')
        save_path = os.path.join(reports_dir, f'roc_curve_{clean_slug}.png')
        plt.savefig(save_path, dpi=250)
        plt.close()
        print(f"Saved individual ROC curve: {save_path}")

# 2. Side-by-side Confusion Matrices matching Image 2 style
main_3 = ['Logistic Regression', 'Decision Tree', 'Random Forest']
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for i, name in enumerate(main_3):
    cm = cms[name]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=True,
                xticklabels=['0', '1'], yticklabels=['0', '1'],
                annot_kws={'size': 11})
    axes[i].set_title(name, fontsize=13)
    axes[i].set_xlabel('Predicted', fontsize=11)
    axes[i].set_ylabel('Actual', fontsize=11)

plt.tight_layout()
cm3_path = os.path.join(reports_dir, 'confusion_matrices_side_by_side.png')
plt.savefig(cm3_path, dpi=250)
plt.close()
print(f"Saved 3-model side-by-side Confusion Matrix: {cm3_path}")

# 3. All 5 models side-by-side Confusion Matrices
fig, axes = plt.subplots(1, 5, figsize=(22, 4.2))
for i, (name, cm) in enumerate(cms.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=True,
                xticklabels=['0', '1'], yticklabels=['0', '1'],
                annot_kws={'size': 11})
    axes[i].set_title(name, fontsize=12)
    axes[i].set_xlabel('Predicted', fontsize=10)
    axes[i].set_ylabel('Actual', fontsize=10)

plt.tight_layout()
cm5_path = os.path.join(reports_dir, 'all_5_confusion_matrices_side_by_side.png')
plt.savefig(cm5_path, dpi=250)
plt.close()
print(f"Saved 5-model side-by-side Confusion Matrix: {cm5_path}")

print("All visuals generated successfully!")
