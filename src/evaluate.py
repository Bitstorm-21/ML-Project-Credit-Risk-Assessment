import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluates a trained classifier or pipeline on test data.
    Returns a dictionary of performance metrics and the confusion matrix.
    """
    y_pred = model.predict(X_test)
    
    # Calculate ROC-AUC if predict_proba is available
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
    else:
        y_proba = None
        auc = np.nan

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        'model_name': model_name,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'roc_auc': auc,
        'confusion_matrix': cm
    }
    
    return metrics

def print_evaluation_report(metrics):
    """
    Prints a nicely formatted evaluation report for a single model.
    """
    cm = metrics['confusion_matrix']
    print("=" * 60)
    print(f" EVALUATION REPORT: {metrics['model_name'].upper()}")
    print("=" * 60)
    print(f" Accuracy : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f" Precision: {metrics['precision']:.4f}")
    print(f" Recall   : {metrics['recall']:.4f}")
    print(f" F1-Score : {metrics['f1_score']:.4f}")
    if not np.isnan(metrics['roc_auc']):
        print(f" ROC-AUC  : {metrics['roc_auc']:.4f}")
    print("\n Confusion Matrix:")
    print("                    Predicted: Good (0)    Predicted: Bad (1)")
    print(f" Actual: Good (0)         {cm[0][0]:<15}      {cm[0][1]:<15}")
    print(f" Actual: Bad  (1)         {cm[1][0]:<15}      {cm[1][1]:<15}")
    print("=" * 60)
