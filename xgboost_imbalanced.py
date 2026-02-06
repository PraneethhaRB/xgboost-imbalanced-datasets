import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import matplotlib.pyplot as plt

# Generate imbalanced dataset
X, y = make_classification(n_samples=10000, n_features=20, n_informative=15,
                          n_redundant=5, weights=[0.9, 0.1], flip_y=0.01, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

print(f"Class distribution - Train: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")

# Approach 1: XGBoost with scale_pos_weight
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
model_weighted = xgb.XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42, eval_metric='logloss')

param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3],
    'n_estimators': [100, 200, 300]
}

grid_search = GridSearchCV(model_weighted, param_grid, cv=3, scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train)

print(f"\nBest parameters: {grid_search.best_params_}")
best_model_weighted = grid_search.best_estimator_

# Approach 2: SMOTE + XGBoost
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"Class distribution after SMOTE: {np.bincount(y_train_smote)}")

model_smote = xgb.XGBClassifier(**grid_search.best_params_, random_state=42, eval_metric='logloss')
model_smote.fit(X_train_smote, y_train_smote)

# Evaluate both models
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    print(f"\n{'='*50}")
    print(f"{model_name} Results")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")
    
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)
    print(f"PR-AUC Score: {pr_auc:.4f}")
    
    return y_proba, precision, recall, pr_auc

y_proba_weighted, prec_w, rec_w, pr_auc_w = evaluate_model(best_model_weighted, X_test, y_test, "Weighted XGBoost")
y_proba_smote, prec_s, rec_s, pr_auc_s = evaluate_model(model_smote, X_test, y_test, "SMOTE + XGBoost")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(rec_w, prec_w, label=f'Weighted (AUC={pr_auc_w:.3f})')
axes[0].plot(rec_s, prec_s, label=f'SMOTE (AUC={pr_auc_s:.3f})')
axes[0].set_xlabel('Recall')
axes[0].set_ylabel('Precision')
axes[0].set_title('Precision-Recall Curve')
axes[0].legend()
axes[0].grid(True)

feature_importance = best_model_weighted.feature_importances_
axes[1].barh(range(len(feature_importance)), feature_importance)
axes[1].set_xlabel('Importance')
axes[1].set_ylabel('Feature Index')
axes[1].set_title('Feature Importance')

plt.tight_layout()
plt.savefig('evaluation_results.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved as 'evaluation_results.png'")

# Save best model
best_model_weighted.save_model('xgboost_imbalanced_model.json')
print("Model saved as 'xgboost_imbalanced_model.json'")
