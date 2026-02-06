# Class Imbalance Handling Documentation

## Overview
This document describes the techniques implemented to handle class imbalance in the XGBoost model.

## Techniques Implemented

### 1. Scale Positive Weight (scale_pos_weight)
**Description**: Adjusts the weight of the minority class to balance the loss function.

**Formula**: 
```
scale_pos_weight = (# negative samples) / (# positive samples)
```

**Advantages**:
- Native XGBoost parameter
- No data augmentation required
- Computationally efficient
- Preserves original data distribution

**Implementation**:
```python
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
model = xgb.XGBClassifier(scale_pos_weight=scale_pos_weight)
```

### 2. SMOTE (Synthetic Minority Over-sampling Technique)
**Description**: Generates synthetic samples for the minority class by interpolating between existing minority samples.

**Algorithm**:
1. Select a minority class sample
2. Find k nearest neighbors
3. Create synthetic samples along the line segments connecting the sample to its neighbors

**Advantages**:
- Increases minority class representation
- Reduces overfitting compared to random oversampling
- Creates diverse synthetic samples

**Disadvantages**:
- Increases training time
- May introduce noise
- Requires more memory

**Implementation**:
```python
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
```

## Hyperparameter Tuning

### Parameters Tuned:
1. **max_depth**: Controls tree depth (3, 5, 7)
   - Lower values prevent overfitting
   - Higher values capture complex patterns

2. **learning_rate**: Step size shrinkage (0.01, 0.1, 0.3)
   - Lower values require more estimators
   - Prevents overfitting

3. **n_estimators**: Number of boosting rounds (100, 200, 300)
   - More trees improve performance
   - Risk of overfitting with too many

### Tuning Method:
- GridSearchCV with 3-fold cross-validation
- Scoring metric: F1-score (balanced for imbalanced data)

## Comparison of Approaches

| Aspect | Scale Pos Weight | SMOTE |
|--------|------------------|-------|
| Training Time | Faster | Slower |
| Memory Usage | Lower | Higher |
| Data Size | Original | Increased |
| Overfitting Risk | Lower | Moderate |
| Implementation | Simple | Moderate |

## Recommendations

1. **Start with scale_pos_weight**: Simpler and often sufficient
2. **Use SMOTE when**: Minority class has very few samples (<100)
3. **Combine techniques**: Can use both for severe imbalance
4. **Monitor metrics**: Focus on Precision-Recall over accuracy
5. **Cross-validate**: Always validate on original test distribution
