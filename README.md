# XGBoost for Imbalanced Datasets

## Project Overview
Implementation of XGBoost with techniques to handle class imbalance, including weighted loss functions and SMOTE oversampling.

## Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Run the Model
```bash
python xgboost_imbalanced.py
```

## Project Structure
```
.
├── xgboost_imbalanced.py              # Main implementation
├── requirements.txt                    # Dependencies
├── CLASS_IMBALANCE_DOCUMENTATION.md   # Techniques documentation
├── PERFORMANCE_EVALUATION_REPORT.md   # Evaluation methodology
└── README.md                          # This file
```

## Outputs
- `evaluation_results.png`: Precision-Recall curves and feature importance
- `xgboost_imbalanced_model.json`: Trained model file
- Console output: Detailed metrics and results

## Key Features
- Two approaches: scale_pos_weight and SMOTE
- Automated hyperparameter tuning
- Comprehensive evaluation metrics
- Visualization of results

## Documentation
- [Class Imbalance Techniques](CLASS_IMBALANCE_DOCUMENTATION.md)
- [Performance Evaluation](PERFORMANCE_EVALUATION_REPORT.md)
