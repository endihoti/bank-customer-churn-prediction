# Bank Customer Churn Prediction

Predicting which bank customers are about to leave, so the bank can try to keep them. The challenge is **class imbalance**: only about 20% of customers churn.

## What I did
- Removed identifier columns (`RowNumber`, `CustomerId`, `Surname`) and filled missing `tenure` values with the median
- Made a **stratified** 60 / 20 / 20 split (train / validation / test) to keep the churn ratio the same in every set
- One-hot encoded categorical features (`geography`, `gender`)
- Trained a baseline model without balancing: **F1 = 0.49**, showing the model favors the majority class
- Compared three ways to fix the imbalance: **class weighting, upsampling and downsampling**, using Decision Tree and Random Forest models
- Tuned the best setup and retrained it on train + validation before the final test

## Results
| | F1 | AUC-ROC |
|---|---|---|
| Baseline (no balancing), validation | 0.4871 | 0.6780 |
| Best model, validation | 0.6385 | – |
| **Final model, test set** | **0.6259** | **0.8639** |

Best model: **Random Forest with `class_weight='balanced'`** (`n_estimators = 100`, `max_depth = 10`).
The test F1 of 0.63 passes the project target of 0.59, and an AUC-ROC of 0.86 shows the model separates churners from loyal customers well.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
The notebook expects the data at `/datasets/Churn.csv`. The data belongs to TripleTen, so it isn't included here.

## Tools
Python, pandas, NumPy, scikit-learn, Jupyter Notebook

## Files
- `requirements.txt`: Python packages needed
- `notebook.ipynb`: the full workflow

---
*Completed as part of the TripleTen bootcamp. The dataset was provided by TripleTen and is not included in this repository.*
