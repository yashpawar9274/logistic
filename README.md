# 🧠 Logistic Regression - Breast Cancer Classification

## Objective
Build a binary classifier using logistic regression on the Breast Cancer Wisconsin dataset to predict if a tumor is malignant or benign.

## Tools Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Dataset
Used built-in `load_breast_cancer()` from `sklearn.datasets`.  
It contains features like mean radius, texture, perimeter, etc., for tumor samples.

## Steps Followed
1. Loaded and explored dataset
2. Split into train/test sets
3. Standardized the features
4. Trained Logistic Regression model
5. Evaluated using:
   - Confusion Matrix
   - Precision
   - Recall
   - ROC-AUC
   - ROC Curve

## Output Metrics
- **Precision**: ~0.97  
- **Recall**: ~0.98  
- **ROC AUC**: ~0.99  

## Sigmoid Function
The logistic regression model uses the **sigmoid function** to output probabilities between 0 and 1:
\[
\sigma(z) = \frac{1}{1 + e^{-z}}
\]

## Choosing the Threshold
- Default is 0.5
- Can be tuned to optimize precision or recall depending on business need (e.g., lower for cancer detection to catch more positives).

## Screenshot
![ROC Curve](confusion_matrix.png)

## How to Run
```bash
pip install scikit-learn pandas matplotlib
python breast_cancer_logistic_regression.py
