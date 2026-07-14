# Phishing Email Detection Model

## Description
A machine learning system that classifies emails as **Phishing** or **Safe** using Scikit-learn. The model combines TF-IDF text features (keywords, phrasing) with hand-engineered structural features (URL counts, urgency language, formatting cues) to detect phishing emails with high accuracy. Three classifiers — Logistic Regression, Random Forest, and Multinomial Naive Bayes — are trained and compared, with the best model evaluated using accuracy, precision, recall, F1-score, and a confusion matrix.

## Features
- Trains on a labelled dataset of real phishing and legitimate emails
- Extracts textual features via TF-IDF (unigrams + bigrams)
- Extracts structural features: URL count, IP-based URLs, suspicious keyword count, exclamation marks, message length, uppercase word count, digit count, dollar-sign presence
- Trains and compares 3 classification models
- Outputs accuracy, precision, recall, F1-score, ROC-AUC for each model
- Generates a confusion matrix and model comparison chart
- Prints the top features driving phishing predictions

## Results
| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **98.69%** | 97.92% | 99.32% | **98.61%** | 99.86% |
| Random Forest | 98.20% | 97.03% | 99.21% | 98.11% | 99.77% |
| Multinomial Naive Bayes | 97.97% | 97.28% | 98.43% | 97.85% | 99.78% |

Logistic Regression was selected as the final model. On the 5,954-email test set, it correctly identified 2,776 of 2,795 phishing emails and 3,100 of 3,159 safe emails.

## Dataset
`emails_dataset.csv` — 29,767 labelled emails (subject, body, label) drawn from the Enron email corpus plus known phishing/spam samples.
- `label = 1` → Phishing
- `label = 0` → Safe / Legitimate

## Requirements
```
pandas
numpy
scikit-learn
scipy
matplotlib
```
Install with:
```bash
pip install pandas numpy scikit-learn scipy matplotlib
```

## Usage
Place `emails_dataset.csv` in the same directory as the script, then run:
```bash
python phishing_detector.py
```

This will:
1. Load and preprocess the dataset
2. Extract TF-IDF and structural features
3. Train and evaluate Logistic Regression, Random Forest, and Naive Bayes
4. Print accuracy/precision/recall/F1/ROC-AUC for each model and a full classification report for the best one
5. Save `confusion_matrix.png` and `model_comparison.png`
6. Save `results_summary.csv` with all metrics

## Files
| File | Description |
|---|---|
| `phishing_detector.py` | Main training and evaluation script |
| `emails_dataset.csv` | Labelled email dataset |
| `confusion_matrix.png` | Confusion matrix for the best model |
| `model_comparison.png` | Accuracy/F1 comparison across models |
| `results_summary.csv` | Metrics table for all trained models |
| `Phishing_Email_Detection_Report.docx` | Written report explaining methodology and results |

## Author
Built as part of the Phishing Email Detection Model assignment.
