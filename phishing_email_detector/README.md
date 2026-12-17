# Phishing Email Detection Model (Scikit-learn)

This project trains a machine learning model to tell **Phishing** emails from **Safe** emails.
It shows the accuracy and a confusion matrix.

## What is inside
```
generate_sample_data.py   makes a demo dataset (data/emails.csv)
features.py               feature extraction (URLs, keywords, text)
train.py                  trains, tests, shows accuracy + confusion matrix
predict.py                checks a new email
outputs/                  saved model, confusion_matrix.png, results.txt
```

## Setup
```
pip install -r requirements.txt
```

## Run (3 steps)
```
python generate_sample_data.py     # step 1: make demo data (skip if you use a real dataset)
python train.py                    # step 2: train and see accuracy + confusion matrix
python predict.py --text "Your account is suspended. Verify now: http://bit.ly/abc123"   # step 3
```

## How it works (simple)
1. **Read emails** from a CSV file (text + label).
2. **Extract features** from each email:
   - Words (TF-IDF): which words are important in the email.
   - URL features: number of links, IP address links, URL shorteners, `@` in link, no HTTPS,
     hyphens or numbers in the domain (like `paypa1`), suspicious endings (`.xyz`, `.top`).
   - Keyword features: count of words like "urgent", "verify", "suspended", "password".
   - Style features: exclamation marks, capital letters, email length.
3. **Train two models** (Logistic Regression and Random Forest) on 80% of the data.
4. **Test** on the other 20%. The best model is saved.
5. **Show results**: accuracy, precision/recall, and the confusion matrix.

## Reading the confusion matrix
|                | Predicted Safe | Predicted Phishing |
|----------------|----------------|--------------------|
| **Real Safe**     | correct (TN)   | false alarm (FP)   |
| **Real Phishing** | missed (FN)    | correct (TP)       |

Missed phishing emails (FN) are the most dangerous mistake.

## Use a REAL dataset (recommended for high accuracy)
The included data is fake and only for demo. For your report, download a real dataset, for example:
- Kaggle "Phishing Email Dataset" (file `Phishing_Email.csv`, columns `Email Text` and `Email Type`)
- Kaggle "Phishing Email Detection" or "Enron + phishing" datasets

Then run:
```
python train.py --data Phishing_Email.csv
```
The code finds the text and label columns by name automatically
(`text`, `Email Text`, `body` ... and `label`, `Email Type`, `class` ...).

## Notes
- The demo data has a little label noise on purpose, so accuracy is about 94-95%, not 100%.
- Results on real data depend on the dataset. This is a learning project, not a full email security product.

## Ideas to extend
Check the sender domain and email headers, use a bigger model (SVM, XGBoost), add a simple web page with Flask/Streamlit.
