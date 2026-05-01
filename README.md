# Credit Card Fraud Detection System

## Overview

This project builds a machine learning system to detect fraudulent credit card transactions using historical transaction data. The goal is to classify transactions as **fraudulent (1)** or **legitimate (0)** using supervised learning.

---

## Problem Statement

Credit card fraud leads to significant financial losses. Detecting fraud is difficult because:

* Fraud transactions are extremely rare (highly imbalanced data)
* Fraud patterns continuously evolve
* False negatives (missed fraud) are costly

---

## Solution

This project implements a classification pipeline that:

* Preprocesses transaction data
* Handles class imbalance using SMOTE
* Trains machine learning models
* Evaluates performance using precision, recall, and confusion matrix

---

## Workflow

Transaction Data → Preprocessing → Feature Engineering → Model Training → Prediction → Evaluation

---

## Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn
* Imbalanced-learn (SMOTE)

---

## Dataset

* Source: Public credit card transaction dataset
* Total transactions: ~284,000
* Fraud cases: ~492
* Features: anonymized (V1–V28), Time, Amount

---

## Project Structure

Credit-Card-Fraud-Detection/<br>
  │<br>
  ├── data/<br>
  │    └── creditcard.csv<br>
  │<br>
  ├── images/<br>
  │    ├── confusion_matrix.png<br>
  │    └── Animation.gif<br>
  │<br>
  ├── models/<br>
  │    └── fraud_model.pkl<br>
  │<br>
  ├── outputs/<br>
  │    └── confusion_matrix.png<br>
  │<br>
  ├── src/<br>
  │    ├── data_loader.py<br>
  │    ├── preprocessing.py<br>
  │    ├── feature_engineering.py<br>
  │    ├── model.py<br>
  │    ├── train.py<br>
  │    ├── evaluate.py<br>
  │    ├── visualize.py<br>
  │    └── predict.py<br>
  │<br>
  ├── venv/<br>
  ├── .gitignore<br>
  ├── requirements.txt<br>
  ├── main.py<br>
  └── README.md<br>

---

## Model Training

* Data split into training and testing sets
* SMOTE applied to balance fraud vs non-fraud classes
* Models used:

  * Logistic Regression
  * Random Forest (final model)

---

## Evaluation Metrics

Fraud detection focuses on:

* **Precision** → How many predicted frauds are actually fraud
* **Recall** → How many actual frauds are correctly detected
* **F1-score** → Balance between precision and recall

---

## Classification Report

| Class      | Precision | Recall | F1-Score | Support  |
| ---------- | --------- | ------ | -------- | -------- |
| 0 (Normal) | High      | High   | High     | Majority |
| 1 (Fraud)  | Moderate  | High   | Balanced | Minority |

Interpretation:

* High recall for fraud → fewer missed fraud cases
* Acceptable precision → manageable false alerts

---

## Confusion Matrix

The confusion matrix shows model performance:

* True Positives → correctly detected fraud
* True Negatives → correctly identified normal transactions
* False Positives → false alarms
* False Negatives → missed fraud (critical metric)

---

## Results

* Model successfully learns fraud patterns
* Handles severe class imbalance
* Provides measurable fraud detection capability

---

## Visual Output

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

---

### Project Demonstration

![Project Demo](images/Animation.gif)

---

## Output

* Classification report printed in terminal
* Confusion matrix visualization (saved and displayed)
* Trained model saved as `.pkl` file

---

## How to Run

1. Create virtual environment
2. Install dependencies from requirements.txt
3. Place dataset in `data/` folder
4. Run:
   python main.py

---

## Key Learnings

* Handling imbalanced datasets
* Building ML pipelines
* Evaluating classification models properly
* Understanding fraud detection logic

---

## Limitations

* Not real-time
* Uses historical labeled data
* No deployment or API layer

---

## Future Improvements

* Add real-time simulation
* Deploy using Flask or FastAPI
* Use advanced models (XGBoost, Deep Learning)
* Build dashboard (Streamlit)

---

## Author

Miththanthaya Karthikeya

---

## Note

This project demonstrates how machine learning can detect fraud patterns using transaction data. It is a simulation of real-world fraud detection systems used in banking and fintech.
