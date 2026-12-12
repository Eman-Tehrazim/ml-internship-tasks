# Machine Learning Internship Tasks — Arch Technologies

This repository contains end-to-end Machine Learning notebooks developed and executed in **Google Colab** during my Machine Learning Internship at **Arch Technologies**.

## Overview & Results Summary

| Task | Project | Problem Type | Best Model | Saved Test Results |
| :--- | :--- | :--- | :--- | :--- |
| **Task 1** | Email Spam Classification | Binary Text Classification | Linear SVM (`LinearSVC`) | **Accuracy:** 97.58% \| **F1-Score:** 0.9137 \| **Recall:** 95.97% |
| **Task 2** | MNIST Digit Recognition | Multi-Class Image Classification | Convolutional Neural Network (CNN) | **Test Accuracy:** 99.23% (225,034 parameters) |
| **Task 3** | California Housing Price Prediction | Tabular Regression | Random Forest Regressor (300 trees) | **R²:** 0.8186 \| **MAE:** $31,505.19 \| **RMSE:** $48,748.76 \| **MAPE:** 17.68% |
| **Task 4** | Iris Flower Classification | Multi-Class Tabular Classification | Random Forest Classifier (200 trees) | **Test Accuracy:** 96.67% (Stratified 80/20 split) |

---

## Project Details

### 1. Email Spam Classification (`Task1_Email_Spam_Classification.ipynb`)
* **Dataset:** Kaggle SMS/Email Spam Collection (`spam.csv` — 5,572 messages: 4,825 ham, 747 spam).
* **Workflow:** Text cleaning (lowercasing, URL/email/number token replacement, punctuation removal), TF-IDF vectorization (unigrams & bigrams, max 20,000 features), and stratified 80/20 train-test split.
* **Models Compared:** Multinomial Naive Bayes, Logistic Regression (balanced weights), and Linear SVM (balanced weights).
* **Result:** Linear SVM achieved the highest F1-score (**0.9137**) and **97.58%** accuracy.

### 2. MNIST Handwritten Digit Recognition (`Task2_MNIST_Digit_Recognition.ipynb`)
* **Dataset:** MNIST dataset (60,000 training and 10,000 test grayscale images of 28×28 pixels).
* **Workflow:** Pixel scaling (`0–1`), channel reshaping `(28, 28, 1)`, and a TensorFlow/Keras CNN (`Conv2D` → `MaxPooling2D` → `Conv2D` → `MaxPooling2D` → `Dropout(0.4)` → `Dense` → `Softmax`).
* **Result:** Trained for 10 epochs with Adam optimizer, achieving **99.23%** test accuracy with confusion matrix and misclassified digit analysis.

### 3. California Housing Price Prediction (`Task3_Housing_Price_Prediction.ipynb`)
* **Dataset:** California Housing dataset (`housing.csv` — 20,640 rows, 10 columns; target: `median_house_value`).
* **Workflow:** Leakage-free `ColumnTransformer` preprocessing (median imputation + `StandardScaler` for numerical features; most-frequent imputation + `OneHotEncoder` for `ocean_proximity`), correlation and feature importance ranking (top 10 features selected), and `RandomForestRegressor` (`n_estimators=300`).
* **Result:** Achieved **R² = 0.8186**, **MAE = $31,505.19**, **RMSE = $48,748.76**, and **MAPE = 17.68%**, with an Actual vs. Predicted scatter plot.

### 4. Iris Flower Classification (`Task4_Iris_Flower_Classification.ipynb`)
* **Dataset:** Iris dataset (`iris.csv` — 147 unique records after duplicate removal across `setosa`, `versicolor`, and `virginica`).
* **Workflow:** Label encoding, stratified 80/20 split, leakage-free preprocessing (`SimpleImputer` + `StandardScaler`), and `RandomForestClassifier` (`n_estimators=200`).
* **Result:** Achieved **96.67%** test accuracy with precision, recall, F1-score, and confusion matrix evaluation.

---

## Tools & Environment
* **Environment:** Google Colab (Python 3)
* **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
* **Machine Learning & Deep Learning:** Scikit-learn, TensorFlow / Keras
