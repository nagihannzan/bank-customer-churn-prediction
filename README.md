# Bank Customer Churn Prediction

## 📌 Project Overview

This project aims to predict customer churn in a retail banking scenario using machine learning classification algorithms.

The main objective is to identify customers who are likely to leave the bank based on their demographic and financial information.

The project also investigates whether ensemble learning methods can provide better prediction performance compared to a single Decision Tree model.

## 🎯 Project Objectives

- Build a baseline classification model using Decision Tree.
- Implement ensemble learning algorithms.
- Compare model performances using different evaluation metrics.
- Identify customers with a high risk of leaving the bank.
- Evaluate the business impact of false positive and false negative predictions.

## 📊 Dataset Features

The dataset contains customer information with the following features:

| Feature | Description |
|---|---|
| customer_id | Unique customer identifier |
| credit_score | Customer's credit score |
| age | Customer's age |
| tenure | Number of years with the bank |
| balance | Account balance |
| num_products | Number of bank products used |
| has_credit_card | Credit card ownership (0/1) |
| is_active_member | Active customer status (0/1) |
| estimated_salary | Estimated customer salary |
| exited | Whether the customer left the bank (0/1) |

**Target Variable:** `exited`

- `0`: Customer stays with the bank.
- `1`: Customer leaves the bank.

## 🛠️ Technologies & Libraries

- Python
- Pandas
- Scikit-learn

## 🤖 Machine Learning Models

Four classification algorithms were implemented:

1. **Decision Tree Classifier** – Baseline model.
2. **Random Forest Classifier** – Ensemble learning using multiple decision trees.
3. **AdaBoost Classifier** – Boosting algorithm that focuses on previously misclassified samples.
4. **Gradient Boosting Classifier** – Sequential boosting method that improves prediction performance.

## ⚙️ Project Workflow

1. Data preparation and validation.
2. Missing value and data type checks.
3. Negative value and invalid category checks.
4. Exploratory data summary.
5. Train-test split using stratified sampling.
6. Model training and prediction.
7. Model performance comparison.
8. Identification of high-risk customers.
9. Business impact evaluation.

## 📈 Model Evaluation

The models are evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall prediction correctness |
| Recall | Ability to identify customers who leave |
| Precision | Reliability of positive churn predictions |
| F1-score | Balance between precision and recall |

**Recall is particularly important** because failing to identify a customer who is likely to leave may result in customer and revenue loss.

## 📋 Results & Findings

According to the initial experiment:

- Random Forest and Gradient Boosting achieved the strongest overall results.
- Both models reached 100% Accuracy, Recall, Precision, and F1-score.
- Decision Tree and AdaBoost achieved 80% Accuracy.
- All four models achieved 100% Recall in this experiment.

### Business Interpretation

The model can support banking teams such as Customer Relationship Management (CRM) and Customer Retention.

Customers identified as high-risk can be prioritized for:

- Personalized retention campaigns.
- Special offers and discounts.
- Customer satisfaction follow-ups.
- Targeted loyalty programs.

**Business impact of prediction errors:**

- **False Positive:** A customer who would stay is incorrectly classified as likely to leave. This may lead to unnecessary campaign costs.
- **False Negative:** A customer who would leave is incorrectly classified as likely to stay. This may result in missed retention opportunities and revenue loss.

Therefore, Recall is an important metric for minimizing missed churn cases.

## ⚠️ Limitations

The dataset used in this project contains only 24 customer records.

Although some models achieved 100% performance, the test set contains approximately five customers. Therefore, these results should not be interpreted as evidence of real-world predictive performance.

A larger and more representative dataset, along with additional validation, would be necessary for a reliable banking application.

## 🚀 Future Improvements

- Test models on a larger real-world dataset.
- Apply cross-validation.
- Perform hyperparameter optimization.
- Analyze feature importance.
- Experiment with class imbalance techniques.
- Evaluate different classification thresholds.

## 👩‍💻 Author

Developed as a machine learning classification project focused on customer churn prediction and ensemble model comparison.
