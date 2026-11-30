# 📡 Telecom Customer Churn Prediction | Machine Learning & Survival Analysis

### Predicting Customer Churn Using Machine Learning and Survival Analysis

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-red)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Deployment-Streamlit-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![Survival Analysis](https://img.shields.io/badge/Analysis-Cox%20Proportional%20Hazards-green)](https://lifelines.readthedocs.io/)

## 📌 Project Overview

Customer churn is a major challenge in the telecommunications industry, directly affecting revenue, customer retention, and long-term business growth.

This project focuses on analyzing customer behavior and developing machine learning models to predict customers who are likely to discontinue their telecom services.

Using customer demographic, service, contract, and billing information, the project identifies key churn drivers, compares multiple classification algorithms, and applies survival analysis to understand customer retention patterns over time.

The project also includes a Streamlit-based application for interactive customer churn risk prediction.

## 🎯 Business Objectives

- Analyze customer churn patterns and behavior.
- Identify key factors influencing customer attrition.
- Predict customers who are likely to churn.
- Compare multiple machine learning classification algorithms.
- Analyze customer retention using survival analysis.
- Provide actionable recommendations for customer retention strategies.

## 📊 Dataset Overview

The project uses a telecommunications customer churn dataset containing:

| Dataset Attribute | Details |
|---|---|
| Total Customers | 7,043 |
| Initial Features | 21 |
| Customers Retained | 5,163 |
| Customers Churned | 1,869 |
| Churn Rate | 26.58% |
| Retention Rate | 73.42% |

**Key Dataset Variables:**

- Customer Demographics: Gender, Senior Citizen, Partner, Dependents.
- Services: Internet Service, Phone Service, Online Security, Tech Support.
- Contract Information: Contract Type, Paperless Billing.
- Payment Information: Payment Method, Monthly Charges, Total Charges.
- Target Variable: Churn.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Data Preprocessing | Label Encoding, One-Hot Encoding, StandardScaler |
| Model Evaluation | Accuracy, Precision, Recall, F1-Score, ROC-AUC |
| Survival Analysis | Lifelines, Kaplan-Meier Estimator, Cox Proportional Hazards |
| Deployment | Streamlit |
| Model Persistence | Pickle |

## 🔍 Project Workflow

1. **Data Collection & Exploration**
   - Loaded and explored 7,043 customer records.
   - Examined data types, distributions, and statistical summaries.
   - Identified customer churn distribution.

2. **Data Cleaning**
   - Converted TotalCharges into numeric format.
   - Handled 11 invalid/null values generated during conversion.
   - Removed incomplete records.
   - Removed the customerID column before modeling.

3. **Exploratory Data Analysis (EDA)**
   - Customer churn distribution analysis.
   - Demographic analysis.
   - Contract and service analysis.
   - Numerical feature analysis.
   - Correlation analysis.

4. **Data Preprocessing**
   - Encoded categorical variables.
   - Applied feature scaling.
   - Split the dataset into training and testing sets.
   - Used a 70:30 train-test split with stratification.

5. **Machine Learning Model Development**
   - Trained and evaluated six classification algorithms.
   - Compared model performance using multiple evaluation metrics.
   - Analyzed feature importance.

6. **Survival Analysis**
   - Applied the Kaplan-Meier estimator.
   - Compared customer survival probabilities across contract types.
   - Implemented the Cox Proportional Hazards model to analyze churn risk over time.

7. **Model Deployment**
   - Saved trained model artifacts.
   - Developed an interactive Streamlit application.
   - Integrated churn probability and survival-based hazard risk scoring.

## 🤖 Machine Learning Models

The following classification algorithms were implemented:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Classifier (SVC)
4. Decision Tree
5. Random Forest
6. XGBoost

### Model Performance Comparison

The models were evaluated using a 70:30 train-test split.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **80.57%** | 65.57% | 56.68% | **60.80%** | **83.79%** |
| Decision Tree | 77.30% | 57.37% | 56.86% | 57.12% | 81.44% |
| KNN | 76.11% | 54.96% | 56.33% | 55.63% | 78.11% |
| XGBoost | 78.01% | 60.25% | 50.80% | 55.13% | 81.56% |
| Random Forest | 79.24% | 64.82% | 47.95% | 55.12% | 83.30% |
| SVC | 79.53% | 66.17% | 47.06% | 55.00% | 79.25% |

**Best Overall Classification Performance: Logistic Regression**

- Accuracy: 80.57%
- Precision: 65.57%
- Recall: 56.68%
- F1-Score: 60.80%
- ROC-AUC: 83.79%

Logistic Regression achieved the highest accuracy, F1-score, and ROC-AUC among the evaluated models.

## 📈 Key Insights & Feature Importance

The analysis identified several important factors associated with customer churn.

### Key Business Findings

1. **Contract Type:** Customers with month-to-month contracts demonstrate higher churn tendencies.
2. **Customer Tenure:** Customers with shorter tenure are more likely to discontinue services.
3. **Payment Method:** Electronic check users show higher churn tendencies.
4. **Online Security:** Customers without online security services have higher churn risk.
5. **Technical Support:** Lack of technical support is associated with increased churn.

### Top 10 Important Features

Based on Random Forest feature importance:

| Feature | Importance |
|---|---:|
| Tenure | 18.74% |
| Total Charges | 16.70% |
| Monthly Charges | 11.84% |
| Fiber Optic Internet | 6.77% |
| Electronic Check Payment | 5.14% |
| Two-Year Contract | 4.84% |
| Online Security | 3.43% |
| One-Year Contract | 3.13% |
| Tech Support | 2.84% |
| Paperless Billing | 2.25% |

## ⏳ Survival Analysis

In addition to traditional classification models, the project incorporates survival analysis to understand customer retention over time.

**Techniques Implemented:**

- Kaplan-Meier Estimator: Estimates customer survival and retention probabilities over tenure.
- Cox Proportional Hazards Model: Evaluates how customer characteristics influence the hazard of churn.
- Contract-Based Survival Analysis: Compares customer retention patterns across different contract categories.

This provides an additional perspective on customer attrition beyond binary churn prediction.

## 💡 Business Recommendations

Based on the analysis, the following strategies can help improve customer retention:

**Customer Retention**
- Prioritize customers in their first 12 months.
- Introduce incentives for long-term contracts.
- Develop targeted retention campaigns for high-risk customers.

**Service Improvements**
- Promote online security and technical support services.
- Improve customer experience for fiber optic users.
- Encourage alternative payment methods.

**Predictive Analytics**
- Use churn probability to identify at-risk customers.
- Implement proactive customer retention campaigns.
- Monitor model performance and periodically retrain using updated customer data.

## 🚀 Streamlit Application

The project includes an interactive Streamlit application that demonstrates customer churn prediction.

**Application Capabilities:**
- Customer tenure and billing information inputs.
- Interactive churn risk prediction.
- Customer churn probability.
- Cox Proportional Hazards-based risk score.
- Customer retention risk interpretation.

### Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/ANKITSINGH0406/CUSTOMER-CHURN-OF-TELECOM.git
```

**2. Navigate to the project directory**

```bash
cd CUSTOMER-CHURN-OF-TELECOM
```

**3. Create a virtual environment (recommended)**

```bash
python -m venv venv
```

Activate it:

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the Streamlit application**

```bash
streamlit run app.py
```

Make sure the required trained model files are present in the project directory before launching the application.

## 📁 Project Structure

```text
CUSTOMER-CHURN-OF-TELECOM/
│
├── Machine_Learning_Project.ipynb
├── app.py
├── requirements.txt
│
├── Telecom_customer_churn.csv
│
├── model.pkl
├── scaler.pkl
├── columns.pkl
├── cph_model.pkl
│
└── README.md
```

*The structure above represents the intended project organization. Include the dataset and model artifacts in the repository if they are available and you intend to distribute them.*

## 📚 Skills Demonstrated

- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Statistical Analysis
- Feature Engineering
- Machine Learning Classification
- Model Evaluation & Comparison
- Feature Importance Analysis
- Survival Analysis
- Customer Churn Analytics
- Predictive Modeling
- Business Insights & Recommendations
- Streamlit Application Development

## 👨‍💻 Author

**Ankit Singh Mahar**

MBA – Artificial Intelligence & Data Science

GitHub: [ANKITSINGH0406](https://github.com/ANKITSINGH0406)

---

⭐ If you find this project useful, consider giving the repository a star!


