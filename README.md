# Customer Churn Prediction - Machine Learning Model

## Overview

This project implements a machine learning classification model to predict customer churn in a telecom company. The model identifies which customers are likely to leave (churn) and enables proactive retention strategies.

## Problem Statement

Customer acquisition is expensive. Retaining an existing customer costs approximately $10 while acquiring a new customer costs around $100. By predicting which customers are at risk of leaving, companies can implement targeted retention campaigns before losing them.

## Dataset

Dataset: Telecom Customer Churn (Kaggle)
Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Total Records: 7,043 customers
Features: 21 variables
Target Variable: Churn (Yes/No)

## Project Structure

Churn_ML_Project/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── churn_prediction.py
├── output/
│   ├── confusion_matrix.png
│   └── feature_importance.png
└── README.md

## Technologies Used

- Python 3.11
- pandas: Data manipulation and analysis
- numpy: Numerical computations
- scikit-learn: Machine learning algorithms
- matplotlib: Data visualization
- seaborn: Statistical data visualization

## Model Architecture

The project follows a standard machine learning pipeline:

1. Data Loading: Import and inspect the dataset
2. Exploratory Data Analysis: Understand data distribution and patterns
3. Data Cleaning: Handle missing values and inconsistencies
4. Feature Engineering: Convert categorical variables to numerical format
5. Data Splitting: Divide into training (80%) and testing (20%) sets
6. Data Normalization: Scale features using StandardScaler
7. Model Training: Train Random Forest Classifier with 100 estimators
8. Model Evaluation: Assess performance using accuracy, precision, and recall
9. Feature Importance: Identify which features predict churn best

## Installation

1. Clone or download this repository
2. Install required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Download the dataset and place it in the data/ folder

## Usage

Run the model:

```bash
python notebooks/churn_prediction.py
```

The script will:
- Load and preprocess the data
- Train the Random Forest model
- Generate predictions on test data
- Display evaluation metrics
- Save confusion matrix and feature importance plots to output/ folder

## Model Results

Accuracy: 78.8%
Precision: 63.0%
Recall: 49.2%

These metrics indicate:
- The model correctly predicts churn status in 78.8% of cases
- When the model predicts a customer will churn, it is correct 63% of the time
- The model identifies approximately 49% of customers who actually churn

## Confusion Matrix Analysis

True Negatives: 927 (correctly predicted no churn)
False Positives: 108 (predicted churn but customer stayed)
False Negatives: 190 (predicted no churn but customer left)
True Positives: 184 (correctly predicted churn)

The 190 false negatives represent customers the model missed. These are valuable customers we should have targeted with retention efforts.

## Feature Importance

Top 5 features predicting churn:

1. MonthlyCharges (17.5%): Monthly subscription cost is the strongest predictor
2. tenure (17.3%): Length of customer relationship strongly indicates churn probability
3. TotalCharges (15.8%): Total amount paid correlates with loyalty
4. Contract (8.9%): Contract type affects churn likelihood
5. PaymentMethod (5.2%): Payment method shows minor predictive power

Key Insight: Customers with higher monthly charges who are relatively new to the service are most at risk of churning.

## Business Recommendations

1. Focus retention efforts on new customers (low tenure): They have the highest churn risk
2. Monitor high-cost customers: Those with high monthly charges tend to churn more
3. Implement contract flexibility: Monthly contracts show higher churn than annual/biennial
4. Proactive outreach: Contact customers identified as high-churn risk before they leave
5. Service quality: Invest in technical support and security features for at-risk segments

## Model Performance Insights

Strengths:
- Good overall accuracy (78.8%)
- Strong precision for identifying true churners
- Identifies key risk factors reliably

Limitations:
- Moderate recall (49.2%) means we miss about half of potential churners
- False positives (108) waste retention resources on loyal customers
- Model performs better at identifying non-churners than churners

## Future Improvements

1. Implement class balancing techniques (SMOTE, class weights) to improve recall
2. Test alternative algorithms (XGBoost, LightGBM, Neural Networks)
3. Feature engineering: Create interaction features and temporal patterns
4. Hyperparameter tuning: Optimize model parameters using GridSearchCV
5. Cross-validation: Use k-fold cross-validation for more robust evaluation
6. Real-time prediction: Deploy model as API for production use
7. A/B testing: Test retention strategies on predicted high-risk customers

## Files Generated

confusion_matrix.png: Visualization of model prediction accuracy across classes
feature_importance.png: Bar chart showing relative importance of each feature

## Author

Pierina Negron
Data Analyst & Machine Learning Engineer
Stanford Machine Learning Specialization

## GitHub Repository

https://github.com/pierinanegron/Customer_Churn_ML

## License

This project is open source and available for educational purposes.

## References

Dataset Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Scikit-learn Documentation: https://scikit-learn.org/