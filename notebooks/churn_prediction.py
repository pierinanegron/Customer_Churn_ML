# PROJECT: CUSTOMER CHURN PREDICTION
# OBJECTIVE: To predict which customers will leave the company
# DATASET: Telecom Customer Churn (Kaggle)

# IMPORT LIBRARIES

import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split  
from sklearn.preprocessing import StandardScaler, LabelEncoder 
from sklearn.ensemble import RandomForestClassifier   
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

print("Libraries imported correctly")

# LOAD THE DATA

df = pd.read_csv(r'C:\Users\mia y co\Desktop\Churn_ML_Project\data\WA_Fn-UseC_-Telco-Customer-Churn.csv')

print(f"\nDATA LOADED")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nColumns Information:")
print(df.info())

# EXPLORATORY DATA ANALYSIS

print(f"\nData Exploration")

print(f"\nCustomers who left vs. those who stayed:")
print(df['Churn'].value_counts())

print(f"\nPercentage:")
print(df['Churn'].value_counts(normalize=True) * 100)

print(f"\nData types:")
print(df.dtypes)

# CLEANING DATA

print(f"\nCLEANING DATA")

df.columns = df.columns.str.strip()
print(f"\nMissing values by column:")
print(df.isnull().sum())

df = df.dropna()

print(f"Data after cleaning: {df.shape[0]} rows")

# PREPARE FEATURES

print(f"\nPREPARING FEATURES")

X = df.copy()
y = X['Churn']
X = X.drop('Churn', axis=1)
X = X.drop(['customerID'], axis=1)

print(f"Features (X): {X.shape}")
print(f"Target (y): {y.shape}")

# CONVERT TEXT TO NUMBERS -

print(f"\nCONVERTING TEXT TO NUMBERS")

text_columns = X.select_dtypes(include=['object']).columns.tolist()

print(f"Text columns found: {text_columns}")

label_encoders = {}

for col in text_columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

y = LabelEncoder().fit_transform(y)

print(f"All columns converted to numbers")

# DIVIDE INTO TRAIN AND TEST

print(f"\nDIVIDING DATA")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,                      
    test_size=0.2,             
    random_state=42,           
    stratify=y                 
)

print(f"Training set: {X_train.shape[0]} customers")
print(f"Test set: {X_test.shape[0]} customers")
print(f"Total: {X_train.shape[0] + X_test.shape[0]} customers")

# NORMALIZE DATA

print(f"\nNORMALIZING DATA")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Data normalized")

# TRAIN THE MODEL

print(f"\nTRAINING MODEL")

model = RandomForestClassifier(
    n_estimators=100,      
    random_state=42,       
    n_jobs=-1           
)

model.fit(X_train_scaled, y_train)

print(f"Model trained successfully")

# PREDICT THE TEST

print(f"\nMAKING PREDICTIONS")

y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)

print(f"First 10 predictions:")
print(f"Prediction: {y_pred[:10]}")
print(f"\nProbabilities (No Churn, Churn):")
print(f"{y_pred_proba[:10]}")

# EVALUATE THE MODEL

print(f"\nMODEL EVALUATION")
print(f"{'='*60}")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print(f"Accuracy:  {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall:    {recall:.2%}")

print(f"\n{'='*60}")
print(f"DETAILED REPORT:")
print(f"{'='*60}")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

# CONFUSION MATRIX

print(f"\nCONFUSION MATRIX")

cm = confusion_matrix(y_test, y_pred)
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
plt.title('Confusion Matrix')
plt.ylabel('Reality')
plt.xlabel('Prediction')
plt.tight_layout()
plt.savefig(r'C:\Users\mia y co\Desktop\Churn_ML_Project\output\confusion_matrix.png', dpi=300, bbox_inches='tight')
print("confusion_matrix.png saved")

# IMPORTANCE OF FEATURES 

print(f"\nIMPORTANCE OF FEATURES")

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance.head(10))

plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'].head(10), 
         feature_importance['importance'].head(10),
         color='steelblue')
plt.xlabel('Importance')
plt.title('Top 10 Features - Feature Importance')
plt.tight_layout()
plt.savefig(r'C:\Users\mia y co\Desktop\Churn_ML_Project\output\feature_importance.png', dpi=300, bbox_inches='tight')
print("feature_importance.png saved")

# EXAMPLE OF REAL PREDICTION

print(f"\nEXAMPLE OF PREDICTION")
print(f"{'='*60}")

customer_test = X_test_scaled[0:1]  

pred = model.predict(customer_test)[0]
proba = model.predict_proba(customer_test)[0]

print(f"Prediction: {'CHURN (customer leaves)' if pred == 1 else 'NO CHURN (customer stays)'}")
print(f"Probability No Churn: {proba[0]:.2%}")
print(f"Probability Churn: {proba[1]:.2%}")

if proba[1] > 0.7:
    print(f"\nRECOMMENDED ACTION: Call this customer and offer a discount/promotion")

# FINAL SUMMARY

print(f"\n{'='*60}")
print(f"Analysis completed")
print(f"{'='*60}")
print(f"Model: Random Forest Classifier")
print(f"Accuracy: {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall: {recall:.2%}")
print(f"Files saved in: output/")
print(f"{'='*60}")