#!/usr/bin/env python
# coding: utf-8
                                             ---# EMPLOYEE PERFORMANCE PREDICTION USING ML # ---- 
# In[1]:


# Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize


# In[3]:


# Load the Dataset
# Load your HR dataset (ensure hr_dataset.csv is in the same folder)
df = pd.read_csv("HR_Analytics.csv")

print("✅ Dataset Loaded Successfully!")
print(df.head())
print(df.info())


# In[4]:


# Data Cleaning & Preprocessing 
# Drop irrelevant columns if they exist
df = df.drop(columns=['EmployeeID'], errors='ignore')

# Drop rows with missing target (PerformanceRating)
df = df.dropna(subset=['PerformanceRating'])

# Encode categorical columns
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col].astype(str))

# Replace any remaining NaN with median values
df = df.fillna(df.median(numeric_only=True))

# Ensure PerformanceRating is integer type
df['PerformanceRating'] = df['PerformanceRating'].astype(int)

print("\n✅ Encoded & Cleaned Data Preview:")
print(df.head())


# In[5]:


# Exploratory Data Analysis (EDA) 
plt.figure(figsize=(6,4))
sns.countplot(x='PerformanceRating', data=df, palette='viridis')
plt.title("Distribution of Performance Ratings")
plt.show()

plt.figure(figsize=(8,5))
if 'Department' in df.columns and 'JobSatisfaction' in df.columns:
    sns.barplot(x='Department', y='JobSatisfaction', data=df)
    plt.title("Average Job Satisfaction by Department")
    plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()


# In[6]:


# Feature Selection & Split

if 'PerformanceRating' not in df.columns:
    raise ValueError("❌ 'PerformanceRating' column not found in dataset!")

X = df.drop('PerformanceRating', axis=1)
y = df['PerformanceRating']

# Ensure there are no NaN or infinite values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n✅ Data Split Done!")
print("Training Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])


# In[9]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_lr = LogisticRegression(max_iter=5000)
model_lr.fit(X_train_scaled, y_train)
y_pred_lr = model_lr.predict(X_test_scaled)


# In[10]:


#  Train Logistic Regression 

try:
    model_lr = LogisticRegression(max_iter=1000)
    model_lr.fit(X_train, y_train)

    y_pred_lr = model_lr.predict(X_test)
    print("\n📈 Logistic Regression Report:\n")
    print(classification_report(y_test, y_pred_lr))
except Exception as e:
    print("\n❌ Error in Logistic Regression:", e)
    print("👉 Check if target variable is numeric and has at least 2 classes.")


# In[11]:


# Train Random Forest Classifier 
model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
model_rf.fit(X_train, y_train)

y_pred_rf = model_rf.predict(X_test)
print("\n🌲 Random Forest Classification Report:\n")
print(classification_report(y_test, y_pred_rf))


# In[12]:


# Confusion Matrix Visualization 
cm = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - Random Forest")
plt.show()


# In[14]:


# ===============================
# 📈 Step 9: ROC Curve (Multi-class Compatible)
# ===============================
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
from itertools import cycle

# Get the unique classes
classes = np.unique(y)
y_bin = label_binarize(y_test, classes=classes)
n_classes = y_bin.shape[1]

# Predict probabilities
y_score = model_rf.predict_proba(X_test)

# Compute ROC curve and ROC area for each class
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot all ROC curves
plt.figure(figsize=(8, 6))
colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'red'])
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'Class {classes[i]} (AUC = {roc_auc[i]:0.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Random Forest (Multi-Class)')
plt.legend(loc="lower right")
plt.show()

print("✅ ROC Curve generated successfully!")


# In[15]:


# Feature Importance 
importances = model_rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10,6))
sns.barplot(x=importances[indices], y=X.columns[indices], palette='mako')
plt.title("Top Performance Drivers (Feature Importance)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()


# In[16]:


# Summary 
print("\n✅ Project Completed Successfully!")
print("Best Model: Random Forest (Higher Accuracy & Interpretability)")
print("Top Drivers: JobSatisfaction, YearsAtCompany, WorkLifeBalance, MonthlyIncome")

                                                        # END OF PROJECT 