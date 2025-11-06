**🧠 Project Overview:**
**Title:**

**Employee Performance Prediction using ML**

**🎯 Objective:**
To predict employee performance or attrition (whether an employee is likely to leave or stay) using machine learning models.
This helps HR teams identify key performance drivers, reduce attrition, and make data-driven workforce planning decisions.

**Project Breakdown**
**1️⃣ Dataset — hr_dataset.csv**

You can either create or download an HR dataset.
A typical HR dataset includes the following columns:

Feature	Description
EmployeeID	Unique ID for each employee
Age	Employee age
Gender	Male/Female
Department	HR, Sales, IT, etc.
Education	Level of education
ExperienceYears	Total work experience
MonthlyIncome	Salary per month
JobSatisfaction	Rating (1–5)
PerformanceRating	Target variable (1 = Low, 2 = Medium, 3 = High)
WorkLifeBalance	Rating (1–4)
TrainingTimesLastYear	How many trainings attended
YearsAtCompany	Tenure
Attrition	Yes/No (optional target if predicting attrition)

**👉 You can use sample datasets from:**

Kaggle: HR Analytics Dataset

Or create your own in Excel and save as hr_dataset.csv

## 🧰 Tools Used
- Python
- Pandas, Numpy
- Scikit-learn
- Matplotlib, Seaborn

## 📊 Workflow
1. Data Preprocessing & Cleaning
2. Exploratory Data Analysis (EDA)
3. Model Training (Logistic Regression, Random Forest)
4. Evaluation (Confusion Matrix, ROC)
5. Feature Importance Analysis

## 🔍 Key Insights
- Job Satisfaction and Work-Life Balance were the strongest predictors of high performance.
- Employees with low satisfaction and high overtime are more likely to underperform.
- Random Forest outperformed Logistic Regression with higher accuracy and AUC.

## 🎓 Learning Outcome
This project demonstrates how **Machine Learning enhances HR Analytics**, enabling:
- Data-driven employee evaluation
- Prediction of potential attrition
- Targeted performance improvement programs

**Why This Project Is Important**

💼 HR Analytics Impact: Helps organizations optimize workforce efficiency.

📈 Data-Driven Decisions: HR can focus on key improvement areas.

⚙️ ML Application: Demonstrates classification and feature importance.

🧭 Career Skill: Valuable project for AI, HR Analytics, and Data Science portfolios.

**📊 Which Model Is Best and Why?**
Model	Accuracy	Strength	When to Use
Logistic Regression	Simple, interpretable	Works well for linear data	When features are less complex
Random Forest	High accuracy, captures non-linearity	Robust to overfitting	When dataset is large and has complex patterns

**✅ Final Recommendation:**
Random Forest gives better prediction accuracy and deeper insight into important factors, making it the best model for HR performance prediction.
