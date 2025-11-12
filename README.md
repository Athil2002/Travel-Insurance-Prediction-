
---

## 🎯 Objective

To develop a predictive model that identifies potential travel insurance buyers based on customer profile data, enabling insurance companies to target the right audience efficiently.

---

## 🧠 Methodology

### 1. Data Understanding
- Dataset contains attributes such as **Age, Employment Type, Annual Income, Family Members, Chronic Diseases, Frequent Flyer**, etc.
- Target variable: `TravelInsurance` (1 = Purchased, 0 = Not Purchased)

### 2. Data Preprocessing
- Handled missing values using **SimpleImputer**
- Encoded categorical features using **OneHotEncoder**
- Scaled numeric features with **StandardScaler**
- Split data into **80% training** and **20% testing**

### 3. Exploratory Data Analysis (EDA)
- Distribution plots for Age, Income, Family Members
- Correlation heatmap between numeric features
- Comparison of travel insurance purchase rate by categories (GraduateOrNot, FrequentFlyer)
- Outlier detection and handling

### 4. Model Building
Implemented and compared three models:
- **Logistic Regression**
- **Random Forest Classifier**
- **Gradient Boosting Classifier**

### 5. Evaluation Metrics
Each model was evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|--------|-----------|------------|--------|-----|----------|
| Logistic Regression | 0.76 | 0.75 | 0.51 | 0.61 | 0.76 |
| Random Forest | 0.79 | 0.76 | 0.58 | 0.66 | 0.76 |
| **Gradient Boosting** | **0.82** | **0.89** | **0.56** | **0.69** | **0.79** |

✅ **Gradient Boosting Classifier** was selected as the best-performing model.

---

## 💡 Key Insights

- **Age** and **Annual Income** are strong predictors of travel insurance purchase.
- **Frequent Flyers** and those who have **travelled abroad before** are more likely to buy insurance.
- Customers with **higher income** and **fewer dependents** showed higher purchase rates.

---

## 🔍 Sample Prediction

```python
import joblib, pandas as pd

model = joblib.load("best_model.joblib")

sample = pd.DataFrame([{
    "Age": 35,
    "Employment Type": "Private Sector/Self Employed",
    "GraduateOrNot": "Yes",
    "AnnualIncome": 600000,
    "FamilyMembers": 3,
    "ChronicDiseases": 0,
    "FrequentFlyer": "Yes",
    "EverTravelledAbroad": "Yes"
}])

print("Predicted:", model.predict(sample))
