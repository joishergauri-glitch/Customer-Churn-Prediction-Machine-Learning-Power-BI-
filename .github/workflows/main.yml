# Customer Churn Prediction (Machine Learning + Power BI)

## Project Overview
Customer churn (when customers stop using a service) is a major challenge for businesses.  
This project predicts which customers are likely to churn using **Python (Random Forest)** and visualizes insights through an interactive **Power BI dashboard**.

## Dataset
- [Telco Customer Churn Dataset - Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn)
- Includes customer demographics, service usage, billing details, and churn information.

## Steps Performed
1. **Data Cleaning & Preprocessing**  
   - Converted categorical features using Label Encoding.  
   - Handled missing values in numeric columns.  

2. **Exploratory Data Analysis (EDA)**  
   - Analyzed churn distribution across features like Contract type, Payment method, and tenure.

3. **Machine Learning Model**  
   - Trained a **Random Forest Classifier** to predict churn.  
   - Evaluated using Accuracy, Confusion Matrix, and Classification Report.  
   - Exported **predictions with churn probabilities** for each customer.

4. **Power BI Dashboard**  
   - KPI Cards: Total Customers, Average Churn Probability, Total High-Risk Customers.  
   - Bar Charts: Churn by Contract, Payment Method, and Internet Service.  
   - Pie Chart: Churn vs Not Churn.  
   - Table: Top 10 high-risk customers for retention campaigns.

## Deliverables
- `churn_model.py` → Python code for preprocessing, model training, and predictions.  
- `churn_model.pkl` → Saved trained model.  
- `predictions.csv` → Scored dataset for Power BI.  
- `churn_dashboard.pbix` → Power BI interactive dashboard.  

## Key Insights
- Customers on month-to-month contracts have higher churn probability.  
- Certain payment methods (e.g., electronic check) are more prone to churn.  
- High-risk customers can be targeted with retention campaigns.

## How to Run
1. Clone the repository.  
2. Install required Python libraries:  
   ```bash
   pip install pandas numpy scikit-learn xgboost joblib
