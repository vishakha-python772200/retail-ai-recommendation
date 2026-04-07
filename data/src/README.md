# 🛒 Retail AI Recommendation System

A Machine Learning based Retail Recommendation System built using Python and Streamlit.

---

## 🚀 Project Overview

This project predicts which products a customer is likely to purchase based on their profile and provides smart product recommendations using:

- Machine Learning (Logistic Regression)
- Association Rule Mining (Apriori Algorithm)
- Hybrid Recommendation System

---

## 🎯 Features

✅ Predict probability of product purchase  
✅ Multi-product prediction (Bread, Milk, Butter, etc.)  
✅ Rule-based recommendations using Apriori  
✅ Hybrid recommendation system (ML + Rules)  
✅ Beautiful Streamlit UI  

---

## 🧠 Technologies Used

- Python  
- Pandas, NumPy  
- Scikit-learn  
- MLxtend (Apriori Algorithm)  
- Streamlit  
- Joblib  

---

## 📊 How It Works

1. User enters customer details  
2. ML models predict probability for each product  
3. Top 3 products are displayed  
4. Apriori rules generate recommendations  
5. Final hybrid recommendation is shown  

---
---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run web_app.py
