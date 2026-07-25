# 📈 Stock Market Intelligence System

An AI-powered Stock Market Intelligence System that combines Machine Learning, Financial News Analysis, Retrieval-Augmented Generation (RAG), and Streamlit to provide stock predictions, financial insights, and interactive comparisons.

---

## 🚀 Features

- 📊 Stock Price Prediction using Machine Learning
- 📰 Financial News Collection
- 🧹 Data Cleaning & Feature Engineering
- 📈 Exploratory Data Analysis (EDA)
- 🤖 Random Forest Classification Model
- 💡 SHAP Explainability
- 🧠 AI Chat using RAG (Cohere + ChromaDB)
- 📉 Model Performance Comparison
- 🌐 Interactive Streamlit Dashboard

---

## 📂 Project Structure

```
Stock_Market_Intelligence_System/
│
├── data/
│   ├── cleaned/
│   ├── features/
│   └── news/
│
├── models/
│   ├── random_forest_model.pkl
│   ├── feature_importance.csv
│   └── model_metrics.csv
│
├── utils/
│   ├── prediction.py
│   ├── rag.py
│   └── comparison.py
│
├── app.py
├── requirements.txt
├── README.md
└── Stock_Market_Capstone.ipynb
```

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- ChromaDB
- Sentence Transformers
- Cohere API
- SHAP
- Joblib
- yFinance
- NewsAPI

---

## 📊 Machine Learning Model

Algorithm:

- Random Forest Classifier

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1 Score

Feature Importance visualization is included.

---

## 🧠 RAG Architecture

The chatbot uses:

- Sentence Transformers for embeddings
- ChromaDB as Vector Database
- Cohere Command-R Model
- Semantic Search

---

## ▶️ Run the Project

Install dependencies

```bash
pip install -r requirements.txt
```

Run Streamlit

```bash
streamlit run app.py
```

---

## 📌 Future Improvements

- Live Stock Market Data
- Real-time Financial News
- LSTM/Transformer Models
- Portfolio Recommendation
- Advanced Risk Analysis

---

## 👨‍💻 Author

Siddharth Yadav

B.Tech – Computer Science & Data Science
Roll no: J240212064

JSS University, Noida