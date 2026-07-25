import streamlit as st
import pandas as pd
from utils.prediction import predict_stock
from utils.rag import ask_rag
from utils.comparison import load_metrics

st.set_page_config(
    page_title="Stock Market Intelligence System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"

)

st.title("📈 Stock Market Intelligence System")

st.markdown("""
### AI Powered Stock Prediction & Financial Intelligence

This application provides:

- 📈 Stock Price Prediction
- 🤖 AI Chat using RAG
- 📊 Model Comparison
""")

st.divider()

tab1, tab2, tab3 = st.tabs(
    ["📈 Predictions", "🤖 Chat", "📊 Comparison"]
)


with tab1:

    st.header("📈 Stock Prediction")

    stocks = {
    "Sensex": "data/features/Sensex.csv",
    "Reliance": "data/features/Reliance.csv",
    "TCS": "data/features/TCS.csv",
    "Infosys": "data/features/Infosys.csv",
    "HDFC Bank": "data/features/HDFC_Bank.csv"
}

    selected_stock = st.selectbox(
        "Select Stock",
        list(stocks.keys())
    )

    df = pd.read_csv(stocks[selected_stock])

    prediction, confidence = predict_stock(df)

    direction = "⬆️ UP" if prediction == 1 else "⬇️ DOWN"

    st.success(f"Selected Stock: {selected_stock}")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Direction",
            direction
        )

    with col2:
        st.metric(
            "Confidence",
            f"{confidence*100:.2f}%"
        )

    st.subheader("Latest Stock Data")

    st.dataframe(df.tail())



with tab2:

    st.header("🤖 AI Chat")

    question = st.text_input(
        "Ask a question"
    )

    if st.button("Ask"):

        with st.spinner("Thinking..."):

            answer = ask_rag(question)

        st.success(answer)

with tab3:

    st.header("📊 Model Comparison")

    metrics, feature_importance = load_metrics()

    st.subheader("Model Metrics")
    st.dataframe(metrics)

    st.subheader("Feature Importance")
    st.bar_chart(
        feature_importance.set_index(feature_importance.columns[0])
    )


    st.divider()

st.caption(
    "Developed by Siddharth Yadav | B.Tech CSDS | JSS University Noida"
)