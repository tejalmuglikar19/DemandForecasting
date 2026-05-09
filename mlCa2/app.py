import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load the saved data
with open('model_data.pkl', 'rb') as f:
    data = pickle.load(f)
    model = data['model']
    le_stock = data['le_stock']
    le_country = data['le_country']
    all_stocks = data['all_stocks']
    all_countries = data['all_countries']

st.set_page_config(page_title="Inventory AI", layout="wide")

st.title("🚀 Smart Inventory Forecasting")

with st.container():
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📅 Temporal Factors")
        month = st.selectbox("Select Month", range(1, 13), index=4)
        day = st.slider("Select Day", 1, 31, 15)
        price = st.number_input("Unit Price ($)", min_value=0.01, value=2.50)

    with col2:
        st.subheader("📦 Product Details")
        # Dropdowns ensure the model gets valid data it has seen before
        selected_stock = st.selectbox("Product Stock Code", all_stocks)
        selected_country = st.selectbox("Target Country", all_countries)

if st.button("Analyze Demand", use_container_width=True):
    # Transform user text into the numbers the model expects
    stock_encoded = le_stock.transform([selected_stock])[0]
    country_encoded = le_country.transform([selected_country])[0]
    
    # Prepare input for prediction
    features = np.array([[month, day, stock_encoded, price, country_encoded]])
    prediction = model.predict(features)[0]
    
    # Logic: Demand cannot be negative
    final_pred = max(0, int(prediction))
    recommended = int(final_pred * 1.20) # 15% Safety Stock

    # Display Results
    st.divider()
    res1, res2, res3 = st.columns(3)
    res1.metric("Predicted Demand", f"{final_pred} Units")
    res2.metric("Safety Stock (20%)", f"{recommended - final_pred} Units")
    res3.metric("Total Order Recommendation", f"{recommended} Units")
    
    if final_pred > 50:
        st.warning("⚠️ High demand alert for this period!")
    else:
        st.success("✅ Stable demand predicted.")