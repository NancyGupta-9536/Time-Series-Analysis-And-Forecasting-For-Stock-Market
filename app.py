import streamlit as st
import pandas as pd
from src.data_preprocessing import load_data, preprocess

st.title('📈 Stock Market Forecasting App')

uploaded_file = st.file_uploader('Upload CSV', type=['csv'])
if uploaded_file:
    df = load_data(uploaded_file)
    df = preprocess(df)
    st.line_chart(df['Close'])
