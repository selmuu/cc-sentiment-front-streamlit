import streamlit as st
import pandas as pd
import random
import pickle

st.title("Sentiment Analysis Demo")

text = st.text_input("Enter text")

with open("sentiment_model.pkl", "rb") as file:
    text_clf = pickle.load(file)

if st.button("Analyze"):
    prediction = text_clf.predict([text])
    st.markdown(f"Result: {prediction[0]}")
    