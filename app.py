import streamlit as st
import pandas as pd
import random
import pickle

st.title("Sentiment Analysis")

tab1, tab2 = st.tabs(["Analysis", "About"])

with tab1:

    text = st.text_input("Enter text")

    with open("sentiment_model.pkl", "rb") as file:
        text_clf = pickle.load(file)

    if st.button("Analyze"):
        prediction = text_clf.predict([text])
        prediction = prediction[0].title()
        if prediction == 'Positive':
            st.subheader(prediction, icon=":material/sentiment_satisfied:")
        elif prediction == 'Negative':
            st.subheader(prediction, icon=":material/sentiment_dissatisfied:")
        else:
            st.subheader(prediction, icon=":material/sentiment_neutral:")


with tab2:
    st.markdown("This sentiment analysis model was created using 70%/30% train/test split.")