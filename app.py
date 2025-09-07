import streamlit as st
import joblib

vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("lr_model.jb")

st.title("Fake news detector")
st.write("Enter the new article here below to check whether the news is real or fake!")

news_input = st.text_area("Enter the news article!: " , "")


if st.button("Check News"):
    if news_input.strip():
        transform_input = vectorizer.transform([news_input])
        prediction = model.predict(transform_input)

        if prediction[0] == 1:
            st.success("the news is Real")
        else:
            st.error("The news is fake")

    else:
        st.warning("Please enter some text to analyze!")
        