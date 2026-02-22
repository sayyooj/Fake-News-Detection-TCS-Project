import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Sample dataset (small demo dataset)
data = {
    "text": [
        "The government passed a new education policy today",
        "Aliens have landed in New York City",
        "Scientists discovered a new species of bird",
        "Drinking bleach cures coronavirus instantly"
    ],
    "label": ["real", "fake", "real", "fake"]
}

df = pd.DataFrame(data)

# Convert text into numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])

# Train model
model = LogisticRegression()
model.fit(X, df["label"])

# Streamlit UI
st.title("Fake News Detection System")

user_input = st.text_area("Enter News Text:")

if st.button("Predict"):
    input_vector = vectorizer.transform([user_input])
    prediction = model.predict(input_vector)
    st.success(f"Prediction: {prediction[0].upper()}")