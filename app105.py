import streamlit as st
import pickle
from sklearn.datasets import load_breast_cancer

# Load model
with open("logistic_regression.pkl", "rb") as file:
    model = pickle.load(file)

# Dataset
data = load_breast_cancer()

st.title("Breast Cancer Prediction App")

st.write("Enter feature values below:")

features = []

for feature in data.feature_names:
    value = st.number_input(feature, value=0.0)
    features.append(value)

if st.button("Predict"):

    prediction = model.predict([features])

    if prediction[0] == 1:
        st.success("Benign")
    else:
        st.error("Malignant")