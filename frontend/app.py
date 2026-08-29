import streamlit as st
import requests
import pandas as pd

st.title("SuperKart Sales Prediction")
backend_url = "http://backend:7860"

st.header("Online Inference")
weight = st.number_input("Product Weight", value=12.66)
sugar = st.selectbox("Product Sugar Content", ["Low Sugar", "Regular", "No Sugar"])
area = st.number_input("Product Allocated Area", value=0.027)
mrp = st.number_input("Product MRP", value=117.08)
size = st.selectbox("Store Size", ["Small", "Medium", "High"])
city = st.selectbox("Store Location City Type", ["Tier 1", "Tier 2", "Tier 3"])
store_type = st.selectbox("Store Type", ["Supermarket Type1", "Supermarket Type2", "Departmental Store", "Food Mart"])
id_char = st.selectbox("Product Id Char", ["FD", "NC", "DR"])
age = st.number_input("Store Age Years", value=16)
prod_cat = st.selectbox("Product Type Category", ["Perishable", "Non Perishable"])


input_data =  pd.DataFrame([{
        "Product_Weight": weight,
        "Product_Sugar_Content": sugar,
        "Product_Allocated_Area": area,
        "Product_MRP": mrp,
        "Store_Size": size,
        "Store_Location_City_Type": city,
        "Store_Type": store_type,
        "Product_Id_char": id_char,
        "Store_age": age,
        "Product_Type_Category": prod_cat
    }])

# Make prediction when the "Predict" button is clicked
if st.button("Predict", type="primary"):
    response = requests.post(f"{backend_url}/v1/predict", json=input_data.to_dict(orient='records')[0])
    if response.status_code == 200:
        # Fixed key mismatch: changed from 'Predicted Sales (in dollars)' to 'Predicted Price (in dollars)'
        prediction = response.json()['Predicted Price (in dollars)']
        st.success(f"Predicted Sales Total: ${prediction}")
    else:
        st.error(f"Unable to connect to the prediction API. Status code: {response.status_code}")


st.header("Batch Inference")
uploaded_file = st.file_uploader("Upload CSV", type="csv")
if uploaded_file is not None and st.button("Predict Batch"):
    files = {"file": uploaded_file.getvalue()}
    response = requests.post(f"{backend_url}/v1/predictbatch", files=files)
    if response.status_code == 200:
        st.json(response.json())
    else:
        st.error("Error in batch prediction.")
