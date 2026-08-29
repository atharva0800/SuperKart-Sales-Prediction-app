import numpy as np
import joblib
import pandas as pd
from flask import Flask, request, jsonify

superkart_api = Flask("SuperKart sales Price Predictor")
model = joblib.load("superkart_model.joblib")

@superkart_api.get('/')
def home():
    return "Welcome to the SuperKart sales Price Prediction API!"

@superkart_api.post('/v1/predict')
def predict_sales_price():
    sales_data = request.get_json()
    sample = {
        'Product_Weight': sales_data['Product_Weight'],
        'Product_Sugar_Content': sales_data['Product_Sugar_Content'],
        'Product_Allocated_Area': sales_data['Product_Allocated_Area'],
        'Product_MRP': sales_data['Product_MRP'],
        'Store_Size': sales_data['Store_Size'],
        'Store_Location_City_Type': sales_data['Store_Location_City_Type'],
        'Store_Type': sales_data['Store_Type'],
        'Store_age': sales_data['Store_age'],
        'Product_Type_Category': sales_data['Product_Type_Category'],
        'Product_Id_char': sales_data['Product_Id_char']
      }
    input_data = pd.DataFrame([sample])
    predicted_price = model.predict(input_data).tolist()[0]
    return jsonify({'Predicted Price (in dollars)': round(float(predicted_price), 2)})

@superkart_api.post('/v1/predictbatch')
def predict_sales_batch():
    file = request.files['file']
    df = pd.read_csv(file)

    # The CSV already contains engineered features, but we map 'Store_Age_Years' to 'Store_age'
    # to match the model's internal feature names used during training.
    if 'Store_Age_Years' in df.columns:
        df['Store_age'] = df['Store_Age_Years']

    # List of features exactly as the model pipeline was trained
    required_features = ['Product_Weight', 'Product_Sugar_Content', 'Product_Allocated_Area', 
                         'Product_MRP', 'Store_Size', 'Store_Location_City_Type', 
                         'Store_Type', 'Store_age', 'Product_Type_Category', 'Product_Id_char']
    
    # Filter and reorder to match model expectations
    input_df = df[required_features]

    raw_predictions = model.predict(input_df).tolist()
    final_predictions = [round(float(p), 2) for p in raw_predictions]

    output_dict = dict(zip(df.index.astype(str).tolist(), final_predictions))
    return jsonify(output_dict)

if __name__ == '__main__':
    superkart_api.run(debug=True)
