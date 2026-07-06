import streamlit as st
import pandas as pd
import joblib

# Set up page config
st.set_page_config(page_title="E-Commerce Churn Predictor", layout="centered")
st.title("📊 Customer Churn Prediction Dashboard")
st.write("Enter the customer details below to calculate the probability of churn.")

# 1. Load the saved model and features
model = joblib.load('churn_rf_model.pkl')
model_features = joblib.load('model_features.pkl')

# 2. Build the input form for the user
with st.form("customer_form"):
    st.subheader("Customer Demographics & Behavior")

    # Numerical Fields (We'll use standard inputs/sliders)
    tenure = st.slider("Tenure (Months)", min_value=0, max_value=60, value=12)
    warehouse_dist = st.slider("Distance from Warehouse to Home (KM)", min_value=1, max_value=100, value=10)
    complains = st.selectbox("Has raised a complaint in the last month?", options=["No", "Yes"])
    cashback = st.number_input("Average Cashback Amount ($)", min_value=0, max_value=500, value=150)
    satisfaction = st.slider("Satisfaction Score", min_value=1, max_value=5, value=3)

    # Submit button
    submitted = st.form_submit_button("Predict Churn Risk")

if submitted:
    # 3. Recreate a single-row DataFrame matching training structure
    # Start with zeros for all one-hot encoded columns
    input_data = {col: 0 for col in model_features}

    # Fill in the known numerical fields
    input_data['Tenure'] = tenure
    input_data['WarehouseToHome'] = warehouse_dist
    input_data['Complain'] = 1 if complains == "Yes" else 0
    input_data['CashbackAmount'] = cashback
    input_data['SatisfactionScore'] = satisfaction

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # 4. Make Prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1] # Get probability of class 1 (churn)

    # 5. Display Result
    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ **High Churn Risk!** There is a **{probability*100:.1f}%** chance this customer will leave.")
        st.write("💡 *Recommendation: Offer a discount coupon or custom reward points immediately.*")
    else:
        st.success(f"✅ **Low Churn Risk.** This customer is likely to stay (Churn probability: **{probability*100:.1f}%**).")
