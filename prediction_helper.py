# prediction_helper.py
# All rights reserved - codebasics ML course

import pandas as pd
from joblib import load

# -----------------------------
# 1️⃣ Load models and scalers
# -----------------------------
model_rest = load("artifacts/model_rest.joblib")
model_young = load("artifacts/model_young.joblib")
scaler_rest = load("artifacts/scaler_rest.joblib")
scaler_young = load("artifacts/scaler_young.joblib")

model_with_lifestyle = load("artifacts/model_with_lifestyle.joblib")
scaler_with_lifestyle = load("artifacts/scaler_with_lifestyle.joblib")


# -----------------------------
# 2️⃣ Feature engineering helpers
# -----------------------------
def calculate_normalized_risk(medical_history):
    risk_scores = {
        "diabetes": 6,
        "heart disease": 8,
        "high blood pressure": 6,
        "thyroid": 5,
        "no disease": 0,
        "none": 0
    }
    diseases = medical_history.lower().split(" & ")
    total_risk_score = sum(risk_scores.get(d, 0) for d in diseases)
    max_score = 14
    min_score = 0
    return (total_risk_score - min_score) / (max_score - min_score)


def calculate_lifestyle_risk_score(physical_activity, stress_level):
    pa_score = {'High': 0, 'Medium': 1, 'Low': 4}
    stress_score = {'Low': 0, 'Medium': 1, 'High': 4}
    return pa_score.get(physical_activity, 1) + stress_score.get(stress_level, 1)


# -----------------------------
# 3️⃣ Scaling function
# -----------------------------
def handle_scaling(age, df, use_lifestyle=False):
    if use_lifestyle:
        scaler_object = scaler_with_lifestyle
    else:
        if age <= 25:
            scaler_object = scaler_young
        else:
            scaler_object = scaler_rest

    cols_to_scale = scaler_object['cols_to_scale']
    scaler = scaler_object['scaler']

    # Add missing columns with zeros
    for col in cols_to_scale:
        if col not in df.columns:
            df[col] = 0

    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    return df


# -----------------------------
# 4️⃣ V1 preprocessing
# -----------------------------
def preprocess_input(input_dict):
    expected_columns = [
        'age', 'number_of_dependants', 'income_lakhs', 'insurance_plan', 'genetical_risk', 'normalized_risk_score',
        'gender_Male', 'region_Northwest', 'region_Southeast', 'region_Southwest',
        'marital_status_Unmarried', 'bmi_category_Obesity', 'bmi_category_Overweight',
        'bmi_category_Underweight', 'smoking_status_Occasional', 'smoking_status_Regular',
        'employment_status_Salaried', 'employment_status_Self-Employed'
    ]
    df = pd.DataFrame(0, columns=expected_columns, index=[0])

    # Numeric features
    df['age'] = input_dict.get('Age', 0)
    df['number_of_dependants'] = input_dict.get('Number of Dependants', 0)
    df['income_lakhs'] = input_dict.get('Income in Lakhs', 0)
    df['genetical_risk'] = input_dict.get('Genetical Risk', 0)

    # Normalized medical risk
    df['normalized_risk_score'] = calculate_normalized_risk(input_dict.get('Medical History', 'No Disease'))

    # Categorical features
    if input_dict.get('Gender') == 'Male':
        df['gender_Male'] = 1

    region = input_dict.get('Region')
    if region == 'Northwest': df['region_Northwest'] = 1
    elif region == 'Southeast': df['region_Southeast'] = 1
    elif region == 'Southwest': df['region_Southwest'] = 1

    if input_dict.get('Marital Status') == 'Unmarried':
        df['marital_status_Unmarried'] = 1

    bmi = input_dict.get('BMI Category')
    if bmi == 'Obesity': df['bmi_category_Obesity'] = 1
    elif bmi == 'Overweight': df['bmi_category_Overweight'] = 1
    elif bmi == 'Underweight': df['bmi_category_Underweight'] = 1

    smoking = input_dict.get('Smoking Status')
    if smoking == 'Occasional': df['smoking_status_Occasional'] = 1
    elif smoking == 'Regular': df['smoking_status_Regular'] = 1

    employment = input_dict.get('Employment Status')
    if employment == 'Salaried': df['employment_status_Salaried'] = 1
    elif employment == 'Self-Employed': df['employment_status_Self-Employed'] = 1

    insurance_plan_map = {'Bronze': 1, 'Silver': 2, 'Gold': 3}
    df['insurance_plan'] = insurance_plan_map.get(input_dict.get('Insurance Plan'), 1)

    # Scaling
    df = handle_scaling(df['age'].iloc[0], df, use_lifestyle=False)

    return df


# -----------------------------
# 5️⃣ V2 preprocessing
# -----------------------------
def preprocess_input_v2(input_dict):
    df = preprocess_input(input_dict)

    # Remove columns not part of v2 model
    for col in ['genetical_risk', 'income_level']:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

    # Add lifestyle feature
    df['life_style_risk_score'] = calculate_lifestyle_risk_score(
        input_dict.get('Physical Activity', 'Medium'),
        input_dict.get('Stress Level', 'Medium')
    )

    # Scale using v2 scaler
    df = handle_scaling(input_dict['Age'], df, use_lifestyle=True)

    # Keep only columns that v2 model expects, in correct order
    expected_cols = model_with_lifestyle.feature_names_in_.tolist()
    df = df[expected_cols]

    return df, df['life_style_risk_score'].iloc[0]


# -----------------------------
# 6️⃣ Prediction function
# -----------------------------
def predict(input_dict):
    has_lifestyle = 'Physical Activity' in input_dict and 'Stress Level' in input_dict

    if has_lifestyle:
        input_df, lifestyle_score = preprocess_input_v2(input_dict)
        prediction = model_with_lifestyle.predict(input_df)
        return {
            "insurance_cost": int(prediction[0]),
            "lifestyle_risk_score": lifestyle_score,
            "model_version": "v2_lifestyle"
        }

    # v1 path
    input_df = preprocess_input(input_dict)
    if input_dict.get('Age', 0) <= 25:
        prediction = model_young.predict(input_df)
    else:
        prediction = model_rest.predict(input_df)
    return {
        "insurance_cost": int(prediction[0]),
        "model_version": "v1"
    }

