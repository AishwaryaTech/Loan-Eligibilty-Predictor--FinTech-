import pandas as pd
import numpy as np
import joblib
import os
import sys

class DecisionEngine:
    def __init__(self):
        try:
            self.model = joblib.load('loan_approval_model.pkl')
            self.scaler = joblib.load('scaler.pkl')
            self.encoders = joblib.load('label_encoders.pkl')
        except FileNotFoundError:
            print("ERROR: Model files not found!")
            print("Please run 'python model_pipeline.py' first to train the models.")
            sys.exit(1)
            
    def basic_eligibility_rules(self, data):
        """
        Step 1: Implementing If-Else logic for basic eligibility rules.
        Reduces processing time by fast-failing obvious rejections.
        """
        # Rule 1: Instant rejection for terrible credit history
        if data['Credit_History'] == 0.0:
            return False, "Rejected by Basic Rules: Poor Credit History."
            
        # Rule 2: Instant rejection for extremely low income
        total_income = data['ApplicantIncome'] + data['CoapplicantIncome']
        if total_income < 1000:
            return False, "Rejected by Basic Rules: Income below minimum threshold."
            
        return True, "Passed basic screening. Proceeding to AI Risk Scorer..."
        
    def predict(self, applicant_data):
        print("\n[System] Running Initial Screening...")
        is_eligible, message = self.basic_eligibility_rules(applicant_data)
        print(f"[System] {message}")
        
        if not is_eligible:
            return "REJECTED"
            
        print("[System] Running AI Credit Risk Scorer...")
        
        # Prepare data dictionary into DataFrame
        input_df = pd.DataFrame([applicant_data])
        
        try:
            # Encode Categorical Variables safely
            input_df['Gender'] = self.encoders['Gender'].transform([applicant_data['Gender']])[0]
            input_df['Marital_Status'] = self.encoders['Marital_Status'].transform([applicant_data['Marital_Status']])[0]
            input_df['Dependents'] = self.encoders['Dependents'].transform([str(applicant_data['Dependents'])])[0]
            input_df['Education'] = self.encoders['Education'].transform([applicant_data['Education']])[0]
            input_df['Property_Area'] = self.encoders['Property_Area'].transform([applicant_data['Property_Area']])[0]
        except ValueError as e:
            print(f"[Error] Encoding issue: {e}. Ensure inputs match expected categories exactly.")
            return "ERROR"
            
        # Select features in exact order as training
        features = [
            'Gender', 'Marital_Status', 'Dependents', 'Education', 'ApplicantIncome',
            'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
            'Property_Area'
        ]
        
        input_features = input_df[features]
        
        # Scale features
        scaled_features = self.scaler.transform(input_features)
        
        # Predict using trained model
        prediction = self.model.predict(scaled_features)
        
        if prediction[0] == 1:
            return "APPROVED"
        else:
            return "REJECTED"

def main():
    print("\n" + "="*60)
    print(" Dyashin Technosoft - Automated Decision Engine Frontend")
    print("="*60)
    print("Welcome to the Loan Eligibility Application System.")
    print("Please fill out the form below:\n")
    
    try:
        gender = input("Gender (Male/Female) [Male]: ").strip().capitalize() or "Male"
        marital = input("Marital Status (Married/Single) [Married]: ").strip().capitalize() or "Married"
        dependents = input("Dependents (0/1/2/3+) [0]: ").strip() or "0"
        
        education_input = input("Education (Graduate/Not Graduate) [Graduate]: ").strip().title() or "Graduate"
        if "Not" in education_input:
            education = "Not Graduate"
        else:
            education = "Graduate"
            
        app_income = float(input("Applicant Income in $ (e.g., 5000) [5000]: ") or 5000)
        coapp_income = float(input("Coapplicant Income in $ (e.g., 0) [0]: ") or 0)
        loan_amount = float(input("Loan Amount (in thousands, e.g., 150) [150]: ") or 150)
        loan_term = float(input("Loan Term (in days, e.g., 360) [360]: ") or 360)
        credit_history = float(input("Credit History (1.0 for Good, 0.0 for Bad) [1.0]: ") or 1.0)
        property_area = input("Property Area (Urban/Semiurban/Rural) [Urban]: ").strip().capitalize() or "Urban"
        
        applicant_data = {
            'Gender': gender,
            'Marital_Status': marital,
            'Dependents': dependents,
            'Education': education,
            'ApplicantIncome': app_income,
            'CoapplicantIncome': coapp_income,
            'LoanAmount': loan_amount,
            'Loan_Amount_Term': loan_term,
            'Credit_History': credit_history,
            'Property_Area': property_area
        }
        
        # Instantiate engine and predict
        engine = DecisionEngine()
        result = engine.predict(applicant_data)
        
        print("\n" + "="*60)
        print(f" FINAL DECISION: *** {result} *** ")
        print("="*60 + "\n")
        
    except ValueError as e:
        print(f"\n[Error] Invalid input provided. Please enter correct numeric or categorical values. Details: {e}")
    except KeyboardInterrupt:
        print("\n[System] Application Form aborted by user.")

if __name__ == '__main__':
    main()
