import pandas as pd
import numpy as np

def generate_synthetic_data(num_samples=1000):
    """
    Generates a synthetic dataset for Loan Eligibility Prediction based on 
    the parameters described in the Fintech Case Study.
    """
    print("Generating synthetic loan application data...")
    np.random.seed(42)
    
    data = {
        'Applicant_ID': [f'APP{str(i).zfill(4)}' for i in range(1, num_samples + 1)],
        'Gender': np.random.choice(['Male', 'Female', np.nan], num_samples, p=[0.6, 0.35, 0.05]),
        'Marital_Status': np.random.choice(['Married', 'Single', np.nan], num_samples, p=[0.65, 0.3, 0.05]),
        'Dependents': np.random.choice(['0', '1', '2', '3+', np.nan], num_samples, p=[0.5, 0.2, 0.15, 0.1, 0.05]),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], num_samples, p=[0.75, 0.25]),
        'ApplicantIncome': np.random.normal(5000, 2000, num_samples).astype(int),
        'CoapplicantIncome': np.random.normal(1500, 1000, num_samples).astype(int),
        'LoanAmount': np.random.normal(150, 50, num_samples).astype(int),
        'Loan_Amount_Term': np.random.choice([120, 240, 360, 480, np.nan], num_samples, p=[0.05, 0.1, 0.75, 0.05, 0.05]),
        'Credit_History': np.random.choice([1.0, 0.0, np.nan], num_samples, p=[0.75, 0.15, 0.1]),
        'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], num_samples, p=[0.35, 0.35, 0.3])
    }
    
    df = pd.DataFrame(data)
    
    # Ensure positive/logical values for numericals
    df['ApplicantIncome'] = df['ApplicantIncome'].apply(lambda x: max(1000, x))
    df['CoapplicantIncome'] = df['CoapplicantIncome'].apply(lambda x: max(0, x))
    df['LoanAmount'] = df['LoanAmount'].apply(lambda x: max(10, x))
    
    # Logic to determine Loan_Status (making the target variable dependent on features so models can learn)
    approval_prob = np.zeros(num_samples)
    
    for i in range(num_samples):
        prob = 0.5
        # Credit history is the most important factor
        if df['Credit_History'].iloc[i] == 1.0:
            prob += 0.3
        elif df['Credit_History'].iloc[i] == 0.0:
            prob -= 0.4
            
        # Income to loan ratio
        total_income = df['ApplicantIncome'].iloc[i] + df['CoapplicantIncome'].iloc[i]
        loan_val = df['LoanAmount'].iloc[i] * 1000  # LoanAmount is in thousands
        if total_income > (loan_val / 10):
            prob += 0.1
        else:
            prob -= 0.1
            
        # Education bonus
        if df['Education'].iloc[i] == 'Graduate':
            prob += 0.05
            
        prob = max(0.05, min(0.95, prob))
        approval_prob[i] = prob
        
    # Generate labels
    df['Loan_Status'] = [np.random.choice(['Y', 'N'], p=[p, 1-p]) for p in approval_prob]
    
    # Save to CSV
    file_path = 'loan_dataset.csv'
    df.to_csv(file_path, index=False)
    print(f"Synthetic dataset '{file_path}' created successfully with {num_samples} records.")

if __name__ == '__main__':
    generate_synthetic_data()
