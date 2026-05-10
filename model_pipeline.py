import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import joblib
import os

def run_pipeline():
    print("="*50)
    print(" Starting Loan Eligibility Model Pipeline ")
    print("="*50)
    
    # 1. Load Data
    dataset_path = 'loan_dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found. Please run generate_data.py first.")
        return
    
    df = pd.read_csv(dataset_path)
    print(f"Dataset loaded successfully. Shape: {df.shape}")
    
    # 2. Data Visualization
    print("\n--- Generating Data Visualizations ---")
    os.makedirs('visualizations', exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    sns.histplot(df['ApplicantIncome'], bins=30, kde=True, color='blue')
    plt.title('Applicant Income Distribution')
    plt.savefig('visualizations/applicant_income_dist.png')
    plt.close()
    
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Credit_History', hue='Loan_Status', data=df)
    plt.title('Loan Status based on Credit History')
    plt.savefig('visualizations/credit_history_vs_status.png')
    plt.close()
    
    print("Visualizations saved in 'visualizations/' directory.")
    
    # 3. Handling Missing Data (Imputing Values)
    print("\n--- Handling Missing Data ---")
    cat_cols = ['Gender', 'Marital_Status', 'Dependents', 'Loan_Amount_Term', 'Credit_History']
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    num_cols = ['LoanAmount']
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
            
    print("Missing values successfully imputed.")
    
    # 4. Feature Engineering & Preprocessing
    print("\n--- Preprocessing Data ---")
    # Drop identifier
    df = df.drop('Applicant_ID', axis=1)
    
    # Encode categorical features
    label_encoders = {}
    cols_to_encode = ['Gender', 'Marital_Status', 'Dependents', 'Education', 'Property_Area', 'Loan_Status']
    for col in cols_to_encode:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        
    # Save encoders for the inference app
    joblib.dump(label_encoders, 'label_encoders.pkl')
    
    # Define features and target
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, 'scaler.pkl')
    
    # 5. Training Models
    print("\n--- Training Models ---")
    
    # Logistic Regression
    print("Training Logistic Regression Model...")
    lr_model = LogisticRegression(random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    lr_preds = lr_model.predict(X_test_scaled)
    lr_acc = accuracy_score(y_test, lr_preds)
    print(f"Logistic Regression Accuracy: {lr_acc:.4f}")
    
    # Support Vector Machine (SVM)
    print("Training SVM Model...")
    svm_model = SVC(kernel='linear', probability=True, random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    svm_preds = svm_model.predict(X_test_scaled)
    svm_acc = accuracy_score(y_test, svm_preds)
    print(f"SVM Accuracy: {svm_acc:.4f}")
    
    # Select Best Model
    best_model = lr_model if lr_acc >= svm_acc else svm_model
    model_name = "Logistic Regression" if lr_acc >= svm_acc else "SVM"
    print(f"\n=> Selected {model_name} as the final 'Loan Approval Classifier'.")
    
    # Save the best model
    joblib.dump(best_model, 'loan_approval_model.pkl')
    
    # 6. Confusion Matrix Visualization
    print("\n--- Evaluating Best Model ---")
    best_preds = best_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, best_preds)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Rejected', 'Approved'], 
                yticklabels=['Rejected', 'Approved'])
    plt.title(f'Confusion Matrix ({model_name})')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.savefig('visualizations/confusion_matrix.png')
    plt.close()
    
    print("Confusion matrix saved as 'visualizations/confusion_matrix.png'.")
    print("\nModel Training and Evaluation Complete! Ready for Deployment.")

if __name__ == '__main__':
    run_pipeline()
