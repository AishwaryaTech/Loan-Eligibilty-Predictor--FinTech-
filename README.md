# Loan Eligibility Predictor (Fintech AI Case Study)

**Company:** Dyashin Technosoft Pvt Ltd
**Domain:** Banking & Finance (Fintech)
**Tools:** Python, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn

## Overview
This project serves as a prototype for a bank's automated Decision Engine. The objective is to instantly assess low-risk loan applications based on customer financial history and automate the initial screening process. This helps minimize Non-Performing Assets (NPAs), standardizes approval criteria, and significantly accelerates time-to-decision.

## Project Structure
- `requirements.txt`: Python dependencies needed.
- `generate_data.py`: Generates a synthetic dataset (`loan_dataset.csv`) to simulate real banking application records.
- `model_pipeline.py`: Loads the data, performs imputation, visualization, feature scaling, and trains two models (Logistic Regression & SVM). It exports the best model and visualizations.
- `app.py`: A mock application form (Frontend CLI) that implements basic eligibility logic (If-Else) and uses the AI model to generate a final decision.
- `visualizations/`: Directory where the Confusion Matrix and other EDA plots are saved after running the pipeline.
- `*.pkl`: Pickled scaler, encoders, and the trained AI model.

## How to Run

### Step 1: Install Dependencies
Open your terminal and install the required Python packages:
```bash
pip install -r requirements.txt
```

### Step 2: Generate the Dataset
Create the synthetic loan data:
```bash
python generate_data.py
```
*This will create a file named `loan_dataset.csv` with 1,000 synthetic records.*

### Step 3: Run the Model Pipeline
Train the Machine Learning Models (Logistic Regression and SVM) and generate visualizations:
```bash
python model_pipeline.py
```
*This will handle missing data, visualize distributions, train the models, save the Confusion Matrix in the `visualizations` folder, and save the model files (`loan_approval_model.pkl`, etc.).*

### Step 4: Run the Interactive Web Dashboard (Streamlit)
To see the stunning, premium frontend UI we built for this engine, run the following command to launch the web app:
```bash
streamlit run streamlit_app.py
```
*This will open up an interactive form in your browser where you can input the details and get real-time AI assessments!*

### (Optional) Run the Command-Line Frontend
If you prefer testing via terminal, you can still run the CLI version:
```bash
python app.py
```
