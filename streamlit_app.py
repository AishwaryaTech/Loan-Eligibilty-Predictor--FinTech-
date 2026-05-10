import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration for a premium look
st.set_page_config(
    page_title="Dyashin Fintech - Decision Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling the application
st.markdown("""
<style>
    .stButton>button {
        background-color: #2e6bba;
        color: white;
        font-weight: 600;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        border: none;
        width: 100%;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #1a4b8c;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .header-box {
        padding: 2rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .header-box h1 {
        color: white;
        margin-bottom: 0.5rem;
    }
    .header-box h3 {
        color: #e0e0e0;
        font-weight: 400;
    }
    .result-approved {
        padding: 1.5rem;
        background-color: rgba(76, 175, 80, 0.1);
        border-left: 6px solid #4CAF50;
        border-radius: 8px;
        color: #2e7d32;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
        margin-top: 1rem;
    }
    .result-rejected {
        padding: 1.5rem;
        background-color: rgba(244, 67, 54, 0.1);
        border-left: 6px solid #f44336;
        border-radius: 8px;
        color: #c62828;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
        margin-top: 1rem;
    }
    .metric-box {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        border: 1px solid #e0e0e0;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)

class DecisionEngine:
    def __init__(self):
        try:
            self.model = joblib.load('loan_approval_model.pkl')
            self.scaler = joblib.load('scaler.pkl')
            self.encoders = joblib.load('label_encoders.pkl')
            self.feature_names = [
                'Gender', 'Marital_Status', 'Dependents', 'Education', 'ApplicantIncome',
                'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
                'Property_Area'
            ]
        except Exception as e:
            st.error(f"Error loading models. Please ensure 'model_pipeline.py' has been run. Details: {e}")
            st.stop()
            
    def basic_eligibility_rules(self, data):
        if data['Credit_History'] == 0.0:
            return False, "Rejected by Basic Rules: Poor Credit History."
        total_income = data['ApplicantIncome'] + data['CoapplicantIncome']
        if total_income < 1000:
            return False, "Rejected by Basic Rules: Income below minimum threshold."
        return True, "Passed basic screening. Proceeding to AI Risk Scorer..."
        
    def prepare_data(self, data_dict):
        input_df = pd.DataFrame([data_dict])
        
        # Safely encode categoricals
        input_df['Gender'] = input_df['Gender'].map(lambda x: x if x in self.encoders['Gender'].classes_ else self.encoders['Gender'].classes_[0])
        input_df['Gender'] = self.encoders['Gender'].transform(input_df['Gender'])
        
        input_df['Marital_Status'] = input_df['Marital_Status'].map(lambda x: x if x in self.encoders['Marital_Status'].classes_ else self.encoders['Marital_Status'].classes_[0])
        input_df['Marital_Status'] = self.encoders['Marital_Status'].transform(input_df['Marital_Status'])
        
        # Dependents could be read as float or string
        input_df['Dependents'] = input_df['Dependents'].astype(str).map(lambda x: x if x in self.encoders['Dependents'].classes_ else self.encoders['Dependents'].classes_[0])
        input_df['Dependents'] = self.encoders['Dependents'].transform(input_df['Dependents'])
        
        input_df['Education'] = input_df['Education'].map(lambda x: x if x in self.encoders['Education'].classes_ else self.encoders['Education'].classes_[0])
        input_df['Education'] = self.encoders['Education'].transform(input_df['Education'])
        
        input_df['Property_Area'] = input_df['Property_Area'].map(lambda x: x if x in self.encoders['Property_Area'].classes_ else self.encoders['Property_Area'].classes_[0])
        input_df['Property_Area'] = self.encoders['Property_Area'].transform(input_df['Property_Area'])
        
        input_features = input_df[self.feature_names]
        scaled_features = self.scaler.transform(input_features)
        
        return scaled_features

    def predict_single(self, applicant_data):
        is_eligible, message = self.basic_eligibility_rules(applicant_data)
        
        if not is_eligible:
            return "REJECTED", message, 0.0, None
            
        scaled_features = self.prepare_data(applicant_data)
        
        prediction = self.model.predict(scaled_features)[0]
        # Most sklearn models support predict_proba, if it's SVC we initialized it with probability=True
        probability = self.model.predict_proba(scaled_features)[0][1] 
        
        # Explainable AI via Feature Contributions (assuming linear model like Logistic Regression/Linear SVM)
        explanation_df = None
        if hasattr(self.model, 'coef_'):
            coefs = self.model.coef_[0]
            contributions = coefs * scaled_features[0]
            explanation_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Contribution': contributions
            }).sort_values(by='Contribution', ascending=True)
            
        if prediction == 1:
            return "APPROVED", "The AI Credit Risk Scorer has evaluated the profile and approved the loan.", probability, explanation_df
        else:
            return "REJECTED", "The AI Credit Risk Scorer has evaluated the profile and determined a high risk of default.", probability, explanation_df

    def predict_bulk(self, df):
        results = []
        probs = []
        for _, row in df.iterrows():
            data_dict = row.to_dict()
            is_elig, _ = self.basic_eligibility_rules(data_dict)
            if not is_elig:
                results.append("REJECTED (Basic Rules)")
                probs.append(0.0)
                continue
            
            try:
                scaled = self.prepare_data(data_dict)
                pred = self.model.predict(scaled)[0]
                prob = self.model.predict_proba(scaled)[0][1]
                results.append("APPROVED" if pred == 1 else "REJECTED")
                probs.append(prob)
            except Exception as e:
                results.append(f"ERROR: {e}")
                probs.append(0.0)
                
        df['AI_Decision'] = results
        df['Approval_Probability'] = [f"{p*100:.1f}%" for p in probs]
        return df

def calculate_emi(principal_thousands, annual_rate, term_days):
    """Calculates Equated Monthly Installment"""
    p = principal_thousands * 1000
    r = (annual_rate / 12) / 100 # monthly interest rate
    n = (term_days / 360) * 12 # total number of months
    
    if r == 0:
        return p / n
    emi = p * r * ((1 + r)**n) / (((1 + r)**n) - 1)
    return emi

def plot_probability_gauge(probability):
    """Generates a Plotly Gauge Chart for Risk Score"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = probability * 100,
        number = {'suffix': "%", 'font': {'size': 40}},
        title = {'text': "AI Approval Confidence", 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "rgba(0,0,0,0)"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#e0e0e0",
            'steps': [
                {'range': [0, 40], 'color': "#ff4b4b"},
                {'range': [40, 60], 'color': "#ffa600"},
                {'range': [60, 100], 'color': "#00cc96"}],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': probability * 100}
        }
    ))
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def plot_explanation(explanation_df):
    """Generates a horizontal bar chart showing feature impact"""
    # Create colors based on contribution direction
    explanation_df['Color'] = np.where(explanation_df['Contribution'] > 0, '#00cc96', '#ff4b4b')
    
    fig = px.bar(explanation_df, x='Contribution', y='Feature', orientation='h',
                 title='Why did the AI make this decision?',
                 labels={'Contribution': 'Impact on Approval', 'Feature': 'Applicant Attribute'},
                 color='Color', color_discrete_map="identity")
                 
    fig.update_layout(height=400, showlegend=False, 
                      xaxis=dict(showgrid=True, zeroline=True, zerolinecolor='black', zerolinewidth=2))
    return fig

def main():
    st.markdown("""
        <div class="header-box">
            <h1>🏦 Dyashin Technosoft</h1>
            <h3>Advanced Automated Decision Engine</h3>
        </div>
    """, unsafe_allow_html=True)
    
    engine = DecisionEngine()
    
    # Render Tabs
    tab1, tab2, tab3 = st.tabs(["📝 Single Application", "📂 Bulk Processing", "📈 Bank Portfolio Dashboard"])
    
    # -------------------------------------------------------------
    # TAB 1: Single Application
    # -------------------------------------------------------------
    with tab1:
        st.markdown("Assess an individual applicant and understand the AI's reasoning.")
        
        with st.form("loan_application_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Personal Details")
                gender = st.selectbox("Gender", ["Male", "Female"])
                marital = st.selectbox("Marital Status", ["Married", "Single"])
                dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
                education = st.selectbox("Education", ["Graduate", "Not Graduate"])
                property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
                
            with col2:
                st.subheader("Financial Details")
                app_income = st.number_input("Applicant Income ($)", min_value=0, value=5000, step=500)
                coapp_income = st.number_input("Coapplicant Income ($)", min_value=0, value=0, step=500)
                loan_amount = st.number_input("Loan Amount (in thousands)", min_value=10, value=150, step=10)
                loan_term = st.selectbox("Loan Term (in days)", [120.0, 240.0, 360.0, 480.0], index=2)
                credit_history = st.selectbox("Credit History Score", [1.0, 0.0], format_func=lambda x: "1.0 - Good" if x == 1.0 else "0.0 - Bad")
                
            st.markdown("<br>", unsafe_allow_html=True)
            submit_button = st.form_submit_button(label="Evaluate Eligibility")
            
        if submit_button:
            applicant_data = {
                'Gender': gender, 'Marital_Status': marital, 'Dependents': dependents,
                'Education': education, 'ApplicantIncome': app_income, 'CoapplicantIncome': coapp_income,
                'LoanAmount': loan_amount, 'Loan_Amount_Term': loan_term, 'Credit_History': credit_history,
                'Property_Area': property_area
            }
            
            st.markdown("---")
            
            with st.spinner("Analyzing profile and computing risk matrices..."):
                result, message, prob, explanation = engine.predict_single(applicant_data)
                
            # Layout for results
            res_col1, res_col2 = st.columns([1, 1])
            
            with res_col1:
                # 1. Main Decision Result
                if result == "APPROVED":
                    st.markdown(f'<div class="result-approved">✅ {result}</div>', unsafe_allow_html=True)
                    st.success(message)
                    st.balloons()
                    
                    # Feature: EMI Calculator
                    emi = calculate_emi(loan_amount, 8.5, loan_term) # Assuming 8.5% rate
                    months = int((loan_term/360)*12)
                    st.markdown(f"""
                    <div class="metric-box">
                        <h4 style="color: #666; margin-bottom:5px;">Estimated Monthly Payment (EMI)</h4>
                        <h1 style="color: #1e3c72; margin:0;">${emi:.2f}</h1>
                        <p style="color: #888; font-size:14px; margin-top:5px;">Based on 8.5% standard interest over {months} months</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="result-rejected">❌ {result}</div>', unsafe_allow_html=True)
                    st.error(message)

            with res_col2:
                # Feature: Risk Gauge Chart
                st.plotly_chart(plot_probability_gauge(prob), use_container_width=True)
                
            # Feature: Explainable AI
            if explanation is not None:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("### 🧠 AI Decision Explanation (XAI)")
                st.markdown("This transparent view shows exactly how much each applicant attribute pulled the decision towards Approval (Green) or Rejection (Red).")
                st.plotly_chart(plot_explanation(explanation), use_container_width=True)

    # -------------------------------------------------------------
    # TAB 2: Bulk Processing
    # -------------------------------------------------------------
    with tab2:
        st.markdown("### 📂 Bulk Application Processor")
        st.write("For Back-Office use: Upload a CSV containing hundreds of applications to process them simultaneously.")
        
        # Provide template download
        template_df = pd.DataFrame([{
            'Applicant_ID': 'APP001', 'Gender': 'Male', 'Marital_Status': 'Married', 'Dependents': '0',
            'Education': 'Graduate', 'ApplicantIncome': 5000, 'CoapplicantIncome': 0, 'LoanAmount': 150,
            'Loan_Amount_Term': 360.0, 'Credit_History': 1.0, 'Property_Area': 'Urban'
        }])
        
        st.download_button("📥 Download CSV Template", template_df.to_csv(index=False), "application_template.csv", "text/csv")
        
        uploaded_file = st.file_uploader("Upload Applications CSV", type=['csv'])
        if uploaded_file is not None:
            bulk_df = pd.read_csv(uploaded_file)
            st.info(f"Loaded {len(bulk_df)} records successfully.")
            
            if st.button("🚀 Process Bulk Applications"):
                with st.spinner("Processing batch with AI Risk Scorer..."):
                    result_df = engine.predict_bulk(bulk_df)
                    
                st.success("Batch Processing Complete!")
                
                # Preview top results
                cols_to_show = ['Applicant_ID', 'AI_Decision', 'Approval_Probability', 'ApplicantIncome', 'LoanAmount']
                st.dataframe(result_df[cols_to_show].head(15), use_container_width=True)
                
                csv_data = result_df.to_csv(index=False)
                st.download_button("⬇️ Download Full Results Report", csv_data, "bulk_processed_results.csv", "text/csv")

    # -------------------------------------------------------------
    # TAB 3: Portfolio Dashboard
    # -------------------------------------------------------------
    with tab3:
        st.markdown("### 📈 Bank Historical Portfolio Dashboard")
        st.write("Interactive insights into the bank's historical loan distribution.")
        
        if os.path.exists('loan_dataset.csv'):
            hist_df = pd.read_csv('loan_dataset.csv')
            
            # Top-level metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Historical Applications", len(hist_df))
            col2.metric("Overall Approval Rate", f"{(hist_df['Loan_Status'] == 'Y').mean()*100:.1f}%")
            col3.metric("Avg Loan Requested", f"${hist_df['LoanAmount'].mean()*1000:,.0f}")
            
            st.markdown("---")
            
            c1, c2 = st.columns(2)
            with c1:
                # Pie chart for property area
                fig1 = px.pie(hist_df, names='Property_Area', title='Applications by Region', hole=0.4)
                st.plotly_chart(fig1, use_container_width=True)
                
            with c2:
                # Histogram for income vs status
                fig2 = px.histogram(hist_df, x='ApplicantIncome', color='Loan_Status', 
                                   title='Applicant Income Distribution vs Approval Status',
                                   color_discrete_map={'Y': '#00cc96', 'N': '#ff4b4b'},
                                   labels={'Loan_Status': 'Status'})
                st.plotly_chart(fig2, use_container_width=True)
                
            # Box plot for Education vs Loan Amount
            fig3 = px.box(hist_df, x='Education', y='LoanAmount', color='Loan_Status', 
                          title='Loan Amount Requested grouped by Education Level',
                          color_discrete_map={'Y': '#00cc96', 'N': '#ff4b4b'})
            st.plotly_chart(fig3, use_container_width=True)
            
        else:
            st.info("Historical dataset not found. Please run generate_data.py to see dashboard analytics.")

if __name__ == '__main__':
    main()
