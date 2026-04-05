# Loan Eligibility prediction

## Project Overview
This project is a modularized classification-based machine learning project that evaluates loan eligibility using applicant data and provides predictions from multiple models.
Originally developed as a Jupyter Notebook, the project has been refactored into a structured Python application and deployed using Streamlit Cloud.

The app allows users to input loan applicant details and receive loan approval or rejection using three different algorithms: Linear Regression, Decision Tree and Random Forest.

## Live Demo
https://hala-loaneligibility.streamlit.app/

## Features
- Binary Classification: Predicts loan status based on applicant profiles.
- Categorical Data Handling: Integrated UI for selecting gender, marriage status, education, and area type.
- Model Persistence: Uses serialized models (pickle) for instant real-time predictions.
- Modular Design: Clean separation between data handling, model logic, and the user interface.
- Logging & Debugging: Tracks application flow and potential errors in a dedicated log file.

## Folder Structure

```text
Loan_Eligibility/
├── app/
│   └── app.py              # Main Streamlit interface
├── data/
│   └── credit.csv           # Project dataset
├── logs/
│   └── app.log             # Automated system logs
├── models/
│   ├── decision_tree.pkl    # Serialized decision tree model
│   ├── logistic_regression.pkl    # Serialized logistic regression model
│   ├── random_forest.pkl    # Serialized Random Forest model
│   └── scaler.pkl           # Serialized Normalization

├── src/
│   ├── __init__.py
│   ├── train_model.py      # Script for training and saving models
│   └── predict_model.py    # Functions for loading models and inference
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## Input Features
The model processes 20 specific features to determine eligibility:
- Financials: Applicant Income, Co-applicant Income, Loan Amount, and Loan Term.
- Credit: Credit History.
- Demographics: Gender (Male/Female), Marital Status, and Number of Dependents (0, 1, 2, or 3+).
- Professional: Education level (Graduate/Not Graduate) and Self-Employment status.
- Property: Location of the property (Rural, Urban, or Semi-urban).


## Installation & Usage

1. Clone the Repository:
   git clone https://github.com/HalaMohamed235/Loan_Eligibility/
   cd Real_Estate

2. Install Dependencies:
   pip install -r requirements.txt

3. Run the App Locally:
   streamlit run app/app.py

## Implementation Details
- Modularization: Logic is separated into training (train_model.py) and prediction (predict_model.py) to ensure the code is maintainable and reusable.
- Logging: The application tracks model loading and prediction events in logs/app.log.
- Deployment: The requirements.txt file ensures all necessary libraries (pandas, scikit-learn, streamlit) are installed automatically during deployment to Streamlit Cloud.