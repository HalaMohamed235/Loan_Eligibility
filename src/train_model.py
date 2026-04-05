import pandas as pd
import pickle
import logging

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# Logging
# -------------------------------
logging.basicConfig(
    filename="logs/app.log",
    level=logging.INFO,
    format="%(asctime)s:%(levelname)s:%(message)s"
)

# -------------------------------
# Load Data
# -------------------------------
def load_data(path):
    try:
        df = pd.read_csv(path)
        logging.info("Data loaded successfully.")
        return df
    except Exception as e:
        logging.error(f"Error loading data: {e}")
        raise e

# -------------------------------
# Preprocess Data
# -------------------------------
def preprocess_data(df):
    try:
        # Drop ID
        df = df.drop('Loan_ID', axis=1)
        
        # Convert types
        df['Credit_History'] = df['Credit_History'].astype('object')
        df['Loan_Amount_Term'] = df['Loan_Amount_Term'].astype('object')
        # Convert target
        df['Loan_Approved'] = df['Loan_Approved'].replace({'Y':1, 'N':0})

        # Fill missing values
        df['Gender'].fillna('Male', inplace=True)
        df['Married'].fillna(df['Married'].mode()[0], inplace=True)
        df['Dependents'].fillna(df['Dependents'].mode()[0], inplace=True)
        df['Self_Employed'].fillna(df['Self_Employed'].mode()[0], inplace=True)
        df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0], inplace=True)
        df['Credit_History'].fillna(df['Credit_History'].mode()[0], inplace=True)
        df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)

        # Dummy encoding
        df = pd.get_dummies(df, columns=[
            'Gender',
            'Married',
            'Dependents',
            'Education',
            'Self_Employed',
            'Property_Area'
        ],
        dtype=int)

        logging.info("Preprocessing completed.")
        return df

    except Exception as e:
        logging.error(f"Error in preprocessing: {e}")
        raise e

# -------------------------------
# Train Models
# -------------------------------
def train_models(df):
    try:
        X = df.drop('Loan_Approved', axis=1)
        y = df['Loan_Approved']

        xtrain, xtest, ytrain, ytest = train_test_split(
            X, y, test_size=0.2, stratify=y
        )

        # Scaling
        scaler = MinMaxScaler()
        xtrain_scaled = scaler.fit_transform(xtrain)
        xtest_scaled = scaler.transform(xtest)

        # -------------------
        # Logistic Regression
        # -------------------
        lr_model = LogisticRegression()
        lr_model.fit(xtrain_scaled, ytrain)

        lr_pred = lr_model.predict(xtest_scaled)
        logging.info(f"LR Accuracy: {accuracy_score(ytest, lr_pred)}")

        # -------------------
        # Decision Tree
        # -------------------
        dt_model = DecisionTreeClassifier()
        dt_model.fit(xtrain_scaled, ytrain)

        dt_pred = dt_model.predict(xtest_scaled)
        logging.info(f"DT Accuracy: {accuracy_score(ytest, dt_pred)}")

        # -------------------
        # Random Forest
        # -------------------
        rf_model = RandomForestClassifier()
        rf_model.fit(xtrain_scaled, ytrain)

        rf_pred = rf_model.predict(xtest_scaled)
        logging.info(f"RF Accuracy: {accuracy_score(ytest, rf_pred)}")

        return lr_model, dt_model, rf_model, scaler

    except Exception as e:
        logging.error(f"Training error: {e}")
        raise e

# -------------------------------
# Save Models
# -------------------------------
def save_models(lr, dt, rf, scaler):
    try:
        with open("models/logistic_regression.pkl", "wb") as f:
            pickle.dump(lr, f)

        with open("models/decision_tree.pkl", "wb") as f:
            pickle.dump(dt, f)

        with open("models/random_forest.pkl", "wb") as f:
            pickle.dump(rf, f)

        # Save scaler (IMPORTANT for Streamlit!)
        with open("models/scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

        logging.info("Models saved successfully.")

    except Exception as e:
        logging.error(f"Error saving models: {e}")
        raise e

# -------------------------------
# Main Pipeline
# -------------------------------
def run_pipeline():
    try:
        df = load_data("data/credit.csv")
        df = preprocess_data(df)
        lr, dt, rf, scaler = train_models(df)
        save_models(lr, dt, rf, scaler)

        logging.info("Pipeline completed successfully.")

    except Exception as e:
        logging.critical(f"Pipeline failed: {e}")

# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    run_pipeline()