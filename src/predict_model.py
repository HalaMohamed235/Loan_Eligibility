import pickle
import logging

logging.basicConfig(
    filename="logs/app.log",
    level=logging.ERROR,
    format="%(asctime)s:%(levelname)s:%(message)s"
)

def load_models():
    try:
        with open("models/logistic_regression.pkl", "rb") as f:
            lr_model = pickle.load(f)

        with open("models/decision_tree.pkl", "rb") as f:
            dt_model = pickle.load(f)

        with open("models/random_forest.pkl", "rb") as f:
            rf_model = pickle.load(f)

        return lr_model, dt_model, rf_model

    except Exception as e:
        logging.error(f"Error loading models: {e}")
        raise e


def predict(model, input_df):
    try:
        return model.predict(input_df)
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        raise e