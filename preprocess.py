import pandas as pd
import numpy as np
import joblib

scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")
encryption_mode = joblib.load("encryption_mode.pkl")


def preprocess_input(raw: dict) -> pd.DataFrame:
    """
    Takes a dictionary containing one new user session,
    and returns a DataFrame ready to be passed directly to model.predict()

    Required dictionary keys:
    network_packet_size, protocol_type, login_attempts, session_duration,
    encryption_used, ip_reputation_score, failed_logins, browser_type,
    unusual_time_access
    """
    df = pd.DataFrame([raw])

    # 1. If the user leaves encryption_used empty -> fill it with the saved mode
    df["encryption_used"] = df["encryption_used"].replace("", np.nan)
    df["encryption_used"] = df["encryption_used"].fillna(encryption_mode)

    # 2. Apply the same feature engineering used in the notebook
    df["packet_per_duration"] = df["network_packet_size"] / df["session_duration"]
    df["failed_login_ratio"] = df["failed_logins"] / df["login_attempts"]

    # 3. Apply get_dummies exactly as it was during training
    df_encoded = pd.get_dummies(df, drop_first=True)

    # 4. Align columns with the training columns (any missing column = 0)
    df_encoded = df_encoded.reindex(columns=model_columns, fill_value=0)

    # 5. Apply log1p to session_duration (same as during training)
    df_encoded["session_duration"] = np.log1p(df_encoded["session_duration"])

    # 6. Scaling
    df_scaled = pd.DataFrame(
        scaler.transform(df_encoded), columns=df_encoded.columns
    )

    return df_scaled
