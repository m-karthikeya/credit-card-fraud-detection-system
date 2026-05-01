#preprocessing
import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df: pd.DataFrame):
    """
    Clean and scale data
    """
    # Drop duplicates
    df = df.drop_duplicates()

    # Separate features and target
    X = df.drop('Class', axis=1)
    y = df['Class']

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler