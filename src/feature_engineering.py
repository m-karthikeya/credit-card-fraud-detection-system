#feature_engineering
import pandas as pd

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add new features if needed
    """
    # Example: log transform Amount (if exists)
    if 'Amount' in df.columns:
        df['Amount_log'] = df['Amount'].apply(lambda x: x + 1)

    return df