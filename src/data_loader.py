#data_loader
import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    """
    Load dataset from CSV file
    """
    df = pd.read_csv(file_path)
    return df