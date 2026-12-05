from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "online_shoppers_intention.csv"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df["Revenue"] = df["Revenue"].astype(int)
    df["Weekend"] = df["Weekend"].astype(int)
    return df

def split_data(df, test_size=0.2, seed=42):
    X = df.drop(columns="Revenue")
    y = df["Revenue"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)