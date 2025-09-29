import pandas as pd

def load_data(filepath):
    df = pd.read_csv(filepath, parse_dates=['Date'], index_col='Date')
    return df

def preprocess(df):
    df = df.sort_index()
    df = df.dropna()
    return df
