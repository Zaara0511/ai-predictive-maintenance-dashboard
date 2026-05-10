import pandas as pd


def load_data(path):
    return pd.read_csv(path)


def calculate_average(df, column):
    return round(df[column].mean(), 2)


def detect_failure_columns(df):
    return [col for col in df.columns if "failure" in col.lower()]