import pandas as pd

def load_data(path="data/news.csv"):
    df = pd.read_csv(path)
    df["text"] = df["title"] + " " + df["content"]
    return df
