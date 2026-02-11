import pandas as pd
from pathlib import Path

RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")

def load_artifacts():
    dataframes = []
    for file in RAW_DATA_DIR.glob("*.csv"):
        df = pd.read_csv(file)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        dataframes.append(df)
    return pd.concat(dataframes, ignore_index=True)

def normalize_events(df):
    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp")
    df = df.drop_duplicates()
    return df

def main():
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_artifacts()
    normalized_df = normalize_events(df)
    output_path = PROCESSED_DATA_DIR / "normalized_events.csv"
    normalized_df.to_csv(output_path, index=False)
    print(f"[+] Normalized events saved to {output_path}")

if __name__ == "__main__":
    main()
