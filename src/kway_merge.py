import pandas as pd
import heapq
from pathlib import Path

PROCESSED_DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("outputs")

def load_normalized_events():
    file_path = PROCESSED_DATA_DIR / "normalized_events.csv"
    return pd.read_csv(file_path, parse_dates=["timestamp"])

def split_by_artifact(df):
    streams = []
    for artifact, group in df.groupby("artifact_type"):
        stream = group.sort_values("timestamp").to_dict("records")
        streams.append(stream)
    return streams

def kway_merge(streams):
    heap = []
    merged = []

    for i, stream in enumerate(streams):
        if stream:
            heapq.heappush(heap, (stream[0]["timestamp"], i, 0, stream[0]))

    while heap:
        _, stream_idx, event_idx, event = heapq.heappop(heap)
        merged.append(event)

        next_idx = event_idx + 1
        if next_idx < len(streams[stream_idx]):
            next_event = streams[stream_idx][next_idx]
            heapq.heappush(
                heap,
                (next_event["timestamp"], stream_idx, next_idx, next_event)
            )

    return merged

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_normalized_events()
    streams = split_by_artifact(df)
    merged_events = kway_merge(streams)

    merged_df = pd.DataFrame(merged_events)
    output_path = OUTPUT_DIR / "merged_timeline.csv"
    merged_df.to_csv(output_path, index=False)

    print(f"[+] K-way merged timeline saved to {output_path}")

if __name__ == "__main__":
    main()
