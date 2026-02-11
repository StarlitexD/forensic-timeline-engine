import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TIMELINE_PATH = Path("outputs/merged_timeline.csv")
OUTPUT_DIR = Path("outputs")

def load_timeline():
    return pd.read_csv(TIMELINE_PATH)

def build_corpus(df):
    return df["details"].fillna("").tolist()

def semantic_search(query, corpus, vectorizer, matrix, top_k=3):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, matrix)[0]
    top_indices = scores.argsort()[-top_k:][::-1]
    return top_indices, scores[top_indices]

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = load_timeline()
    corpus = build_corpus(df)

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    query = "suspicious executable run from downloads"
    indices, scores = semantic_search(query, corpus, vectorizer, tfidf_matrix)

    output_path = OUTPUT_DIR / "search_results.txt"
    with open(output_path, "w") as f:
        f.write(f"Query: {query}\n\n")
        for idx, score in zip(indices, scores):
            event = df.iloc[idx]
            f.write(f"Score: {score:.3f}\n")
            f.write(f"Timestamp: {event['timestamp']}\n")
            f.write(f"Artifact: {event['artifact_type']}\n")
            f.write(f"Details: {event['details']}\n")
            f.write("-" * 40 + "\n")

    print(f"[+] Semantic search results saved to {output_path}")

if __name__ == "__main__":
    main()
