# Automated Forensic Timeline Engine

This project implements the core components of an automated forensic timeline analysis system:
- Artifact normalization and deduplication
- K-way merged super-timeline generation
- Lightweight semantic search over forensic events

This implementation demonstrates the foundational pipeline described in the capstone project
"Automated Artifact Extraction and Timeline Analysis from Windows Systems for Incident Response".

## Running the Application

### Command Line Pipeline
To run the processing pipeline via command line:
```bash
python run_pipeline.py
```

### Interactive Dashboard
To launch the interactive frontend (requires `streamlit`):
```bash
pip install streamlit
streamlit run src/app.py
```

## Docker Deployment

### Build and Run with Docker Compose (Recommended)
```bash
docker-compose up --build
```
Access the UI at http://localhost:8501

### Build and Run Manually
```bash
# Build the image
docker build -t forensic-timeline-engine .

# Run the container
docker run -p 8501:8501 \
  -v $(pwd)/data/raw:/app/data/raw:ro \
  -v $(pwd)/outputs:/app/outputs \
  forensic-timeline-engine
```

### Stop the Container
```bash
docker-compose down
```

## Project Structure
```
forensic_timeline_engine/
├── src/
│   ├── app.py              # Streamlit frontend
│   ├── normalizer.py       # Artifact normalization
│   ├── kway_merge.py       # K-way timeline merge
│   ├── semantic_search.py  # TF-IDF semantic search
│   └── utils.py            # Utility functions
├── data/
│   ├── raw/                # Input artifact CSVs
│   └── processed/          # Normalized events
├── outputs/                # Generated timeline & search results
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── run_pipeline.py
```
