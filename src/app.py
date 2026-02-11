import streamlit as st
import pandas as pd
from pathlib import Path
import sys
from datetime import datetime
from typing import Optional, List, Tuple, Dict
from html import escape

# Add current directory to path to allow importing local modules
sys.path.append(str(Path(__file__).parent))

import normalizer
import kway_merge
import semantic_search
from sklearn.feature_extraction.text import TfidfVectorizer

# Configuration
st.set_page_config(
    page_title="Forensic Timeline Engine",
    page_icon="🕵️‍♀️",
    layout="wide"
)

TECH_THEME = """
<style>
:root {
    --fte-bg: #0f172a;
    --fte-panel: rgba(15, 23, 42, 0.85);
    --fte-accent: #38bdf8;
    --fte-accent-soft: rgba(56, 189, 248, 0.35);
    --fte-text: #e2e8f0;
    --fte-text-muted: #94a3b8;
    --fte-border: rgba(148, 163, 184, 0.2);
    --fte-radius: 14px;
}

html, body, [data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 20% 20%, rgba(59, 130, 246, 0.12), transparent 40%),
                radial-gradient(circle at 80% 0%, rgba(14, 165, 233, 0.2), transparent 45%),
                var(--fte-bg);
    color: var(--fte-text);
}

[data-testid="stSidebar"] {
    background-color: rgba(15, 23, 42, 0.9);
    border-right: 1px solid var(--fte-border);
}

.fte-card {
    background: var(--fte-panel);
    border: 1px solid var(--fte-border);
    border-radius: var(--fte-radius);
    padding: 1.5rem;
    box-shadow: 0 25px 50px -12px rgba(15, 23, 42, 0.65);
}

.fte-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    border-radius: 999px;
    padding: 0.25rem 0.9rem;
    border: 1px solid var(--fte-border);
    background: var(--fte-accent-soft);
    color: var(--fte-text);
    font-size: 0.85rem;
    font-weight: 500;
}

.fte-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--fte-border), transparent);
    margin: 1.5rem 0;
}
</style>
"""

st.markdown(TECH_THEME, unsafe_allow_html=True)

# Constants
OUTPUT_DIR = Path("outputs")
TIMELINE_PATH = OUTPUT_DIR / "merged_timeline.csv"


@st.cache_data(show_spinner=False)
def load_timeline_data():
    if TIMELINE_PATH.exists():
        try:
            df = pd.read_csv(TIMELINE_PATH)
            # Ensure timestamp is datetime for better filtering/sorting
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df
        except Exception as e:
            st.error(f"Error loading timeline: {e}")
            return None
    return None

def metric_card(label: str, value: str, subtitle: str = ""):
    st.markdown(
        f"""
        <div class="fte-card" style="padding: 1.15rem 1.35rem;">
            <div style="font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase; color: var(--fte-text-muted); margin-bottom: 0.35rem;">{label}</div>
            <div style="font-size: 2.1rem; font-weight: 600; color: var(--fte-text);">{value}</div>
            <div style="font-size: 0.9rem; color: var(--fte-text-muted);">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def format_duration(delta: Optional[pd.Timedelta]) -> str:
    if delta is None or pd.isna(delta):
        return "0m"

    total_seconds = int(delta.total_seconds())
    if total_seconds < 60:
        return f"{total_seconds}s"

    days, remainder = divmod(total_seconds, 86_400)
    hours, remainder = divmod(remainder, 3600)
    minutes, _ = divmod(remainder, 60)

    components: List[str] = []
    if days:
        components.append(f"{days}d")
    if hours:
        components.append(f"{hours}h")
    if minutes and len(components) < 2:
        components.append(f"{minutes}m")

    return " ".join(components) or "0m"

def render_dashboard(df: Optional[pd.DataFrame], data_ready: bool, timestamp_available: bool) -> None:
    st.header("📊 Operations Overview")

    if not data_ready or df is None:
        st.info("No timeline data available yet. Run the pipeline to populate the dashboard.")
        return

    artifact_available = "artifact_type" in df.columns
    details_available = "details" in df.columns

    col1, col2, col3 = st.columns(3)

    artifact_count = df["artifact_type"].nunique() if artifact_available else 0
    artifact_label = "artifact class" if artifact_count == 1 else "artifact classes"
    with col1:
        subtitle = f"{artifact_count} {artifact_label}" if artifact_available else "Artifacts column missing"
        metric_card("Total Events", f"{len(df):,}", subtitle)

    if timestamp_available:
        earliest = df["timestamp"].min()
        latest = df["timestamp"].max()
        with col2:
            metric_card(
                "Timeline Span",
                format_duration(latest - earliest),
                f"{earliest:%Y-%m-%d %H:%M} → {latest:%Y-%m-%d %H:%M}",
            )
        span_hours = max((latest - earliest).total_seconds() / 3600, 1.0)
        with col3:
            metric_card("Events Per Hour", f"{len(df) / span_hours:,.1f}", "Activity density")
    else:
        with col2:
            metric_card("Timeline Span", "N/A", "Timestamp metadata unavailable")
        with col3:
            metric_card("Events Per Hour", "N/A", "Requires timestamps")

    st.markdown('<div class="fte-divider"></div>', unsafe_allow_html=True)

    col_a, col_b = st.columns((1.1, 1))
    if artifact_available:
        with col_a:
            st.subheader("Artifact Distribution")
            st.bar_chart(df["artifact_type"].value_counts())
    else:
        with col_a:
            st.subheader("Artifact Distribution")
            st.info("Artifact column missing from timeline output.")

    with col_b:
        st.subheader("Events Over Time")
        if timestamp_available:
            timeline_series = (
                df.set_index("timestamp")
                .sort_index()
                .resample("H")
                .size()
                .rename("Events")
            )
            st.line_chart(timeline_series)
        else:
            st.info("Resampling requires timestamp metadata.")

    st.markdown('<div class="fte-divider"></div>', unsafe_allow_html=True)
    st.subheader("Recent Evidence")

    if timestamp_available:
        recent_df = df.sort_values("timestamp", ascending=False).head(12)
    else:
        recent_df = df.tail(12)

    dataframe_kwargs = {
        "use_container_width": True,
        "height": 360,
    }

    column_config: Dict[str, object] = {}
    if timestamp_available:
        column_config["timestamp"] = st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm:ss")
    if artifact_available:
        column_config["artifact_type"] = "Artifact"
    if details_available:
        column_config["details"] = "Details"

    if column_config:
        dataframe_kwargs["column_config"] = column_config

    st.dataframe(recent_df, **dataframe_kwargs)

def render_timeline_explorer(df: Optional[pd.DataFrame], data_ready: bool, timestamp_available: bool) -> None:
    st.header("🕰️ Timeline Explorer")

    if not data_ready or df is None:
        st.warning("Please generate a timeline before exploring events.")
        return

    st.markdown("Interactively slice, prioritize, and export correlated events.")

    artifact_available = "artifact_type" in df.columns
    details_available = "details" in df.columns

    artifact_options = sorted(df["artifact_type"].dropna().unique()) if artifact_available else []

    col1, col2 = st.columns((1.4, 1))
    with col1:
        if artifact_available:
            selected_types = st.multiselect(
                "Artifact Types",
                options=artifact_options,
                default=artifact_options,
                help="Focus on artifacts relevant to the current investigation thread.",
            )
        else:
            selected_types = []
            st.info("Artifact metadata unavailable in the merged timeline.")

    with col2:
        search_term = st.text_input(
            "Keyword Match",
            "",
            placeholder="e.g. powershell.exe, usb, lateral movement",
        )

    filtered_df = df.copy()

    if artifact_available:
        if selected_types:
            filtered_df = filtered_df[filtered_df["artifact_type"].isin(selected_types)]
        else:
            filtered_df = filtered_df.iloc[0:0]

    if search_term:
        filtered_df = (
            filtered_df[filtered_df["details"].str.contains(search_term, case=False, na=False)]
            if details_available
            else filtered_df.iloc[0:0]
        )

    if timestamp_available and not filtered_df.empty:
        min_ts = df["timestamp"].min()
        max_ts = df["timestamp"].max()
        if min_ts == max_ts:
            st.info("All events share the same timestamp; time window filter disabled.")
        else:
            start_default, end_default = min_ts.to_pydatetime(), max_ts.to_pydatetime()
            start_ts, end_ts = st.slider(
                "Time Window",
                min_value=start_default,
                max_value=end_default,
                value=(start_default, end_default),
                format="YYYY-MM-DD HH:mm",
            )
            filtered_df = filtered_df[
                (filtered_df["timestamp"] >= pd.Timestamp(start_ts))
                & (filtered_df["timestamp"] <= pd.Timestamp(end_ts))
            ]

    match_total = len(filtered_df)

    st.markdown(
        f"""
        <div class="fte-card" style="padding: 0.9rem 1.1rem; margin-top: 0.75rem;">
            <div style="font-size: 0.95rem; color: var(--fte-text); font-weight: 600;">{match_total:,} matching events</div>
            <div style="font-size: 0.85rem; color: var(--fte-text-muted);">Adjust filters or export this subset for case documentation.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if match_total == 0:
        st.warning("No events match the current filters.")
        return

    if artifact_available:
        st.markdown("#### Artifact Signal")
        st.bar_chart(filtered_df["artifact_type"].value_counts())

    st.markdown("#### Filtered Timeline")
    filtered_sorted = filtered_df.sort_values("timestamp") if timestamp_available else filtered_df

    dataframe_kwargs = {
        "use_container_width": True,
        "height": 420,
    }

    column_config: Dict[str, object] = {}
    if timestamp_available:
        column_config["timestamp"] = st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm:ss")
    if artifact_available:
        column_config["artifact_type"] = "Artifact"
    if details_available:
        column_config["details"] = "Details"

    if column_config:
        dataframe_kwargs["column_config"] = column_config

    st.dataframe(filtered_sorted, **dataframe_kwargs)

    csv_bytes = filtered_sorted.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered CSV",
        csv_bytes,
        file_name="timeline_filtered.csv",
        mime="text/csv",
        use_container_width=True,
    )

def render_semantic_search(df: Optional[pd.DataFrame], data_ready: bool) -> None:
    st.header("🔍 Semantic Search")
    st.markdown("Use natural language to surface relevant forensic events.")

    if not data_ready or df is None:
        st.warning("Timeline data required for semantic search.")
        return

    query = st.text_input(
        "Search Query",
        "suspicious executable run from downloads",
        placeholder="Describe attacker behavior, filenames, or tradecraft",
    )

    col1, col2 = st.columns((1, 1))
    with col1:
        top_k = st.slider("Max Results", 1, 20, 5)

    artifact_options: List[str] = []
    focus_types: List[str] = []
    if "artifact_type" in df.columns:
        artifact_options = sorted(df["artifact_type"].dropna().unique())
        with col2:
            focus_types = st.multiselect(
                "Focus Artifact Types",
                options=artifact_options,
                default=artifact_options,
                help="Trim to specific artifact families for targeted hunts.",
            )

    run_search = st.button("Run semantic search", type="primary")

    if not run_search:
        return

    filter_types = []
    if artifact_options and len(focus_types) != len(artifact_options):
        filter_types = focus_types

    with st.spinner("Analyzing timeline vector space..."):
        search_df = df[df["artifact_type"].isin(filter_types)] if filter_types else df
        if search_df.empty:
            st.warning("No events remain after applying the selected artifact filters.")
            return

        corpus = semantic_search.build_corpus(search_df)
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(corpus)
        multiplier = 2 if filter_types else 1
        indices, scores = semantic_search.semantic_search(
            query,
            corpus,
            vectorizer,
            tfidf_matrix,
            top_k=top_k * multiplier,
        )

    results: List[Tuple[int, float, pd.Series]] = []
    for idx, score in zip(indices, scores):
        event = search_df.iloc[idx]
        results.append((idx, score, event))
        if len(results) == top_k:
            break

    if not results:
        st.warning("No events matched the query with the current filters.")
        return

    st.markdown("#### Results")
    for _, score, event in results:
        timestamp_value = event.get("timestamp") if isinstance(event, pd.Series) else None
        if pd.notna(timestamp_value):
            timestamp_str = pd.to_datetime(timestamp_value).strftime("%Y-%m-%d %H:%M:%S")
        else:
            timestamp_str = "Timestamp unavailable"

        artifact_label = event.get("artifact_type", "Unknown artifact") if isinstance(event, pd.Series) else "Unknown artifact"
        detail_html = escape(str(event.get("details", "No details recorded."))) if isinstance(event, pd.Series) else "No details recorded."

        st.markdown(
            f"""
            <div class="fte-card" style="margin-bottom: 1rem; border-left: 3px solid rgba(56, 189, 248, 0.65);">
                <div style="font-size: 0.85rem; color: var(--fte-text-muted);">Relevance {score:.3f}</div>
                <div style="font-size: 1.05rem; font-weight: 600; margin: 0.45rem 0;">{timestamp_str} · {artifact_label}</div>
                <div style="font-size: 0.9rem; color: var(--fte-text); line-height: 1.5;">{detail_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

def render_pipeline_control() -> None:
    st.header("⚙️ Pipeline Control")
    st.markdown("Run and monitor the processing pipeline for fresh timeline intelligence.")

    timeline_exists = TIMELINE_PATH.exists()
    normalized_path = normalizer.PROCESSED_DATA_DIR / "normalized_events.csv"

    status_rows: List[str] = []
    if timeline_exists:
        last_run = datetime.fromtimestamp(TIMELINE_PATH.stat().st_mtime)
        status_rows.append(f"Timeline generated <strong>{last_run:%Y-%m-%d %H:%M}</strong>")
    if normalized_path.exists():
        last_norm = datetime.fromtimestamp(normalized_path.stat().st_mtime)
        status_rows.append(f"Normalized artifacts updated <strong>{last_norm:%Y-%m-%d %H:%M}</strong>")

    if status_rows:
        st.markdown(
            f"""
            <div class="fte-card" style="margin-bottom: 1rem; padding: 1rem 1.25rem;">
                {'<br />'.join(status_rows)}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Pipeline has not been executed yet. Generate outputs to populate the dashboards.")

    if st.button("Run full pipeline", type="primary"):
        status = st.status("Processing pipeline...", expanded=True)

        try:
            status.write("Normalizing raw artifacts…")
            normalizer.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
            raw_df = normalizer.load_artifacts()
            norm_df = normalizer.normalize_events(raw_df)
            norm_output = normalizer.PROCESSED_DATA_DIR / "normalized_events.csv"
            norm_df.to_csv(norm_output, index=False)
            status.write(f"✅ Normalization complete ({len(norm_df):,} rows).")

            status.write("Merging artifact streams…")
            kway_merge.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            streams = kway_merge.split_by_artifact(norm_df)
            merged_events = kway_merge.kway_merge(streams)
            merged_df = pd.DataFrame(merged_events)
            merged_df.to_csv(TIMELINE_PATH, index=False)
            status.write(f"✅ Merge complete ({len(merged_df):,} events).")

            status.update(label="Pipeline completed successfully!", state="complete", expanded=False)
            st.success("Timeline generated! Navigate to Dashboard or Explorer to review results.")
            st.rerun()

        except Exception as exc:
            status.update(label="Pipeline failed", state="error")
            st.error(f"An error occurred: {exc}")

def main():
    st.title("🕵️‍♀️ Forensic Timeline Engine")
    st.markdown(
        """
        <div class="fte-card" style="margin: 1rem 0 1.5rem 0; padding: 1.25rem 1.5rem;">
            <div style="font-size: 1rem; color: var(--fte-text-muted);">
                Automated artifact ingestion, correlation, and semantic triage for responder-ready insight.
            </div>
            <div style="margin-top: 0.75rem; display: flex; flex-wrap: wrap; gap: 0.5rem;">
                <span class="fte-chip">Host Timeline Fusion</span>
                <span class="fte-chip">Live Case Monitoring</span>
                <span class="fte-chip">Language-Aware Search</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Go to", ["Dashboard", "Timeline Explorer", "Semantic Search", "Pipeline Control"])

    df = load_timeline_data()
    data_ready = df is not None and not df.empty
    timestamp_available = data_ready and "timestamp" in df.columns and not df["timestamp"].isna().all()

    if data_ready and df is not None:
        sidebar_fragments: List[str] = [f"{len(df):,} events"]
        if "artifact_type" in df.columns:
            sidebar_fragments.append(f"{df['artifact_type'].nunique()} artifact classes")
        if timestamp_available:
            earliest = df["timestamp"].min()
            latest = df["timestamp"].max()
            sidebar_fragments.append(f"{format_duration(latest - earliest)} span")

        st.sidebar.markdown(
            f"""
            <div class="fte-card" style="padding: 0.75rem 0.9rem; margin-bottom: 1rem;">
                <div style="font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.12em; color: var(--fte-text-muted); margin-bottom: 0.35rem;">
                    Snapshot
                </div>
                <div style="font-size: 0.95rem; color: var(--fte-text);">{' • '.join(sidebar_fragments)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.info("No timeline loaded yet. Run the pipeline to populate the dashboards.")

    if page == "Dashboard":
        render_dashboard(df, data_ready, timestamp_available)
    elif page == "Timeline Explorer":
        render_timeline_explorer(df, data_ready, timestamp_available)
    elif page == "Semantic Search":
        render_semantic_search(df, data_ready)
    elif page == "Pipeline Control":
        render_pipeline_control()

if __name__ == "__main__":
    main()