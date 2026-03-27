import streamlit as st
import pandas as pd
import json

st.set_page_config(page_title="Admin Dashboard", layout="wide")

st.title("Ticket Analytics Dashboard")

LOG_FILE = "logs/predictions.jsonl"


def load_data():
    data = []
    with open(LOG_FILE, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return pd.DataFrame(data)


df = load_data()

if df.empty:
    st.warning("No data available")
    st.stop()

st.sidebar.header("Filters")

priority_filter = st.sidebar.multiselect(
    "Priority", options=df["priority"].unique(), default=df["priority"].unique()
)

sentiment_filter = st.sidebar.multiselect(
    "Sentiment", options=df["sentiment"].unique(), default=df["sentiment"].unique()
)

intent_filter = st.sidebar.multiselect(
    "Intent", options=df["intent"].unique(), default=df["intent"].unique()
)

filtered_df = df[
    (df["priority"].isin(priority_filter))
    & (df["sentiment"].isin(sentiment_filter))
    & (df["intent"].isin(intent_filter))
]

st.subheader("Statistics")

col1, col2, col3 = st.columns(3)

col1.metric("Total Tickets", len(filtered_df))
col2.metric("High Priority", len(filtered_df[filtered_df["priority"] == "high"]))
col3.metric("Unique Intents", filtered_df["intent"].nunique())

st.subheader("Tickets Table")

st.dataframe(
    filtered_df.sort_values(by="timestamp", ascending=False), use_container_width=True
)
