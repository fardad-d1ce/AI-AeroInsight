"""Streamlit entry point for AeroInsight."""

import os

import streamlit as st
from dotenv import load_dotenv

from aeroinsight.config import DEFAULT_CHAT_BACKEND, DEFAULT_FEED_URLS
from aeroinsight.llm import CHAT_API_KEY_ENV, create_chat_model
from aeroinsight.services import answer_question, generate_weekly_insight, ingest_news
from aeroinsight.vector_store import get_vector_store

load_dotenv()
get_chat_model = st.cache_resource(create_chat_model)


def get_configured_chat_model():
    chat_backend = os.getenv("CHAT_BACKEND", DEFAULT_CHAT_BACKEND).strip().lower()
    key_env = CHAT_API_KEY_ENV.get(chat_backend)
    return get_chat_model(
        chat_backend=chat_backend,
        model=os.getenv("CHAT_MODEL"),
        api_key=os.getenv(key_env) if key_env else None,
    )


def display_message(role, content, sources=()):
    with st.chat_message(role):
        st.markdown(content)
        if sources:
            with st.expander("Relevant Articles"):
                for number, source in enumerate(sources, start=1):
                    st.write(f"**Source {number}: {source['title']}**")
                    st.write(f"Link: {source['link']}")
                    st.write("---")


def refresh_news(feed_urls):
    last_stage = None

    def show_ingestion_progress(stage, count):
        nonlocal last_stage
        last_stage = stage
        if stage == "fetched":
            st.info(f"Fetched {count} news items. Processing...")
        else:
            st.info(f"Split into {count} document chunks. Indexing...")

    with st.spinner("Fetching news..."):
        try:
            ingestion = ingest_news(feed_urls, on_progress=show_ingestion_progress)
            if ingestion.article_count:
                st.success(f"Indexed {ingestion.chunk_count} document chunks to ChromaDB!")
            else:
                st.error("No news items found. Please check the URLs.")
        except Exception as exc:
            label = "Processing/Indexing Error" if last_stage else "Error"
            st.error(f"{label}: {exc}")


st.set_page_config(page_title="AeroInsight - Aviation News Chat", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🛩️ AeroInsight: Aviation World Assistant")
st.markdown("Fetch the latest aviation news and ask questions about it!")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    feed_input = st.text_input("RSS Feed URLs (comma-separated)", value=",".join(DEFAULT_FEED_URLS))
    feed_urls = [url.strip() for url in feed_input.split(",")]

    if st.button("Fetch & Index News"):
        refresh_news(feed_urls)

    st.divider()
    st.header("Insights")
    if st.button("Generate Weekly Business Insight"):
        with st.spinner("Analyzing recent aviation news..."):
            try:
                result = generate_weekly_insight(
                                                get_configured_chat_model(), 
                                                get_vector_store()
                                                )
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"### 📊 Weekly Business Insight\n\n{result.text}",
                    "sources": result.sources,
                })
                st.rerun()
            except Exception as e:
                st.error(f"Insight Error: {e}")

    st.divider()
    st.caption("Set CHAT_BACKEND in .env to choose Hugging Face, OpenAI, or Gemini.")
    st.caption("Article indexing and search use Gemini_API_KEY with every chat backend.")

# Display chat messages from history
for message in st.session_state.messages:
    display_message(message["role"], message["content"], message.get("sources"))

# Chat input
if prompt := st.chat_input("Ask a question about the aviation world:"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    display_message("user", prompt)

    try:
        with st.spinner("Thinking..."):
            history = [(msg["role"], msg["content"]) for msg in st.session_state.messages]
            result = answer_question(
                                    get_configured_chat_model(), 
                                    get_vector_store(), 
                                    prompt, 
                                    history)
        display_message("assistant", result.text, result.sources)
        st.session_state.messages.append({
            "role": "assistant",
            "content": result.text,
            "sources": result.sources,
        })
    except Exception as exc:
        st.error(f"Error generating response: {exc}")
