![Static Badge](https://img.shields.io/badge/python-3.14-blue?logo=python&logoColor=%233776AB) ![Static Badge](https://img.shields.io/badge/LangChain-AI%20Agent%20-%237FC8FF?logo=LangChain&logoColor=%237FC8FF) ![Static Badge](https://img.shields.io/badge/Streamlit-GUI-%23FF4B4B?logo=Streamlit&logoColor=%23FF4B4B)


# 🛩️ AeroInsight: Aviation News Assistant

**AeroInsight** is an AI Agent RAG application built on LangChain and Streamlit. It retrieves indexed latest aviation news from RSS feeds from a vector database (ChromaDB), and answer questions and generate business briefs using a customizable LLM model.

<p align="center" style="width:80%; margin:auto;">
   <img src="App Appearance.jpg" alt="AeroInsight Chat Example"/>

Welcome to Aviation News Smart Assistant!
<p align="center" style="width:80%; margin:auto;">
  <img src="https://static0.simpleflyingimages.com/wordpress/wordpress/wp-content/uploads/2026/04/25_lh_alaska-airlines-1st-europe-flight-launch-delta-fighting-back_enr_h_site-copy.jpg" alt="Alaska Airlines Longest Flights"/>
  <br/>
  <a href="https://simpleflying.com/alaska-airlines-longest-flights/">Simpleflying</a>: <em>Alaska Airlines’ inaugural Europe flight marks a bold expansion as competition heats up with Delta.</em>
</p>

## Quick Start

1. From the repository root, using Python 3.10 or newer in a virtual environment:

   ```bash
   python -m pip install -e .
   ```

2. Copy `.env.example` to `.env`, set `Gemini_API_KEY` for article indexing and
   search, and select a chat backend:

   | `CHAT_BACKEND` | Default chat model | Chat credential |
   | --- | --- | --- |
   | `huggingface` (default) | `meta-llama/Llama-3.1-70B-Instruct` via Scaleway | `HUGGINGFACEHUB_API_TOKEN` |
   | `openai` | `gpt-4.1-mini` | `OPENAI_API_KEY` |
   | `gemini` | `gemini-2.5-flash` | The same `Gemini_API_KEY` used for embeddings |

   Set `CHAT_MODEL` to use another model supported by the selected backend.
   For `openai`, also run `python -m pip install -e '.[openai]'`.
   Gemini chat needs no additional install. Switching chat backends doesn't require reindexing.

3. Run `python -m streamlit run app.py`.

## 📖 App Features

1. **Fetch News**: Enter multiple RSS URLs in the sidebar and click "Fetch & Index News".
   
   |Default *rss* feeds|||
   |-|-|-|
   |Simple Flying|Airbus Commercial|Airbus Defense|
   |Boeing Commercial Airplanes| Boeing Commercial Services| Boeing Defense Services|
   |DefenseNews|TWZ||
2. **Business Insights**: Click on "Generate Weekly Business Insight", et voilà!
3. **Chat**: Ask any question about the aviation news in the chat box.
4. **Relevant Articles**: Click on "Relevant Articles" expander under any AI response to see the retrieved sources.
   - The article index persists locally
   - Chat history lives in the current Streamlit session.

## Architecture

```text
Streamlit (app.py)
  |
  v
services.py
  |-- ingest_news()             -> ingestion.py (read and chunk articles)
  |                             -> vector_store.py (embed to ChromaDB)
  |-- answer_question()         -> retrieval.py -> ChromaDB + chat model
  `-- generate_weekly_insight() -> retrieval.py -> ChromaDB + chat model
```

### Component Map

| Component | Responsibility |
| --- | --- |
| [`app.py`](app.py) | Loads `.env`, wires up the model and store, owns chat history, and renders progress, answers, and sources. |
| [`services.py`](src/aeroinsight/services.py) | Backend entry points for ingestion, question answering, and briefs. Chooses retrieval settings and returns counts or an `Answer` with `text` and `sources`. |
| [`ingestion.py`](src/aeroinsight/ingestion.py) | Parses RSS with `feedparser`, extracts article text with Beautiful Soup, and creates LangChain document chunks with source metadata. |
| [`vector_store.py`](src/aeroinsight/vector_store.py) | Connects Google Gemini embeddings to ChromaDB and opens the local `aviation_news` collection in `chroma_db/`, relative to the working directory. |
| [`retrieval.py`](src/aeroinsight/retrieval.py) | Builds the LangChain chain that retrieves chunks and passes them, the user input, and chat history to the model prompt. |
| [`prompts.py`](src/aeroinsight/prompts.py) | Defines the chat and brief instructions, the fixed brief query, and the format for retrieved excerpts. |
| [`llm.py`](src/aeroinsight/llm.py) | Creates a Hugging Face, OpenAI, or Gemini chat model independently of Streamlit. |
| [`config.py`](src/aeroinsight/config.py) | Holds the default feeds, storage path, and provider settings. The current defaults are Llama 3.1 70B Instruct via Scaleway and Gemini Embedding 2 Preview. |

### How the Workflows Connect

1. **Index articles.** `ingest_news()` reads RSS entries and fetches the article body from each source URL rather than indexing feed teasers. Entries with no extracted text produce no chunks. Gemini embeds the chunks, and ChromaDB stores them with metadata such as title, link, and publication date.
2. **Answer a question.** `answer_question()` searches the index by similarity to the current question. General news requests can retry without a similarity threshold when nothing matches. The chat model receives the retrieved excerpts and any caller-supplied history. The service returns the generated text and the retrieved sources, deduplicated by URL.
3. **Generate a brief.** `generate_weekly_insight()` uses the same retrieval pipeline with a fixed query, a business-analysis prompt, and no chat history. The brief is generated on demand; despite the button label, the retrieval does not enforce a seven-day date filter.

## Tests

Run the offline backend and Streamlit tests from the repository root. They do not require provider credentials:

```bash
python -m unittest discover -s tests/tests
python -m unittest discover -s tests/integration
```

## 📋 Enhancements Plan

#### 📈 Data Insights
- [ ] Generate smarter business insights.
- [ ] Add a dashboard to visualize the insights.

#### 📎User Interface
- [ ] ***Scoring layer pipeline*** to filter out low-quality responses in real-time:
   <p align="left" style="width:60%; margin-top:auto;">
      <img src="https://contributor.insightmediagroup.io/wp-content/uploads/2026/04/The-architecture-scaled.png" alt="Scoring Architecture"/>
      <br/>
      <em>Architecture:
      <a href="https://towardsdatascience.com/rag-hallucinates-i-built-a-self-healing-layer-that-fixes-it-in-real-time/">Detect, Score, Heal, Route</a>.</em>
   </p>
- [x] Customizable RSS feeds.
- [x] Improve chat history.
- [ ] Integrate with a cloud service for scalable storage and processing.
- [ ] Add a web interface for easier access from any device.
