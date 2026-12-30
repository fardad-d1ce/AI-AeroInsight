"""Use cases for refreshing news, answering questions, and generating briefs."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage

from .ingestion import fetch_news, process_news_to_documents
from .prompts import CHAT_SYSTEM_PROMPT, INSIGHT_QUERY, INSIGHT_SYSTEM_PROMPT
from .retrieval import build_chain
from .vector_store import add_documents_to_store

IngestionStage = Literal["fetched", "chunked"]
GENERAL_NEWS_KEYWORDS = ("news", "latest", "updates", "what's happening", "bring up", "show me")


class Source(TypedDict):
    title: str
    link: str


@dataclass
class Answer:
    text: str
    sources: list[Source]


@dataclass
class IngestionResult:
    article_count: int
    chunk_count: int


def ingest_news(
    feed_urls: Iterable[str],
    *,
    on_progress: Callable[[IngestionStage, int], None] | None = None,
) -> IngestionResult:
    """Index the selected feeds and return article and chunk counts."""
    articles = fetch_news(feed_urls)
    if not articles:
        return IngestionResult(article_count=0, chunk_count=0)

    if on_progress:
        on_progress("fetched", len(articles))
    documents = process_news_to_documents(articles)
    if on_progress:
        on_progress("chunked", len(documents))
    add_documents_to_store(documents)
    return IngestionResult(article_count=len(articles), chunk_count=len(documents))


def _format_answer(response) -> Answer:
    """Format the response from the LLM to an Answer object: 
    - The response is expected to have a 'answer' and 'context' field.
    - Links in the context are deduplicated.
    """
    sources: list[Source] = []
    seen_links = set()
    for document in response["context"]:
        link = document.metadata.get("link", "N/A")
        if link not in seen_links:
            sources.append({"title": document.metadata.get("title", "Unknown"), 
                            "link": link})
            seen_links.add(link)
    return Answer(text=response["answer"], sources=sources)


def answer_question(llm, vector_store, 
                    question: str, 
                    history: Iterable[tuple[str, str]]
                    ) -> Answer:
    """Answer the question question using the LLM and vector store.
    - The history is expected to be a list of tuples of the form (role, content).
    - role: 'user' or 'assistant'
    """
    chat_history = [
        HumanMessage(content=content) if role == "user" else AIMessage(content=content)
        for role, content in history
        if role in ("user", "assistant")
    ]
    chain = build_chain(
        llm, vector_store, CHAT_SYSTEM_PROMPT,
        search_type="similarity_score_threshold", 
        search_kwargs={"k": 5, "score_threshold": 0.4},
    )
    response = chain.invoke({"input": question, "chat_history": chat_history})

    # General news requests get a second similarity search without a threshold.
    if not response["context"] and any(keyword in question.lower() 
                                        for keyword in GENERAL_NEWS_KEYWORDS
                                        ):
        fallback = build_chain(
            llm, vector_store, CHAT_SYSTEM_PROMPT, search_type="similarity", search_kwargs={"k": 5},
        )
        response = fallback.invoke({
            "input": f"Give me the latest news about {question}",
            "chat_history": chat_history,
        })
    return _format_answer(response)


def generate_weekly_insight(llm, vector_store) -> Answer:
    chain = build_chain(
        llm, vector_store, INSIGHT_SYSTEM_PROMPT,
        search_type="similarity_score_threshold", search_kwargs={"k": 10, "score_threshold": 0.3},
    )
    response = chain.invoke({"input": INSIGHT_QUERY, "chat_history": []})
    return _format_answer(response)
