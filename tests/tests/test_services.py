from unittest import TestCase
from unittest.mock import Mock, patch, sentinel

from langchain_core.documents import Document

from aeroinsight import services


class ServiceTests(TestCase):
    @patch.object(services, "build_chain")
    def test_general_news_fallback_reuses_history_and_deduplicates_sources(self, build_chain):
        first = Mock()
        first.invoke.return_value = {"answer": "No results", "context": []}
        fallback = Mock()
        source = {"title": "Fleet update", "link": "https://example.com/fleet"}
        fallback.invoke.return_value = {
            "answer": "Fleet news",
            "context": [
                Document(page_content="First chunk", metadata=source),
                Document(page_content="Second chunk", metadata=source),
            ],
        }
        build_chain.side_effect = [first, fallback]
        question = "Show me the latest fleet news"

        result = services.answer_question(
            sentinel.llm, sentinel.store, question, [("assistant", "Earlier answer"), ("user", question)]
        )

        self.assertEqual(result, services.Answer("Fleet news", [source]))
        self.assertEqual(build_chain.call_args_list[0].kwargs, {
            "search_type": "similarity_score_threshold", "search_kwargs": {"k": 5, "score_threshold": 0.4}
        })
        self.assertEqual(build_chain.call_args_list[1].kwargs, {
            "search_type": "similarity", "search_kwargs": {"k": 5}
        })
        first_input = first.invoke.call_args.args[0]
        fallback_input = fallback.invoke.call_args.args[0]
        self.assertEqual(first_input["input"], question)
        self.assertEqual(fallback_input["input"], f"Give me the latest news about {question}")
        self.assertEqual(fallback_input["chat_history"], first_input["chat_history"])
        self.assertEqual([message.type for message in first_input["chat_history"]], ["ai", "human"])

    @patch.object(services, "build_chain")
    def test_specific_question_does_not_retry_without_sources(self, build_chain):
        build_chain.return_value.invoke.return_value = {"answer": "No results", "context": []}

        result = services.answer_question(sentinel.llm, sentinel.store, "Who acquired the airline?", [])

        self.assertEqual(result, services.Answer("No results", []))
        build_chain.assert_called_once()

    @patch.object(services, "build_chain")
    def test_weekly_brief_keeps_search_settings_and_empty_history(self, build_chain):
        build_chain.return_value.invoke.return_value = {"answer": "Weekly brief", "context": []}

        result = services.generate_weekly_insight(sentinel.llm, sentinel.store)

        self.assertEqual(result, services.Answer("Weekly brief", []))
        build_chain.assert_called_once_with(
            sentinel.llm, sentinel.store, services.INSIGHT_SYSTEM_PROMPT,
            search_type="similarity_score_threshold", search_kwargs={"k": 10, "score_threshold": 0.3},
        )
        build_chain.return_value.invoke.assert_called_once_with({
            "input": services.INSIGHT_QUERY, "chat_history": [],
        })

    @patch.object(services, "fetch_news", return_value=[])
    @patch.object(services, "add_documents_to_store")
    def test_ingestion_skips_index_when_there_are_no_articles(self, index, fetch):
        feed_urls = ["https://example.com/feed"]
        progress = Mock()

        self.assertEqual(services.ingest_news(feed_urls, on_progress=progress), services.IngestionResult(0, 0))
        fetch.assert_called_once_with(feed_urls)
        index.assert_not_called()
        progress.assert_not_called()
