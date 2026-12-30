import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

from aeroinsight import ingestion, llm, vector_store

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def make_fake_model(*, backend, model, api_key):
    if (backend, model, api_key) != ("gemini", "custom-model", "test-key"):
        raise AssertionError("Expected the configured Gemini backend, model, and key.")
    return FakeListChatModel(responses=["Fleet answer", "Fleet brief"])


class StreamlitFlowTests(TestCase):
    def test_ingestion_chat_and_weekly_brief(self):
        fixture = PROJECT_ROOT / "tests" / "fixtures" / "fleet_news.xml"
        with (
            TemporaryDirectory() as directory,
            patch.object(vector_store, "CHROMA_DB_DIR", directory),
            patch.object(vector_store, "_vector_store_cache", None),
            patch.object(vector_store, "GoogleGenerativeAIEmbeddings", return_value=FixedEmbeddings()),
            patch.object(llm, "create_chat_model", make_fake_model),
            patch.object(ingestion, "_fetch_article_text", return_value="The updated fleet now includes 23 aircraft."),
            patch("dotenv.load_dotenv"),
            patch.dict(os.environ, {
                "ANONYMIZED_TELEMETRY": "False",
                "LANGSMITH_TRACING": "false",
                "CHAT_BACKEND": "gemini",
                "CHAT_MODEL": "custom-model",
                "Gemini_API_KEY": "test-key",
            }),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
            self.assertFalse(app.exception)

            app.sidebar.text_input[0].set_value(str(fixture))
            app.sidebar.button[0].click().run()
            self.assertFalse(app.error)
            self.assertEqual(app.sidebar.success[0].value, "Indexed 1 document chunks to ChromaDB!")

            app.chat_input[0].set_value("What happened to the fleet?").run()
            self.assertFalse(app.error)
            self.assertEqual(app.chat_message[-1].markdown[0].value, "Fleet answer")
            self.assertEqual(app.chat_message[-1].expander[0].markdown[1].value,
                             "Link: https://example.com/fleet")

            app.sidebar.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("Weekly Business Insight", app.chat_message[-1].markdown[0].value)
            self.assertIn("Fleet brief", app.chat_message[-1].markdown[0].value)

    def test_missing_chat_key_is_reported_on_demand(self):
        with (
            patch("dotenv.load_dotenv"),
            patch.dict(os.environ, {"CHAT_BACKEND": "openai", "OPENAI_API_KEY": ""}),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)

            app.chat_input[0].set_value("What happened to the fleet?").run()
            self.assertFalse(app.exception)
            self.assertIn("Set OPENAI_API_KEY", app.error[0].value)
