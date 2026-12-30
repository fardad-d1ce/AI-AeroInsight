from types import ModuleType
from unittest import TestCase
from unittest.mock import Mock, patch

from aeroinsight import llm
from aeroinsight.config import CHAT_MODEL, DEFAULT_CHAT_MODELS


class ChatModelTests(TestCase):
    def test_huggingface_keeps_existing_defaults(self):
        with (
            patch.object(llm, "HuggingFaceEndpoint") as llm_endpoint,
            patch.object(llm, "ChatHuggingFace") as chat_model,
        ):
            result = llm.create_chat_model(chat_backend="huggingface", api_key="test-key")

        self.assertIs(result, chat_model.return_value)
        chat_model.assert_called_once_with(llm=llm_endpoint.return_value)
        self.assertEqual(llm_endpoint.call_args.kwargs["repo_id"], CHAT_MODEL)
        self.assertEqual(llm_endpoint.call_args.kwargs["huggingfacehub_api_token"], "test-key")

    def test_gemini_uses_the_direct_api_and_default_model(self):
        with patch.object(llm, "ChatGoogleGenerativeAI") as chat:
            result = llm.create_chat_model(chat_backend="gemini", api_key="test-key")

        self.assertIs(result, chat.return_value)
        chat.assert_called_once_with(
            model=DEFAULT_CHAT_MODELS["gemini"], api_key="test-key", vertexai=False
        )

    def test_openai_passes_model_override_and_key(self):
        openai = ModuleType("langchain_openai")
        openai.ChatOpenAI = Mock()
        with patch.dict("sys.modules", {"langchain_openai": openai}):
            result = llm.create_chat_model(chat_backend="openai", model="custom-model", api_key="test-key")

        self.assertIs(result, openai.ChatOpenAI.return_value)
        openai.ChatOpenAI.assert_called_once_with(model="custom-model", api_key="test-key")

    def test_openai_explains_how_to_install_optional_support(self):
        with patch.dict("sys.modules", {"langchain_openai": None}):
            with self.assertRaisesRegex(ValueError, r"\.\[openai\]"):
                llm.create_chat_model(chat_backend="openai", api_key="test-key")

    def test_unknown_backend_lists_the_supported_choices(self):
        with self.assertRaisesRegex(ValueError, "huggingface, openai, gemini"):
            llm.create_chat_model(chat_backend="unknown")

    def test_blank_keys_name_the_required_environment_variable(self):
        for backend, key_name in llm.CHAT_API_KEY_ENV.items():
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(ValueError, key_name):
                    llm.create_chat_model(chat_backend=backend, api_key=" ")
