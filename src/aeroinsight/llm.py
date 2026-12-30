"""Construct a chat model independently of the UI and article embeddings."""

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from .config import DEFAULT_CHAT_MODELS

CHAT_API_KEY_ENV = {
    "huggingface": "HUGGINGFACEHUB_API_TOKEN",
    "openai": "OPENAI_API_KEY",
    "gemini": "Gemini_API_KEY",
}


def create_chat_model(
    *, chat_backend: str, model: str | None = None, api_key: str | None = None
) -> BaseChatModel:
    """Build the selected backend's chat model with its own credentials."""
    if chat_backend not in DEFAULT_CHAT_MODELS:
        supported = ", ".join(DEFAULT_CHAT_MODELS)
        raise ValueError(f"Chat backend {chat_backend!r} is not supported. Choose one of: {supported}.")
    if not api_key or not api_key.strip():
        raise ValueError(f"Set {CHAT_API_KEY_ENV[chat_backend]} to use the {chat_backend} chat backend.")

    model = (model or "").strip() or DEFAULT_CHAT_MODELS[chat_backend]
    api_key = api_key.strip()
    if chat_backend == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ModuleNotFoundError as exc:
            if exc.name != "langchain_openai":
                raise
            raise ValueError("Install OpenAI support with `python -m pip install -e '.[openai]'`.") from exc
        return ChatOpenAI(model=model, api_key=api_key)
    if chat_backend == "gemini":
        return ChatGoogleGenerativeAI(model=model, api_key=api_key, vertexai=False)

    llm_endpoint = HuggingFaceEndpoint(
        repo_id=model,
        task="text-generation",  # Fixes the "conversational task not supported" error
        max_new_tokens=1024,
        temperature=0.0,
        streaming=True,
        huggingfacehub_api_token=api_key,
    )
    chat_model = ChatHuggingFace(llm= llm_endpoint)
    return chat_model
