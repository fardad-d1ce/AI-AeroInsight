"""Defaults shared by the application and its integrations."""

CHAT_MODEL = "meta-llama/Llama-3.1-70B-Instruct"
DEFAULT_CHAT_BACKEND = "huggingface"
DEFAULT_CHAT_MODELS = {
    "huggingface": CHAT_MODEL,
    "openai": "gpt-4.1-mini",
    "gemini": "gemini-2.5-flash",
}
EMBEDDING_MODEL = "gemini-embedding-2-preview"
CHROMA_DB_DIR = "chroma_db"

DEFAULT_FEED_URLS = (
    "https://simpleflying.com/feed/",
    "https://www.defensenews.com/arc/outboundfeeds/rss/category/air/",
    "https://www.twz.com/feed",
    "https://www.airbus.com/en/rss-all-feeds/15571?tid=15571&fid=29711",  # Airbus Commercial
    "https://www.airbus.com/en/rss-all-feeds/15576?tid=15576&fid=29721",  # Airbus Defense
    "https://boeing.mediaroom.com/news-releases-statements?pagetemplate=rss&category=786",  # Boeing Commercial Airplanes
    "https://boeing.mediaroom.com/news-releases-statements?pagetemplate=rss&category=791",  # Boeing Commercial Services
    "https://boeing.mediaroom.com/news-releases-statements?pagetemplate=rss&category=795",  # Boeing Defense
)
