from email.message import Message
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import feedparser

from aeroinsight import ingestion


LINK = "https://example.com/press-release"


class FeedIngestionTests(TestCase):
    def fetch_item(self, item_xml):
        feed = feedparser.parse(f"""
            <rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
              <channel><title>News</title><item>
                <title>Fleet update</title><link>{LINK}</link>{item_xml}
              </item></channel>
            </rss>
        """)
        with patch.object(ingestion.feedparser, "parse", return_value=feed):
            return ingestion.fetch_feed_news("https://example.com/feed")[0]

    def test_linked_article_is_used_regardless_of_feed_text(self):
        long_description = " ".join(["summary"] * 100)
        for item_xml in (
            "",
            f"<description>{long_description}</description>",
            "<content:encoded><![CDATA[<p>Feed teaser.</p>]]></content:encoded>",
        ):
            with self.subTest(item_xml=item_xml):
                page = BytesIO(b"""
                    <article>Unrelated teaser outside main</article>
                    <main><article>Unrelated teaser inside main</article><section id="article-body">
                      <nav>Menu</nav><p>The fleet now has 23 aircraft.</p>
                      <aside>Related stories</aside><footer>Copyright</footer>
                    </section></main>
                """)
                page.headers = Message()
                page.headers["Content-Type"] = "text/html; charset=utf-8"
                with patch.object(ingestion, "urlopen", return_value=page) as open_page:
                    item = self.fetch_item(item_xml)
                open_page.assert_called_once_with(LINK, timeout=5)
                self.assertEqual(item["title"], "Fleet update")
                self.assertEqual(item["link"], LINK)
                self.assertEqual(item["content"], "The fleet now has 23 aircraft.")
                self.assertIn(item["content"], ingestion.process_news_to_documents([item])[0].page_content)
