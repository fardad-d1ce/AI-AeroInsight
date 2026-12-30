from aeroinsight.ingestion import fetch_feed_news

FEEDS = {
    "Simple Flying": "https://simpleflying.com/feed/",
    "Airbus Commercial": "https://www.airbus.com/en/rss-all-feeds/15571?tid=15571&fid=29711",
}

def main():
    for name, url in FEEDS.items():
        items = fetch_feed_news(url)
        print(f"\n{name}: {len(items)} items")

        for item in items[:2]:
            content = item["content"]
            print(f"\nTitle: {item['title']}")
            print(f"Link: {item['link']}")
            print(f"Content ({len(content.split())} words): {content[:600]}")

if __name__ == "__main__":
    main()