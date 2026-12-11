#!/usr/bin/env python3
"""Turn data/posts/*.json into docs/data/summary.json for the dashboard."""
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WINDOW = 7  # days in the rolling window


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    brands = [{"id": b["id"], "name": b["name"]} for b in cfg["brands"]]
    ids = [b["id"] for b in brands]
    files = sorted((ROOT / "data" / "posts").glob("*.json"))
    days_data = [json.loads(f.read_text()) for f in files]

    days, daily = [], []
    seen_authors = {b: set() for b in ids}
    usage = Counter()
    quality = Counter()
    for dd in days_data:
        posts = dd["posts"]
        cat = [p for p in posts if "category" in p["samples"]]
        sov = Counter(b for p in cat for b in p["brands"])
        naming = Counter(p["name_used"] for p in posts if p["name_used"])
        sentiment = {b: Counter() for b in ids}
        topics = {b: Counter() for b in ids}
        authors, new_authors = {}, {}
        for b in ids:
            mine = [p for p in posts if b in p["brands"]]
            for p in mine:
                sentiment[b][p["sentiment"]] += 1
                topics[b][p["topic"]] += 1
            a = {p["author"] for p in mine}
            authors[b] = len(a)
            new_authors[b] = len(a - seen_authors[b])
            seen_authors[b] |= a
        days.append(dd["day"])
        daily.append({"sov": sov, "naming": naming, "sentiment": sentiment, "topics": topics,
                      "authors": authors, "new_authors": new_authors, "n_category": len(cat), "n_posts": len(posts)})
        usage.update({k: v for k, v in dd.get("usage", {}).items() if isinstance(v, (int, float))})
        quality.update(dd.get("quality", {}))

    def window(i):
        lo = dt.date.fromisoformat(days[i]) - dt.timedelta(days=WINDOW - 1)
        return [daily[j] for j in range(i + 1) if dt.date.fromisoformat(days[j]) >= lo]

    sov_series = {b: [] for b in ids}
    naming_series = {k: [] for k in ("cursor", "both", "grok_build")}
    naming_n, sov_n = [], []
    for i in range(len(days)):
        w = window(i)
        s = sum((d["sov"] for d in w), Counter())
        tot = sum(s[b] for b in ids)
        sov_n.append(tot)
        for b in ids:
            sov_series[b].append(round(100 * s[b] / tot, 1) if tot else None)
        n = sum((d["naming"] for d in w), Counter())
        ntot = sum(n.values())
        naming_n.append(ntot)
        for k in naming_series:
            naming_series[k].append(round(100 * n[k] / ntot, 1) if ntot else None)

    last = window(len(days) - 1) if days else []
    sentiment_7d = {b: dict(sum((d["sentiment"][b] for d in last), Counter())) for b in ids}
    topics_7d = {b: dict(sum((d["topics"][b] for d in last), Counter()).most_common(5)) for b in ids}

    latest_posts = []
    for dd in reversed(days_data[-3:]):
        for p in dd["posts"]:
            if p["brands"]:
                latest_posts.append({k: p[k] for k in ("url", "author", "created_at", "brands", "sentiment", "topic", "summary", "name_used")})
    summary = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "mock": any(dd.get("mock") for dd in days_data),
        "window_days": WINDOW,
        "brands": brands,
        "days": days,
        "share_of_voice": sov_series, "share_of_voice_n": sov_n,
        "naming": naming_series, "naming_n": naming_n,
        "sentiment_7d": sentiment_7d, "topics_7d": topics_7d,
        "authors_seen_total": {b: len(seen_authors[b]) for b in ids},
        "new_authors": {b: [d["new_authors"][b] for d in daily] for b in ids},
        "posts_total": sum(d["n_posts"] for d in daily),
        "usage": dict(usage), "quality": dict(quality),
        "latest_posts": latest_posts[:40],
    }
    out = ROOT / "docs" / "data" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False) + "\n")
    print(f"Wrote {out.relative_to(ROOT)}: {len(days)} days, {summary['posts_total']} posts")


if __name__ == "__main__":
    main()
