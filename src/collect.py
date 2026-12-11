#!/usr/bin/env python3
"""Collect a daily sample of X posts about AI coding agents with the Grok API x_search tool.

Usage:
  python src/collect.py                     # yesterday (UTC)
  python src/collect.py --date 2026-12-01
  python src/collect.py --from 2026-11-16 --to 2026-12-10 --step 2
  python src/collect.py --mock --from 2026-11-16 --to 2026-12-10   # synthetic data, no API calls
"""
import argparse
import datetime as dt
import json
import os
import random
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
POSTS_DIR = ROOT / "data" / "posts"
STATUS_RE = re.compile(r"https?://(?:www\.)?(?:x|twitter)\.com/([A-Za-z0-9_]{1,15})/status/(\d{10,20})")
TWITTER_EPOCH_MS = 1288834974657
SENTIMENTS = ("positive", "neutral", "negative")
POST_PRICE = 5 / 1000      # USD per post fetched by x_search
PROFILE_PRICE = 10 / 1000  # USD per profile fetched


def post_time(post_id: str) -> dt.datetime:
    """X post ids are snowflakes: the creation time is encoded in the id itself."""
    ms = (int(post_id) >> 22) + TWITTER_EPOCH_MS
    return dt.datetime.fromtimestamp(ms / 1000, tz=dt.timezone.utc)


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def brand_block(cfg: dict) -> str:
    lines = []
    for b in cfg["brands"]:
        also = f" (also called: {', '.join(b['aliases'])})" if b.get("aliases") else ""
        lines.append(f'- "{b["id"]}": {b["name"]}{also}')
    return "\n".join(lines)


def build_prompt(cfg: dict, day: str, subject: str) -> str:
    ids = [b["id"] for b in cfg["brands"]]
    return f"""Search X for posts published on {day} (UTC) about: {subject}

Return ONLY a JSON array (no prose, no code fence) with up to {cfg['posts_per_request']} objects, one per post.
Rules:
- Include only posts returned by your search tools, with their exact URL. Never invent or guess a post.
- Original posts and replies by real users only. Skip ads, giveaways, bots, and posts by the products' official accounts.
- Prefer variety of authors: at most 2 posts per author.

Tracked products:
{brand_block(cfg)}

Each object:
{{"url": "https://x.com/<author>/status/<id>",
  "lang": "<ISO 639-1>",
  "brands": [subset of {json.dumps(ids)} that the post is actually about; [] if none],
  "name_used": "cursor" | "grok_build" | "both" | null   (only when the post is about grok_build: which name does the author use?),
  "sentiment": "positive" | "neutral" | "negative"   (toward the tracked product(s)),
  "topic": one of {json.dumps(cfg['topics'])},
  "summary": "<what the post says, in your own words, max 15 words>"}}"""


def call_grok(cfg: dict, prompt: str, day: str, excluded: list[str]) -> tuple[str, dict]:
    """One Responses API request with the server-side x_search tool. Returns (text, raw dict)."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["XAI_API_KEY"], base_url="https://api.x.ai/v1")
    next_day = (dt.date.fromisoformat(day) + dt.timedelta(days=1)).isoformat()
    tool = {"type": "x_search", "from_date": day, "to_date": next_day}  # to_date is exclusive
    if excluded:
        tool["excluded_x_handles"] = excluded[:20]
    resp = client.responses.create(
        model=os.environ.get("XAI_MODEL", cfg["model"]),
        input=[{"role": "user", "content": prompt}],
        tools=[tool],
        extra_body={"max_turns": cfg.get("max_turns", 2)},
    )
    return resp.output_text or "", resp.model_dump(mode="json")


def parse_posts(text: str, raw: dict, cfg: dict, day: str, sample: str) -> tuple[list[dict], dict]:
    """Validate the model's JSON. Anything we cannot verify is dropped and counted."""
    stats = {"returned": 0, "bad_url": 0, "wrong_day": 0, "kept": 0}
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return [], stats
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return [], stats
    known = {b["id"] for b in cfg["brands"]}
    raw_dump = json.dumps(raw, ensure_ascii=False)
    posts = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        stats["returned"] += 1
        m = STATUS_RE.search(str(it.get("url", "")))
        if not m:
            stats["bad_url"] += 1
            continue
        author, pid = m.group(1), m.group(2)
        created = post_time(pid)
        if created.date().isoformat() != day:   # the id itself says when the post was written
            stats["wrong_day"] += 1
            continue
        brands = [b for b in it.get("brands") or [] if b in known]
        name_used = it.get("name_used") if it.get("name_used") in ("cursor", "grok_build", "both") else None
        if "grok_build" not in brands:
            name_used = None
        sentiment = it.get("sentiment") if it.get("sentiment") in SENTIMENTS else "neutral"
        topic = it.get("topic") if it.get("topic") in cfg["topics"] else "other"
        posts.append({
            "id": pid,
            "url": f"https://x.com/{author}/status/{pid}",
            "author": author.lower(),
            "created_at": created.isoformat(timespec="seconds"),
            "lang": str(it.get("lang") or "")[:5],
            "brands": brands,
            "name_used": name_used,
            "sentiment": sentiment,
            "topic": topic,
            "summary": " ".join(str(it.get("summary") or "").split()[:20]),
            "samples": [sample],
            # True when the id also appears outside the model's own answer (tool results / citations)
            "cited": raw_dump.count(pid) > text.count(pid),
        })
        stats["kept"] += 1
    return posts, stats


def tool_usage(raw: dict) -> dict:
    d = ((raw.get("usage") or {}).get("server_side_tool_usage_details")) or {}
    return {k: int(d.get(k) or 0) for k in ("x_search_calls", "x_posts_fetched", "x_users_fetched")}


def mock_request(cfg: dict, day: str, sample: str, brand_id: str | None, rng: random.Random) -> list[dict]:
    """Synthetic posts with valid snowflake ids. For previewing the dashboard only."""
    d = dt.date.fromisoformat(day)
    days_since_rename = (d - dt.date(2026, 11, 30)).days
    p_new = 0.05 if days_since_rename < 0 else min(0.75, 0.25 + 0.04 * days_since_rename)
    weights = {"grok_build": 0.34, "claude_code": 0.33, "codex": 0.22, "gemini_cli": 0.11}
    posts = []
    for _ in range(rng.randint(14, cfg["posts_per_request"])):
        ts = dt.datetime.combine(d, dt.time(rng.randint(0, 23), rng.randint(0, 59)), dt.timezone.utc)
        pid = str(((int(ts.timestamp() * 1000) - TWITTER_EPOCH_MS) << 22) + rng.randint(0, 4_000_000))
        if brand_id:
            brands = [brand_id]
        else:
            brands = [b for b, w in weights.items() if rng.random() < w * 1.3]
        name_used = None
        if "grok_build" in brands:
            r = rng.random()
            name_used = "grok_build" if r < p_new else ("both" if r < p_new + 0.12 else "cursor")
        author = f"mock_user_{rng.randint(1, 400)}"
        posts.append({
            "id": pid, "url": f"https://x.com/{author}/status/{pid}", "author": author,
            "created_at": ts.isoformat(timespec="seconds"), "lang": "en", "brands": brands,
            "name_used": name_used,
            "sentiment": rng.choices(SENTIMENTS, [0.4, 0.38, 0.22])[0],
            "topic": rng.choice(cfg["topics"]), "summary": "Synthetic sample post (mock data).",
            "samples": [sample], "cited": False,
        })
    return posts


def collect_day(cfg: dict, day: str, mock: bool) -> dict:
    requests = [("category", None, q) for q in cfg["category_queries"]]
    for b in cfg["brands"]:
        names = ", ".join([b["name"], *b.get("aliases", [])])
        requests.append(("brand", b["id"], f"the AI coding product {names}"))
    official = sorted({h for b in cfg["brands"] for h in b.get("official_handles", [])})

    merged: dict[str, dict] = {}
    usage = {"requests": 0, "x_search_calls": 0, "x_posts_fetched": 0, "x_users_fetched": 0}
    quality = {"returned": 0, "bad_url": 0, "wrong_day": 0, "kept": 0}
    rng = random.Random(day)
    for sample, brand_id, subject in requests:
        if mock:
            posts = mock_request(cfg, day, sample, brand_id, rng)
        else:
            text, raw = call_grok(cfg, build_prompt(cfg, day, subject), day, official)
            posts, stats = parse_posts(text, raw, cfg, day, sample)
            for k, v in stats.items():
                quality[k] += v
            for k, v in tool_usage(raw).items():
                usage[k] += v
        usage["requests"] += 1
        for p in posts:
            if p["id"] in merged:   # same post found by two requests: keep one record
                old = merged[p["id"]]
                old["samples"] = sorted(set(old["samples"]) | set(p["samples"]))
                old["brands"] = sorted(set(old["brands"]) | set(p["brands"]))
                old["name_used"] = old["name_used"] or p["name_used"]
                old["cited"] = old["cited"] or p["cited"]
            else:
                merged[p["id"]] = p
    usage["est_tool_cost_usd"] = round(
        usage["x_posts_fetched"] * POST_PRICE + usage["x_users_fetched"] * PROFILE_PRICE, 3)
    return {"day": day, "mock": mock, "collected_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "usage": usage, "quality": quality,
            "posts": sorted(merged.values(), key=lambda p: p["id"])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date")
    ap.add_argument("--from", dest="date_from")
    ap.add_argument("--to", dest="date_to")
    ap.add_argument("--step", type=int, default=1, help="collect every Nth day of the range")
    ap.add_argument("--mock", action="store_true", help="write synthetic data, no API calls")
    ap.add_argument("--force", action="store_true", help="re-collect days that already have a file")
    args = ap.parse_args()

    yesterday = dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    if args.date_from:
        start = dt.date.fromisoformat(args.date_from)
        end = dt.date.fromisoformat(args.date_to) if args.date_to else yesterday
        days = [start + dt.timedelta(days=i) for i in range(0, (end - start).days + 1, max(1, args.step))]
    else:
        days = [dt.date.fromisoformat(args.date) if args.date else yesterday]

    if not args.mock and not os.environ.get("XAI_API_KEY"):
        print("XAI_API_KEY is not set (use --mock to preview without the API).", file=sys.stderr)
        return 2

    cfg = load_config()
    POSTS_DIR.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for d in days:
        out = POSTS_DIR / f"{d.isoformat()}.json"
        if out.exists() and not args.force:
            print(f"{d}  skip (exists)")
            continue
        result = collect_day(cfg, d.isoformat(), args.mock)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
        u, q = result["usage"], result["quality"]
        total += u["est_tool_cost_usd"]
        print(f"{d}  posts kept={len(result['posts'])}  dropped: bad_url={q['bad_url']} wrong_day={q['wrong_day']}"
              f"  fetched={u['x_posts_fetched']}  ~${u['est_tool_cost_usd']}")
    print(f"Estimated x_search cost for this run: ~${total:.2f} (plus model tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
