# agent-pulse

How do developers on X talk about AI coding agents? `agent-pulse` takes a daily sample of posts with the
**Grok API `x_search` tool**, lets Grok classify each post, and publishes a small static dashboard.

## Why this exists

On November 30, 2026, Cursor became Grok Build. Renames are hard: people keep using the name they know, and a new name takes time to settle in. I wanted to watch that process as it happens — how quickly developers on X start saying "Grok Build", and how the conversation about AI coding agents looks around it.

## Status

First real snapshot: December 10, 2026 (76 posts). More days are being collected, so the charts will turn into trends over time. Early numbers are small samples and should be read as a first look, not a conclusion.

In the first snapshot, posts about the product still mostly used the name "Cursor". That is expected so soon after a rename, and it is exactly what this project is here to follow.

## How Grok is used

- **Grok API with the x_search tool** finds posts on X for each day and query.
- **Grok** classifies each post: which product it is about, which name the author uses, sentiment and topic.
- **Grok Build** was used to develop this project: retries and error handling, tests, the dashboard's snapshot view. See the commit history.

The first question it tracks: **Cursor was renamed Grok Build on 30 November 2026. How fast does the new name catch on?**

Live dashboard: `https://<your-user>.github.io/agent-pulse/`

## What it measures

| Metric | How it is computed |
|---|---|
| Name adoption | Among sampled posts about the product, the share that say "Cursor", "Grok Build", or both |
| Share of voice | Among posts found by **brand-neutral** searches, the share that mention each product |
| Sentiment and topics | Grok classifies each sampled post (positive / neutral / negative, one topic) |
| New voices | Authors seen for the first time talking about a product |

All series use a 7-day rolling window.

## How it works

```
config.yaml ──> src/collect.py ──> data/posts/YYYY-MM-DD.json ──> src/aggregate.py ──> docs/data/summary.json ──> docs/index.html
                 Grok API                one file per day                                     GitHub Pages
                 (x_search)
```

1. For each day, `collect.py` sends one request per brand-neutral query and one per product to the
   Responses API with the server-side `x_search` tool, restricted to that day (`from_date` / `to_date`).
2. Grok searches X and returns a JSON list: post URL, products mentioned, name used, sentiment, topic, short summary.
3. The script validates every item before keeping it (see below), merges duplicates, and writes one file per day.
4. `aggregate.py` builds the dashboard data. A GitHub Action runs both every day and commits the result.

## Methodology and limits

This is a **sample, not a census**. Read the numbers as proportions inside the sample.

- **No volume counts.** Each request returns at most 25 posts, so "mentions per day" would only measure the cap.
  The dashboard reports shares, never totals.
- **Share of voice uses brand-neutral queries only.** A search for "Claude Code" trivially returns Claude Code.
  Brand-named searches feed sentiment, topics and naming, not share of voice.
- **Naming is partly query-dependent.** Brand searches name both "Cursor" and "Grok Build", but X's ranking decides
  what comes back. Treat the trend as the signal, not the exact level.
- The product query in the first snapshot listed one "Grok Build" name and several "Cursor" aliases, which may favor posts with the old name. Later collections will use balanced queries.
- **Results vary between runs.** `x_search` is a model using a search tool, not a deterministic export.
- **Checks against invented posts.** A post is kept only if its URL is a valid `x.com/<user>/status/<id>` link and
  the timestamp encoded in the id (X ids are snowflakes) falls on the requested day. Dropped items are counted in
  each day file under `quality`. The `cited` flag marks ids that also appear in the tool results or citations.
- **Classification is by the model.** Sentiment and topic labels are not human-verified. `docs/` shows links so
  anyone can spot-check.
- **X only.** No Reddit, Hacker News or Discord.
- Official product accounts are excluded from search. Only ids, handles, labels and a model-written summary are
  stored, not post text.

## Run it

```bash
pip install -r requirements.txt

# Preview the dashboard with synthetic data (no API key, clearly labelled as sample data)
python src/collect.py --mock --from 2026-11-16 --to 2026-12-10
python src/aggregate.py
python -m http.server -d docs 8000     # open http://localhost:8000

# Real data
rm data/posts/*.json                   # remove the synthetic files first
export XAI_API_KEY=...
python src/collect.py --date 2026-12-10          # one day: check the printed cost first
python src/collect.py --from 2026-11-16 --step 2 # backfill every 2nd day
python src/aggregate.py
```

### Cost

`x_search` is billed per post fetched ($5 per 1,000) plus model tokens. One day is 6 requests
(2 neutral queries + 4 products). The script prints the fetched count and an estimate after every day, so run a
single day before a backfill. Lower `max_turns` or `posts_per_request` in `config.yaml` to spend less.

### Deploy

1. Push to GitHub. Add the repository secret `XAI_API_KEY`.
2. Settings → Pages → deploy from branch `main`, folder `/docs`.
3. The `Daily collect` workflow runs at 03:17 UTC. It can also be started by hand for a given date.

## Track something else

Edit `config.yaml`: products, aliases, official handles, neutral queries, topics. Nothing in the code is specific
to coding agents except the "name adoption" chart, which reads `track_naming`.

## License

MIT
