# agent-pulse

Daily sample of X posts about AI coding agents, collected with the Grok API x_search tool.

- src/collect.py: one Responses API request per query, validates posts, writes data/posts/YYYY-MM-DD.json
- src/aggregate.py: builds docs/data/summary.json
- docs/index.html: static dashboard (Chart.js), served by GitHub Pages
- config.yaml: products, aliases, queries, topics

Rules:
- Keep it small: plain Python, no framework, no database.
- Metrics are shares within a sample, never volume counts.
- Never keep a post that fails validation (URL pattern, snowflake date).
- Mock data must always be flagged ("mock": true) and never mixed with real data.
- Every change comes with a test or a manual check you actually ran. Say what you ran.
- API key comes from XAI_API_KEY. Never print or commit it.
