# Gradus

A one-stop growth app for small businesses and creators.

- **Grow:** Idea studio, hook check, follower ladder, insights and your profile. When the server is running, ideas are written by Claude from this week's news in your niche (found with Tavily), and each idea lists the pages it's based on.
- **Home:** live articles on growing a business and social accounts from major publications (Forbes, Inc., Business Insider, HBR, CNBC and others), plus a pinned creator economy outlook for 2027. Refreshed every 30 minutes in the page, cached 6 hours on the server.
- **Connect:** live search for grants, consultants, identity communities (Black-owned, Latino-owned, women-owned and more) and local businesses in any city. Each result opens as a review-style profile with photos, rating, quotes, services and hours when its pages state them. Results show on a map, link to their sources, and can be saved and tracked.
- **Directory, Ladder and Insights:** real creator and business accounts across 8 industries and several platforms, found with Tavily. A background monitor rebuilds the list every `GRADUS_REFRESH_HOURS` (default 6), saves it to `data/accounts.json`, and records new accounts and follower changes under "Recent updates".
- **Market check (Insights):** enter a business, idea or creator account with its industry, city, platform and followers. Gradus searches live and returns the top competitors near you, market signals, openings, quick wins, steps to compete, a three-stage scaling plan, recent funding deals in the field (VC, private equity, grants; from PitchBook, Crunchbase and deal news pages) and local organizations that can help you grow.

## Run it

Copy `.env.example` to `.env` and add your `ANTHROPIC_API_KEY` and `TAVILY_API_KEY`, then:

```bash
uv sync
uv run server.py
```

Then open http://localhost:8000.

Without the server (for example, opening `static/index.html` directly), the app still works, but it shows sample data and template ideas instead of live results.

## Notes

- Model: `claude-opus-5-5` by default. Set `GRADUS_MODEL` to change it. Server-side refusal fallbacks are on (`fallbacks: "default"`).
- Every live result must come from a Tavily search result. The server drops any listing whose source URL wasn't in the search results.
- The map uses OpenStreetMap tiles and Nominatim geocoding, which allows one request per second. Places without a street address get a Directions link instead of a pin.
- Follower counts, ratings, quotes, deal amounts and contact details are kept only when the text appears on the cited page. View counts on articles can't be checked, so the feed uses major publications instead.
- Funding deals come from public pages on PitchBook, Crunchbase and deal news found through Tavily search, not from the PitchBook database itself, which needs a paid PitchBook license and API.
- With only a Tavily key, trends, brands and Connect show raw search results. Articles, review profiles, the live directory, the market check, ideas and hook rewrites need Claude too.
- Costs: a market check runs 12 Tavily searches and one Claude request. Each directory rebuild runs 24 searches and 8 Claude requests.
- Without the server, the directory, ladder and insights use labeled sample accounts.
- Saved items, your profile and ideas are stored in your browser only.

Built on the [Tavily hackathon starter](https://github.com/lakshyaag-tavily/tavily-hackathon-starter) (MIT).
