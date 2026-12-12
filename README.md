# Gradus

A one-stop growth app for small businesses and creators.

- **Grow:** Idea studio, hook check, follower ladder, insights and your profile. When the server is running, ideas are written by Claude from this week's news in your niche (found with Tavily), and each idea lists the pages it's based on.
- **Connect:** live search for grants, consultants, identity communities (Black-owned, Latino-owned, women-owned and more) and local businesses in any city. Results show addresses on a map, link to their sources, and can be saved and tracked (contacted, applied, joined).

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
- The creator table and ladder use sample creators.
- Saved items, your profile and ideas are stored in your browser only.

Built on the [Tavily hackathon starter](https://github.com/lakshyaag-tavily/tavily-hackathon-starter) (MIT).
