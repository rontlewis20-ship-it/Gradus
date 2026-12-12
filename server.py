"""Gradus backend: Claude + Tavily power the creator growth app.

Run:
    uv run server.py
then open http://localhost:8000

Endpoints (all POST JSON, all cite the web pages they used):
    /api/trends  what's being talked about in your niche this week
    /api/idea    a video idea built on this week's news in your niche
    /api/brands  brands in your niche that work with small creators
    /api/hook    score a hook and get three rewrites (Claude only)
    /api/connect grants, consultants, communities or businesses in a city
    /api/geocode map coordinates for addresses (OpenStreetMap Nominatim)
"""

from __future__ import annotations

import json
import re
import os
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import tavily.errors
from anthropic import Anthropic
from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from tavily import TavilyClient

load_dotenv(find_dotenv())

MODEL = os.getenv("GRADUS_MODEL", "claude-opus-5-5")
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Gradus")
_claude: Anthropic | None = None
_tavily: TavilyClient | None = None


def claude() -> Anthropic:
    global _claude
    if _claude is None:
        _claude = Anthropic()
    return _claude


def web() -> TavilyClient:
    global _tavily
    if _tavily is None:
        _tavily = TavilyClient()
    return _tavily


# ---------- request and response shapes ----------

class Creator(BaseModel):
    niche: str = "AI & tech"
    platform: str = "Instagram"
    followers: int = 2000
    engagement: float = 5.0
    types: list[str] = []


class IdeaReq(Creator):
    topic: str = ""
    format: str = "Tutorial"


class HookReq(BaseModel):
    hook: str
    niche: str = "AI & tech"


class Source(BaseModel):
    title: str
    url: str


class Trend(BaseModel):
    title: str = Field(description="Short name of the trend or news item")
    summary: str = Field(description="One sentence: what happened")
    angle: str = Field(description="One sentence: a video a small creator could make about it")
    source_url: str = Field(description="URL of the search result this came from, copied exactly")


class Trends(BaseModel):
    trends: list[Trend]


class Breakdown(BaseModel):
    hook: str
    storytelling: str
    audio: str


class Idea(BaseModel):
    title: str
    hook: str = Field(description="The first line spoken or shown, under 14 words")
    outline: list[str] = Field(description="Exactly three script beats")
    why: str = Field(description="Why this will hold attention, 1-2 sentences")
    breakdown: Breakdown
    source_urls: list[str] = Field(description="URLs of the search results the idea is based on, copied exactly")


class Brand(BaseModel):
    name: str
    what: str = Field(description="What they sell, one sentence")
    why_fit: str = Field(description="Evidence they work with small creators, one sentence")
    pitch: str = Field(description="One-sentence pitch angle for this creator")
    source_url: str = Field(description="URL of the search result this came from, copied exactly")


class Brands(BaseModel):
    brands: list[Brand]


class ConnectReq(BaseModel):
    kind: str = Field("grant", pattern="^(grant|consultant|community|business)$")
    city: str = "Atlanta, GA"
    communities: list[str] = []
    category: str = ""
    business: str = ""
    query: str = ""


class Listing(BaseModel):
    name: str
    summary: str = Field(description="One or two sentences on what it is and who it serves")
    amount: str = Field(description="Grant amount or price as stated in the result, else empty string")
    deadline: str = Field(description="Deadline exactly as stated in the result, else empty string")
    eligibility: str = Field(description="Who can apply or join, as stated, else empty string")
    address: str = Field(description="Street address as stated in the result, else empty string")
    neighborhood: str = Field(description="Neighborhood or area as stated, else empty string")
    website: str = Field(description="The organization's own website if given, else empty string")
    phone: str = Field(description="Phone number as stated, else empty string")
    source_url: str = Field(description="URL of the search result this came from, copied exactly")


class Listings(BaseModel):
    listings: list[Listing]


class GeoItem(BaseModel):
    id: str
    address: str
    city: str


class GeoReq(BaseModel):
    items: list[GeoItem]


class HookReview(BaseModel):
    score: int = Field(description="0-100")
    verdict: str = Field(description="One sentence")
    rewrites: list[str] = Field(description="Three stronger versions of the hook, each under 14 words")


# ---------- helpers ----------

def search(query: str, *, news: bool = False, n: int = 6) -> list[dict]:
    kwargs: dict = {"query": query[:380], "search_depth": "advanced", "max_results": n}
    if news:
        kwargs |= {"topic": "news", "time_range": "week"}
    else:
        kwargs |= {"time_range": "month"}
    results = web().search(**kwargs).get("results", [])
    return [{"title": r.get("title", ""), "url": r.get("url", ""), "content": (r.get("content") or "")[:900]} for r in results]


def has_claude() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def snippet(text: str, limit: int = 240, title: str = "") -> str:
    text = re.sub(r"[#*_`>|]+", " ", text or "")
    text = " ".join(text.split())
    if title and text.lower().startswith(" ".join(title.split()).lower()):
        text = text[len(" ".join(title.split())):].lstrip(" -:—|")
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(".,;:") + "…"


def need_claude():
    if not has_claude():
        raise HTTPException(503, "This needs Claude. Add ANTHROPIC_API_KEY to .env and restart the server.")


def render(results: list[dict]) -> str:
    return "\n\n".join(f"[{i + 1}] {r['title']}\nURL: {r['url']}\n{r['content']}" for i, r in enumerate(results))


def ask(system: str, prompt: str, shape: type[BaseModel], effort: str = "low") -> BaseModel:
    resp = claude().beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=shape,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise HTTPException(502, "Claude could not answer that request. Try different wording.")
    return resp.parsed_output


def only_known(urls: list[str], results: list[dict]) -> list[Source]:
    known = {r["url"]: r["title"] for r in results}
    return [Source(title=known[u], url=u) for u in dict.fromkeys(urls) if u in known]


def who(c: Creator) -> str:
    return (f"a {c.platform} creator in {c.niche} with {c.followers:,} followers, "
            f"{c.engagement}% engagement, posting {', '.join(c.types) or 'short videos'}")


SYSTEM = (
    "You help small social media creators (1k-15k followers) grow. Today is {today}. "
    "Use only the numbered web results you are given for facts; never invent news, numbers or brands. "
    "Copy URLs exactly from the results. Write plainly, no hype, no emoji."
)


def sys() -> str:
    return SYSTEM.format(today=time.strftime("%Y-%m-%d"))


def queries(r: ConnectReq) -> list[str]:
    city, year = r.city.strip(), time.strftime("%Y")
    comm = " ".join(r.communities[:2])
    cat = r.category.strip() or r.business.strip() or "small business"
    q = {
        "grant": [f"{comm} small business grants {city} {year}", f"{city} small business grant program applications open {year}",
                  f"{comm} owned business grant {year} apply" if comm else f"{cat} small business grant {year}"],
        "consultant": [f"{city} small business development center free business consulting",
                       f"{comm} business consultant {city}" if comm else f"{cat} business consultant {city}",
                       f"{city} SCORE mentors minority business development center"],
        "community": [f"{comm} chamber of commerce {city}", f"{comm} business owners network {city}",
                      f"{comm} entrepreneurs meetup events {city}"],
        "business": [f"{comm} owned {cat} {city}", f"best {cat} {city} local small business"],
    }[r.kind]
    if r.query.strip():
        q.insert(0, f"{r.query.strip()} {city}")
    return [" ".join(x.split()) for x in q]


def multi_search(qs: list[str]) -> list[dict]:
    with ThreadPoolExecutor(4) as pool:
        batches = list(pool.map(lambda q: search(q, n=6), qs))
    seen, out = set(), []
    for b in batches:
        for item in b:
            if item["url"] not in seen:
                seen.add(item["url"])
                out.append(item)
    return out


GUIDE = {
    "grant": "grants, pitch competitions or funding programs a small business can apply to",
    "consultant": "consultants, advisors, mentors or support centers that help small businesses (SBDC, SCORE, accelerators, coaches)",
    "community": "communities, chambers, associations, networks or recurring events for business owners",
    "business": "local businesses the owner could partner with, sell to or collaborate with",
}

_geo_lock, _geo_cache, _geo_last = threading.Lock(), {}, [0.0]


def geocode_one(text: str):
    if text in _geo_cache:
        return _geo_cache[text]
    with _geo_lock:  # Nominatim's policy allows one request per second
        wait = 1.05 - (time.time() - _geo_last[0])
        if wait > 0:
            time.sleep(wait)
        url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode({"q": text, "format": "json", "limit": 1})
        req = urllib.request.Request(url, headers={"User-Agent": "Gradus/0.1 (small business app)"})
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                hits = json.load(resp)
        except Exception:
            hits = []
        _geo_last[0] = time.time()
    point = {"lat": float(hits[0]["lat"]), "lon": float(hits[0]["lon"])} if hits else None
    _geo_cache[text] = point
    return point


# ---------- routes ----------

@app.get("/api/status")
def status():
    missing = [k for k in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
    # Live search needs only Tavily; Claude adds summaries, ideas and hook rewrites on top.
    return {"live": bool(os.getenv("TAVILY_API_KEY")), "claude": has_claude(), "missing": missing,
            "model": MODEL if has_claude() else ""}


@app.post("/api/trends")
def trends(c: Creator):
    results = search(f"{c.niche} news this week", news=True, n=8)
    if not results:
        return {"trends": []}
    if not has_claude():
        return {"trends": [{"title": r["title"], "summary": snippet(r["content"], title=r["title"]), "angle": "", "source_url": r["url"]}
                           for r in results[:4]]}
    out: Trends = ask(sys(), f"Creator: {who(c)}.\n\nWeb results:\n{render(results)}\n\n"
                      "Pick the 4 results most useful as video material for this creator.", Trends)
    urls = {r["url"] for r in results}
    return {"trends": [t.model_dump() for t in out.trends if t.source_url in urls][:4]}


@app.post("/api/idea")
def idea(r: IdeaReq):
    need_claude()
    topic = r.topic.strip() or r.niche
    results = search(f"{topic} {r.niche} latest", news=True, n=5) + search(f"{topic} {r.platform} viral video ideas", n=3)
    out: Idea = ask(sys(), f"Creator: {who(r)}.\nTopic: {topic}. Format: {r.format}.\n\n"
                    f"Web results:\n{render(results)}\n\n"
                    "Write one video idea in this format, built on something specific and current from the results. "
                    "The outline has exactly three beats.", Idea, effort="medium")
    data = out.model_dump(exclude={"source_urls"})
    data["sources"] = [s.model_dump() for s in only_known(out.source_urls, results)]
    return data


@app.post("/api/brands")
def brands(c: Creator):
    results = search(f"{c.niche} brands micro influencer creator program ambassador", n=8)
    if not has_claude():
        return {"brands": [{"name": r["title"], "what": snippet(r["content"], title=r["title"]), "why_fit": "", "pitch": "",
                            "source_url": r["url"]} for r in results[:5]]}
    out: Brands = ask(sys(), f"Creator: {who(c)}.\n\nWeb results:\n{render(results)}\n\n"
                      "List up to 5 real brands named in the results that work with small creators in this niche. "
                      "Skip agencies, platforms and listicles that name no brand.", Brands)
    urls = {r["url"] for r in results}
    return {"brands": [b.model_dump() for b in out.brands if b.source_url in urls][:5]}


@app.post("/api/connect")
def connect(r: ConnectReq):
    results = multi_search(queries(r))
    if not results:
        return {"listings": [], "queries": queries(r)}
    if not has_claude():
        blank = dict(amount="", deadline="", eligibility="", address="", neighborhood="", website="", phone="")
        return {"listings": [{"name": x["title"], "summary": snippet(x["content"], 320, x["title"]), **blank, "source_url": x["url"]}
                             for x in results[:8]], "queries": queries(r)}
    who_line = (f"Business: {r.business or 'a small business'}"
                + (f", part of these communities: {', '.join(r.communities)}" if r.communities else "")
                + f". City: {r.city}.")
    out: Listings = ask(sys(), f"{who_line}\n\nWeb results:\n{render(results)}\n\n"
                        f"From these results, list up to 8 real {GUIDE[r.kind]} relevant to this business and city. "
                        "One entry per organization or program, named specifically; skip listicles, directories and "
                        "results with no specific name. Prefer ones in or near the city; national programs open to this "
                        "business are fine. Fill each field only from the result text, else leave it empty.", Listings)
    urls = {x["url"] for x in results}
    return {"listings": [x.model_dump() for x in out.listings if x.source_url in urls][:8], "queries": queries(r)}


@app.post("/api/geocode")
def geocode(g: GeoReq):
    out = {}
    for it in g.items[:12]:
        if it.address.strip():
            point = geocode_one(f"{it.address}, {it.city}" if it.city.split(",")[0].lower() not in it.address.lower() else it.address)
            if point:
                out[it.id] = point
    center = geocode_one(g.items[0].city) if g.items else None
    return {"points": out, "center": center}


@app.post("/api/hook")
def hook(h: HookReq):
    need_claude()
    out: HookReview = ask(
        "You coach short-form video creators on the first line of their videos. Be direct and specific.",
        f"Niche: {h.niche}\nHook: {h.hook}\n\nScore it for stopping the scroll in the first two seconds, "
        "give a one-sentence verdict, and write three stronger rewrites that keep the same promise.",
        HookReview,
    )
    return out.model_dump()


@app.exception_handler(anthropic.APIError)
async def claude_error(_, exc: anthropic.APIError):
    from fastapi.responses import JSONResponse
    msg = "Claude rejected ANTHROPIC_API_KEY." if isinstance(exc, anthropic.AuthenticationError) else f"Claude error: {exc.__class__.__name__}"
    return JSONResponse({"detail": msg}, status_code=502)


@app.exception_handler(tavily.errors.InvalidAPIKeyError)
@app.exception_handler(tavily.errors.MissingAPIKeyError)
@app.exception_handler(tavily.errors.UsageLimitExceededError)
async def tavily_error(_, exc: Exception):
    from fastapi.responses import JSONResponse
    return JSONResponse({"detail": f"Tavily: {exc.__class__.__name__}. Check TAVILY_API_KEY."}, status_code=502)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
