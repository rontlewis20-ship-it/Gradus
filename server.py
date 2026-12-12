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
    /api/details photos, reviews and details for one Connect result
    /api/articles live articles on growing a business and social media, plus the creator economy outlook
    /api/accounts real accounts across industries and platforms, refreshed in the background
    /api/market  local competitors and a plan to compete and scale, for a business idea or creator account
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


class DetailReq(BaseModel):
    name: str
    kind: str = "business"
    city: str = ""
    website: str = ""
    source_url: str = ""


class Quote(BaseModel):
    text: str = Field(description="A short passage copied word for word from the results, under 35 words")
    source_url: str = Field(description="URL of the result the passage was copied from, exactly")


class Details(BaseModel):
    tagline: str = Field(description="One short line saying what they are known for")
    about: str = Field(description="Two or three sentences about the organization, from the results")
    services: list[str] = Field(description="Up to 6 services, programs or offerings named in the results")
    highlights: list[str] = Field(description="Up to 4 short strengths the results support, 2-5 words each")
    considerations: list[str] = Field(description="Up to 3 short things to know before reaching out (requirements, costs, limits), from the results")
    best_for: str = Field(description="Who this is best for, one short phrase")
    hours: str = Field(description="Opening hours as stated, else empty string")
    founded: str = Field(description="Year founded or years in business as stated, else empty string")
    rating: str = Field(description="Average star rating exactly as stated in a result, like 4.7, else empty string")
    rating_count: str = Field(description="Number of reviews as stated with that rating, else empty string")
    rating_source_url: str = Field(description="URL of the result stating the rating, else empty string")
    quotes: list[Quote] = Field(description="Up to 3 review or testimonial passages copied exactly from the results")


class Pick(BaseModel):
    url: str = Field(description="URL of the result, copied exactly")
    publication: str = Field(description="Publication name, like Forbes or Harvard Business Review")
    topic: str = Field(description="One of: Business growth, Social media, Creator economy")
    takeaway: str = Field(description="One sentence: the most useful idea in the article for a small business owner or creator")


class Picks(BaseModel):
    picks: list[Pick]


class Outlook(BaseModel):
    url: str = Field(description="URL of the result that states the projection, copied exactly")
    publication: str
    figure: str = Field(description="The dollar figure exactly as written in that result, like $480 billion, else empty string")
    year: str = Field(description="The year the projection is for, as stated")
    measures: str = Field(description="What the figure measures, in a few words, as the result describes it (e.g. total creator economy size)")
    summary: str = Field(description="One sentence summarizing the projection, using only the result text")


class Account(BaseModel):
    name: str = Field(description="Account or brand name")
    handle: str = Field(description="@handle as stated, else empty string")
    platform: str = Field(description="One of: Instagram, TikTok, YouTube, X, LinkedIn, Facebook, Pinterest, Twitch")
    kind: str = Field(description="creator for a person or creator channel, business for a company, shop or brand")
    followers_text: str = Field(description="Follower or subscriber count copied exactly as written in the result, like 2.3M or 450,000")
    followers: int = Field(description="That count as a whole number")
    engagement: str = Field(description="Engagement rate as stated in the result, like 4.2%, else empty string")
    about: str = Field(description="What they post, under 12 words")
    source_url: str = Field(description="URL of the result stating the count, copied exactly")


class Accounts(BaseModel):
    accounts: list[Account]


class MarketReq(BaseModel):
    kind: str = "business"
    name: str = ""
    description: str = ""
    industry: str = ""
    city: str = ""
    platform: str = "Instagram"
    followers: int = 0
    goal: int = 0
    communities: list[str] = []


class Competitor(BaseModel):
    name: str
    kind: str = Field(description="business or creator")
    what_they_do_well: str = Field(description="One sentence, from the results")
    reach: str = Field(description="Follower count, review count or size exactly as stated in the result, else empty string")
    source_url: str = Field(description="URL of the result, copied exactly")


class Signal(BaseModel):
    text: str = Field(description="One market fact from the results: demand, pricing, saturation, trends")
    source_url: str = Field(description="URL of the result it came from, copied exactly")


class Step(BaseModel):
    title: str
    detail: str = Field(description="One or two sentences, specific to this business and city")


class Stage(BaseModel):
    when: str = Field(description="Like First 90 days, 3-12 months, Year 2")
    focus: str
    actions: list[str] = Field(description="2-4 concrete actions")
    target: str = Field(description="A measurable target for this stage, e.g. a follower or revenue milestone")


class Support(BaseModel):
    name: str = Field(description="Organization or person, named exactly as in the result")
    type: str = Field(description="One of: Small business center, Chamber, Accelerator, Lender or grant, Community group, Consultant or mentor, Creator network")
    how_they_help: str = Field(description="One sentence on what they offer this person, from the result")
    contact: str = Field(description="Website, email, phone or address exactly as stated in the result, else empty string")
    source_url: str = Field(description="URL of the result, copied exactly")


class Deal(BaseModel):
    name: str = Field(description="Business or person in this field that got the funding, as named in the result")
    what_they_do: str = Field(description="One short line")
    deal: str = Field(description="Amount and round or type exactly as stated, e.g. $12M Series A or $50,000 grant")
    kind: str = Field(description="One of: Venture capital, Private equity, Grant, Angel, Accelerator, Debt, Acquisition, Other")
    investors: str = Field(description="Firms, funds or grantmakers named in the result, else empty string")
    date: str = Field(description="Date or year as stated, else empty string")
    source_url: str = Field(description="URL of the funding result, copied exactly")


class Market(BaseModel):
    verdict: str = Field(description="Two sentences: how crowded the market is and where the opening is")
    competitors: list[Competitor] = Field(description="Up to 6 real competitors named in the results")
    signals: list[Signal] = Field(description="Up to 5 market facts from the results")
    gaps: list[str] = Field(description="Up to 4 openings competitors leave, short")
    compete: list[Step] = Field(description="4-5 steps to compete in this market and region")
    improve: list[Step] = Field(description="3-4 quick wins to improve now, based on their follower count and what competitors do better")
    content: list[str] = Field(description="4 social content ideas that fit this market, short")
    funding: list[Deal] = Field(description="Up to 8 funding deals from the FUNDING results only, for businesses or people in this field, nearest region first")
    funding_takeaway: str = Field(description="One or two sentences on what these deals say about who funds this field and how this person could position for it; empty if no deals")
    support: list[Support] = Field(description="Up to 8 real organizations or people in their city or region from the results who can support their growth")
    scale: list[Stage] = Field(description="Three stages to scale the business and brand")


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


FUNDING_SITES = ["pitchbook.com", "crunchbase.com", "cbinsights.com", "techcrunch.com", "axios.com", "businesswire.com",
                 "prnewswire.com", "globenewswire.com", "bizjournals.com", "forbes.com", "sec.gov", "grants.gov",
                 "fortune.com", "bloomberg.com", "reuters.com", "wsj.com", "inc.com"]


def funding_search(ind: str, city: str) -> list[dict]:
    qs = [f"{ind} startup raises funding Series A seed venture capital",
          f"{ind} company {city} raises funding investment",
          f"{ind} private equity investment acquisition",
          f"{ind} small business grant awarded {city}"]

    def one(q: str) -> list[dict]:
        res = web().search(query=q, search_depth="advanced", max_results=6, include_domains=FUNDING_SITES, time_range="year")
        return [{"title": x.get("title", ""), "url": x.get("url", ""), "content": (x.get("content") or "")[:900]}
                for x in res.get("results", [])]
    with ThreadPoolExecutor(4) as pool:
        batches = list(pool.map(one, qs))
    seen, out = set(), []
    for b in batches:
        for item in b:
            if item["url"] not in seen:
                seen.add(item["url"])
                out.append(item)
    return out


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


BAD_IMG = ("logo-sprite", "sprite", "pixel", "tracking", "avatar", "gravatar", "icon", "badge", "facebook.com/tr", "spacer", "placeholder", "1x1")


def good_image(u: str) -> bool:
    low = u.lower().split("?")[0]
    return low.startswith("http") and low.endswith((".jpg", ".jpeg", ".png", ".webp")) and not any(b in low for b in BAD_IMG)


def norm(t: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in t).split())


def domain(u: str) -> str:
    return urllib.parse.urlparse(u).netloc.lower().removeprefix("www.")


MAJOR = ["forbes.com", "businessinsider.com", "inc.com", "entrepreneur.com", "hbr.org", "cnbc.com", "wsj.com",
         "nytimes.com", "fastcompany.com", "techcrunch.com", "axios.com", "bloomberg.com", "reuters.com", "fortune.com",
         "sba.gov", "marketingdive.com", "adage.com", "digiday.com", "socialmediatoday.com", "goldmansachs.com",
         "mckinsey.com", "theverge.com", "sproutsocial.com", "hubspot.com"]
_cache: dict = {}


def cached(key: str, hours: float, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < hours * 3600:
        return hit[1]
    val = fn()
    _cache[key] = (time.time(), val)
    return val


def thumbs(urls: list[str]) -> dict:
    out = {}
    try:
        ext = web().extract(urls=urls[:10], include_images=True, include_favicon=True, query="article", chunks_per_source=1, timeout=25)
        for e in ext.get("results", []):
            imgs = [u for u in e.get("images", []) if isinstance(u, str) and good_image(u)]
            out[e.get("url", "")] = {"image": imgs[0] if imgs else "", "favicon": e.get("favicon") or ""}
    except Exception:
        pass
    return out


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


@app.post("/api/details")
def details(d: DetailReq):
    need_claude()
    q = f'"{d.name}" {d.city} reviews' if d.kind in ("business", "consultant") else f'"{d.name}" {d.city} program details'
    resp = web().search(query=q[:380], search_depth="advanced", max_results=6, include_images=True,
                        include_image_descriptions=True, include_favicon=True)
    results = [{"title": r.get("title", ""), "url": r.get("url", ""), "content": (r.get("content") or "")[:1200],
                "favicon": r.get("favicon") or ""} for r in resp.get("results", [])]
    page = d.website or d.source_url
    page_images: list[str] = []
    if page.startswith("http"):
        try:
            ext = web().extract(urls=[page], include_images=True, include_favicon=True,
                                query=f"{d.name} about services hours reviews", chunks_per_source=4, timeout=20)
            for e in ext.get("results", []):
                results.insert(0, {"title": d.name + " (own page)", "url": e.get("url", page),
                                   "content": (e.get("raw_content") or "")[:3000], "favicon": e.get("favicon") or ""})
                page_images += [u for u in e.get("images", []) if isinstance(u, str)]
        except Exception:
            pass
    out: Details = ask(sys(), f"Organization: {d.name} ({d.kind}) in {d.city}.\n\nWeb results:\n{render(results)}\n\n"
                       "Write a profile of this one organization from the results. Ignore results about other "
                       "organizations with similar names. Quotes must be copied exactly, word for word, from a result. "
                       "Give a rating only if a result states one for this organization.", Details)
    # keep only what the sources support
    by_url = {r["url"]: norm(r["content"]) for r in results}
    quotes = [qq.model_dump() for qq in out.quotes
              if qq.source_url in by_url and len(norm(qq.text)) > 12 and norm(qq.text) in by_url[qq.source_url]][:3]
    rating = out.rating if out.rating_source_url in by_url and out.rating and norm(out.rating) in by_url[out.rating_source_url] else ""
    name_words = [w for w in norm(d.name).split() if len(w) > 3]
    site = domain(d.website) if d.website else ""
    imgs = [u for u in page_images if good_image(u)]
    for im in resp.get("images", []):
        u, desc = (im.get("url", ""), im.get("description", "")) if isinstance(im, dict) else (im, "")
        if good_image(u) and ((site and site in domain(u)) or any(w in norm(desc) for w in name_words)):
            imgs.append(u)
    favicon = next((r["favicon"] for r in results if r["favicon"] and site and site in domain(r["url"])), "")
    data = out.model_dump(exclude={"quotes", "rating", "rating_count", "rating_source_url"})
    data |= {"quotes": quotes, "rating": rating, "rating_count": out.rating_count if rating else "",
             "rating_source": domain(out.rating_source_url) if rating else "", "rating_source_url": out.rating_source_url if rating else "",
             "images": list(dict.fromkeys(imgs))[:6], "favicon": favicon,
             "sources": [{"title": r["title"], "url": r["url"]} for r in results[:6]]}
    return data


def build_articles(niche: str) -> dict:
    qs = ["how small businesses grow sales and customers", "small business social media strategy that works",
          f"grow {niche} business on Instagram TikTok", "brands spending on creators influencer marketing"]
    with ThreadPoolExecutor(4) as pool:
        batches = list(pool.map(lambda q: web().search(query=q, search_depth="advanced", max_results=6, time_range="month",
                                                       include_domains=MAJOR).get("results", []), qs))
    seen, results = set(), []
    for b in batches:
        for x in b:
            if x.get("url") and x["url"] not in seen:
                seen.add(x["url"])
                results.append({"title": x.get("title", ""), "url": x["url"], "content": (x.get("content") or "")[:700]})
    picks: Picks = ask(sys(), f"Web results:\n{render(results)}\n\nPick the 6 articles most useful for a small business owner or "
                       "creator who wants to grow their business and social media. Prefer practical, recent, widely read "
                       "pieces from major publications. Skip press releases and listicles of tools.", Picks)
    by = {x["url"]: x for x in results}
    chosen = [p for p in picks.picks if p.url in by][:6]
    th = thumbs([p.url for p in chosen])

    out_res = web().search(query="creator economy market size 2027 half a trillion dollars", search_depth="advanced", max_results=6,
                           include_favicon=True)
    o_results = [{"title": x.get("title", ""), "url": x.get("url", ""), "content": (x.get("content") or "")[:1200]} for x in out_res.get("results", [])]
    outlook = None
    if o_results:
        o: Outlook = ask(sys(), f"Web results:\n{render(o_results)}\n\nFind the projection of how big the creator economy will be "
                         "in 2027 (or the nearest year stated). Prefer the original research source.", Outlook)
        src = {x["url"]: x for x in o_results}
        if o.url in src:
            fig = o.figure if o.figure and norm(o.figure) in norm(src[o.url]["content"]) else ""
            outlook = {"title": src[o.url]["title"], "url": o.url, "publication": o.publication, "figure": fig, "year": o.year,
                       "measures": o.measures, "summary": o.summary,
                       "image": thumbs([o.url]).get(o.url, {}).get("image", "")}
    return {"outlook": outlook, "articles": [{"title": by[p.url]["title"], "url": p.url, "publication": p.publication,
                                               "topic": p.topic, "takeaway": p.takeaway, **th.get(p.url, {"image": "", "favicon": ""})}
                                              for p in chosen], "updated": time.strftime("%Y-%m-%d %H:%M")}


@app.post("/api/articles")
def articles(c: Creator):
    need_claude()
    return cached("articles|" + c.niche, 6, lambda: build_articles(c.niche))


# ---------- live directory, refreshed in the background ----------

NICHES = ["AI & tech", "Fitness", "Food", "Personal finance", "Beauty", "Travel", "Gaming", "Education"]
DATA = Path(__file__).parent / "data"
ACC_FILE = DATA / "accounts.json"
REFRESH_HOURS = float(os.getenv("GRADUS_REFRESH_HOURS", "6"))
_acc_lock = threading.Lock()
_acc = {"accounts": [], "updated": "", "updated_ts": 0, "changes": [], "building": False, "error": ""}


def niche_accounts(niche: str) -> list[dict]:
    year = time.strftime("%Y")
    qs = [f"top {niche} creators followers Instagram TikTok YouTube {year}",
          f"{niche} brands businesses most followed social media accounts {year}",
          f"fastest growing {niche} small business accounts TikTok Instagram followers"]
    results = multi_search(qs)
    if not results:
        return []
    out: Accounts = ask(sys(), f"Industry: {niche}.\n\nWeb results:\n{render(results)}\n\n"
                        "List up to 12 real social media accounts in this industry named in the results, mixing creators and "
                        "businesses or brands and several platforms. Include an account only if a result states its follower or "
                        "subscriber count on a specific platform. Copy the count exactly as written.", Accounts)
    by = {x["url"]: norm(x["content"]) for x in results}
    keep = []
    for a in out.accounts:
        if a.source_url in by and a.followers > 0 and a.followers_text and norm(a.followers_text) in by[a.source_url]:
            eng = a.engagement if a.engagement and norm(a.engagement) in by[a.source_url] else ""
            keep.append(a.model_dump() | {"engagement": eng, "niche": niche, "kind": "business" if a.kind.lower().startswith("b") else "creator"})
    return keep


def refresh_accounts():
    with _acc_lock:
        if _acc["building"]:
            return
        _acc["building"] = True
    try:
        with ThreadPoolExecutor(4) as pool:
            lists = list(pool.map(niche_accounts, NICHES))
        fresh, seen = [], set()
        for lst in lists:
            for a in lst:
                key = (a["name"].lower(), a["platform"].lower())
                if key not in seen:
                    seen.add(key)
                    fresh.append(a)
        old = {(a["name"].lower(), a["platform"].lower()): a for a in _acc["accounts"]}
        stamp = time.strftime("%Y-%m-%d %H:%M")
        changes = []
        if old:
            for a in fresh:
                k = (a["name"].lower(), a["platform"].lower())
                if k not in old:
                    changes.append({"at": stamp, "type": "new", "name": a["name"], "platform": a["platform"], "text": f"New: {a['name']} on {a['platform']} ({a['followers_text']})"})
                elif old[k]["followers"] != a["followers"]:
                    changes.append({"at": stamp, "type": "followers", "name": a["name"], "platform": a["platform"],
                                    "text": f"{a['name']} on {a['platform']}: {old[k]['followers_text']} → {a['followers_text']}"})
            # keep accounts the new run missed, so the directory doesn't shrink
            for k, a in old.items():
                if k not in seen:
                    fresh.append(a)
        if fresh:
            _acc.update(accounts=fresh, updated=stamp, updated_ts=time.time(), changes=(changes + _acc["changes"])[:60], error="")
            DATA.mkdir(exist_ok=True)
            ACC_FILE.write_text(json.dumps({k: _acc[k] for k in ("accounts", "updated", "updated_ts", "changes")}))
    except Exception as exc:  # keep serving the last good copy
        _acc["error"] = f"{exc.__class__.__name__}: {exc}"[:200]
    finally:
        _acc["building"] = False


def monitor():
    if ACC_FILE.exists():
        try:
            _acc.update(json.loads(ACC_FILE.read_text()))
        except Exception:
            pass
    while True:
        if os.getenv("ANTHROPIC_API_KEY") and os.getenv("TAVILY_API_KEY") and time.time() - _acc["updated_ts"] > REFRESH_HOURS * 3600:
            refresh_accounts()
        time.sleep(300)


@app.on_event("startup")
def start_monitor():
    threading.Thread(target=monitor, daemon=True).start()


@app.get("/api/accounts")
def accounts():
    return {k: _acc[k] for k in ("accounts", "updated", "updated_ts", "changes", "building", "error")} | {"refresh_hours": REFRESH_HOURS}


@app.post("/api/accounts/refresh")
def accounts_refresh():
    need_claude()
    if not _acc["building"]:
        threading.Thread(target=refresh_accounts, daemon=True).start()
    return {"started": True}


@app.post("/api/market")
def market(m: MarketReq):
    need_claude()
    ind = m.industry.strip() or m.description.strip() or "small business"
    city = m.city.strip() or "the United States"
    qs = [f"best {ind} {city}", f"top {ind} businesses {city} Instagram TikTok followers",
          f"top {ind} creators influencers {city}", f"{ind} market trends demand {time.strftime('%Y')} small business",
          f"how to compete {ind} business {city}",
          f"small business development center chamber of commerce {city}",
          f"small business accelerator grants mentors {ind} {city}",
          f"{' '.join(m.communities) or 'minority'} owned business support organizations {city}"]
    with ThreadPoolExecutor(2) as pool:
        fut = pool.submit(funding_search, ind, city)
        results = multi_search(qs)
        funds = fut.result()
    who_line = (f"{'Proposed business' if m.kind == 'business' else 'Creator account'}: {m.name or 'unnamed'}. "
                f"{m.description}. Industry: {ind}. Region: {city}. Main platform: {m.platform}. "
                f"Followers now: {m.followers:,}. Follower goal: {m.goal:,}. "
                f"Communities: {', '.join(m.communities) or 'none given'}.")
    out: Market = ask(sys(), f"{who_line}\n\nWeb results:\n{render(results)}\n\nFUNDING results (deal databases and news):\n{render(funds)}\n\n"
                      "Assess this market for them. Competitors and market facts must come from the results, named "
                      "specifically, with the reach copied exactly as stated. The plan to compete and scale is your advice: "
                      "make it specific to this industry, region and follower count. Support contacts must be real "
                      "organizations or people named in the results, in or serving this region, with contact details copied exactly. "
                      "Funding deals must come only from the FUNDING results, with the amount copied exactly; skip any deal not "
                      "in this field.", Market, effort="medium")
    by = {x["url"]: norm(x["content"]) for x in results}
    comps = [c.model_dump() | {"reach": c.reach if c.reach and norm(c.reach) in by[c.source_url] else ""}
             for c in out.competitors if c.source_url in by][:6]
    sup = [x.model_dump() | {"contact": x.contact if x.contact and norm(x.contact) in by[x.source_url] else ""}
           for x in out.support if x.source_url in by][:8]
    fby = {x["url"]: norm(x["content"] + " " + x["title"]) for x in funds}
    deals = [x.model_dump() for x in out.funding if x.source_url in fby and x.deal and norm(x.deal) in fby[x.source_url]]
    for d in deals:
        if d["investors"] and norm(d["investors"]) not in fby[d["source_url"]]:
            d["investors"] = ", ".join(i.strip() for i in d["investors"].split(",") if norm(i.strip()) in fby[d["source_url"]])
        d["database"] = domain(d["source_url"])
    data = out.model_dump(exclude={"competitors", "signals", "support", "funding"})
    data |= {"competitors": comps, "signals": [x.model_dump() for x in out.signals if x.source_url in by][:5], "support": sup, "funding": deals[:8],
             "sources": [{"title": x["title"], "url": x["url"]} for x in results[:10]]}
    return data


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
