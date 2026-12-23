import asyncio
import re
from urllib import robotparser
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import numpy as np
from lxml import html as lh

from .config import settings
from .extractor import InsufficientContent, extract
from .renderer import render
from .fetcher import UA, FetchError, fetch
from .indexer import add_pages, get_embeddings

JUNK_EXT = re.compile(
    r"\.(png|jpe?g|gif|svg|webp|ico|css|js|zip|gz|mp4|mp3|pdf|xml|json|exe|txt|md)$", re.I
)
JUNK_WORDS = re.compile(
    r"/(login|signin|signup|register|cart|checkout|account|search|privacy|terms|cookies?|logout)\b", re.I
)
NAMESPACE = re.compile(r"/[A-Za-z_]+:")  # wiki-style Special:, Talk:, File:
_robots: dict = {}


def normalize(url: str) -> str:
    p = urlparse(url)
    q = [(k, v) for k, v in parse_qsl(p.query) if not k.startswith("utm_")]
    return urlunparse((p.scheme, p.netloc.lower(), p.path or "/", "", urlencode(q), ""))


def scope_prefix(url: str) -> str:
    return (urlparse(url).path or "/").rsplit("/", 1)[0] + "/"


def in_scope(url: str, host: str, prefix: str) -> bool:
    p = urlparse(url)
    return (p.scheme in ("http", "https") and p.netloc.lower() == host
            and p.path.startswith(prefix) and not JUNK_EXT.search(p.path)
            and not JUNK_WORDS.search(p.path) and not NAMESPACE.search(p.path))


def extract_links(raw: bytes, base: str) -> dict:
    """url -> (anchor text, score). Read from raw HTML, because trafilatura drops sidebars."""
    try:
        tree = lh.fromstring(raw)
    except Exception:
        return {}
    out = {}
    for a in tree.iter("a"):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        url = normalize(urljoin(base, href))
        tags = {x.tag for x in a.iterancestors() if isinstance(x.tag, str)}
        score = 2 if tags & {"main", "article"} else -2 if "footer" in tags else 0
        text = " ".join(a.text_content().split())[:100]
        old = out.get(url)
        if not old or score > old[1]:
            out[url] = (text or (old[0] if old else ""), score)
    return out


async def allowed(url: str) -> bool:
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = robotparser.RobotFileParser()
        try:
            _, _, body = await fetch(base + "/robots.txt")
            rp.parse(body.decode("utf-8", "replace").splitlines())
        except Exception:
            rp = None  # no readable robots.txt: allow
        _robots[base] = rp
    rp = _robots[base]
    return rp is None or rp.can_fetch(UA, url)


async def read_page(url: str, robots: bool = True):
    if robots and not await allowed(url):
        raise FetchError("Blocked by robots.txt.")
    final, ctype, raw = await fetch(url)      # SSRF checks run inside fetch
    try:
        doc = extract(final, ctype, raw)
    except InsufficientContent:
        if "html" not in ctype or settings.render_timeout <= 0:
            raise
        doc, raw = await render(final, ctype, raw)
    links = extract_links(raw, final) if "html" in ctype else {}
    return doc, links


async def try_read(url: str):
    try:
        return await read_page(url)
    except (FetchError, ValueError):
        return None


async def start_page(start: str) -> dict:
    """Reads only the pasted page. Every in-scope link becomes a lazy-expansion candidate."""
    doc, links = await read_page(start, robots=False)   # errors here reach the user
    final = doc.metadata["source"]
    host, prefix, me = urlparse(final).netloc.lower(), scope_prefix(final), normalize(final)
    cands = {u: v for u, v in links.items() if u != me and in_scope(u, host, prefix)}
    return {"docs": [doc], "url": final, "host": host, "prefix": prefix,
            "visited": {me}, "candidates": cands}


_STOP = {"what", "does", "this", "that", "with", "from", "about", "define", "explain",
         "tell", "work", "works", "mean", "means", "which", "when", "where", "how", "who"}

MAX_EMBED = 150


def _rank(s, query: str, n: int) -> list:
    urls = list(s.candidates)
    texts = [f"{s.candidates[u][0]} " + re.sub(r"[/_\-.]", " ", urlparse(u).path) for u in urls]
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 3 and w not in _STOP]
    kw = [sum(1 for w in words if w in t.lower()) for t in texts]

    # cheap pre-filter: keyword matches first, then higher-scored links; embed only the best few
    order = sorted(range(len(urls)), key=lambda i: (-kw[i], -s.candidates[urls[i]][1]))[:MAX_EMBED]

    emb = get_embeddings()
    q = np.array(emb.embed_query(query))
    d = np.array(emb.embed_documents([texts[i] for i in order]))
    sims = d @ q / (np.linalg.norm(d, axis=1) * np.linalg.norm(q) + 1e-9)
    for j, i in enumerate(order):
        sims[j] += min(0.25 * kw[i], 0.5)   # a literal keyword match beats fuzzy similarity
    return [urls[order[j]] for j in np.argsort(-sims)[:n]]


def _rank_parts(s, queries: list[str], remaining: int) -> list:
    """Share one round across queries, skipping links already picked by another part."""
    quota = max(1, settings.expand_pages // len(queries))
    limit = min(remaining, quota * len(queries), len(s.candidates))
    rankings = [iter(_rank(s, query, limit)) for query in queries]
    picks, seen = [], set()
    for _ in range(quota):
        for ranking in rankings:
            url = next((u for u in ranking if u not in seen), None)
            if url:
                picks.append(url)
                seen.add(url)
            if len(picks) == limit:
                return picks
    return picks


async def expand(s, query: str | list[str]) -> list:
    """Fetch one shared batch of linked pages and index the successful reads."""
    remaining = settings.max_session_pages - len(s.visited)
    n = min(settings.expand_pages, remaining)
    if n <= 0 or not s.candidates or not query:
        return []
    if isinstance(query, str):
        picks = await asyncio.to_thread(_rank, s, query, n)
    else:
        picks = await asyncio.to_thread(_rank_parts, s, query, remaining)
    results = await asyncio.gather(*(try_read(u) for u in picks))
    docs = []
    for u, res in zip(picks, results):
        s.visited.add(u)
        s.candidates.pop(u, None)
        if res:
            docs.append(res[0])
            for mu, mv in res[1].items():
                if in_scope(mu, s.host, s.prefix) and mu not in s.visited:
                    s.candidates.setdefault(mu, mv)
    if docs:
        await asyncio.to_thread(add_pages, s.store, docs)
    return docs
