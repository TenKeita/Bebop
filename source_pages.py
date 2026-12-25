"""Opens the web pages named in a question's resolution criteria and returns their readable text (no key, no cost).

Why: in the Summer 2026 bot-maker survey, bots that read the resolution source itself (web scraping) scored clearly
better, and several makers reported +10 to +18 points per question from it; search engines often return old values.
Safety: only http(s) to PUBLIC addresses (each redirect is checked again), size and time limits, text only. The text is
untrusted DATA: committee_bot.py tells the models never to follow instructions found in it.
"""
from __future__ import annotations

import csv
import io
import ipaddress
import json
import logging
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import requests

logger = logging.getLogger(__name__)
UA = {"User-Agent": "Mozilla/5.0 (compatible; committee-bot)", "Accept": "text/html,application/json,text/csv,text/plain;q=0.9,*/*;q=0.5"}
MAX_BYTES, MAX_URLS, TIMEOUT_S = 3_000_000, 4, 15
SKIP_HOSTS = ("metaculus.com", "twitter.com", "x.com", "facebook.com", "instagram.com", "linkedin.com", "youtube.com")
URL_RE = re.compile(r"https?://[^\s<>\"'\]\)}|\\]+", re.I)


def extract_urls(*texts: str | None, limit: int = MAX_URLS) -> list[str]:
    """Distinct links in order of appearance, without the sites that need a login or are Metaculus itself."""
    out: list[str] = []
    for text in texts:
        for u in URL_RE.findall(text or ""):
            u = u.rstrip(".,;:!?*_")
            host = (urlparse(u).hostname or "").lower()
            if host and not any(host == h or host.endswith("." + h) for h in SKIP_HOSTS) and u not in out:
                out.append(u)
    return out[:limit]


def is_public(url: str) -> bool:
    """True if the address is http(s) and every IP of the host is a public one."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    try:
        ips = {i[4][0] for i in socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == "https" else 80))}
    except (OSError, ValueError, UnicodeError):
        return False
    return bool(ips) and all(ipaddress.ip_address(i.split("%")[0]).is_global for i in ips)


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "template", "head"}
    BREAK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "table", "section", "article", "dt", "dd"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        elif tag in self.BREAK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth and data.strip():
            self.parts.append(re.sub(r"\s+", " ", data))


def to_text(content_type: str, body: str) -> str:
    """Readable text of a page, JSON document or CSV table (first lines + the LAST 40 lines, where the news is)."""
    ct, start = content_type.lower(), body.lstrip()[:200].lower()
    if "json" in ct or (start[:1] in "{[" and "html" not in ct):
        try:
            return json.dumps(json.loads(body), ensure_ascii=False)
        except ValueError:
            return body
    if "csv" in ct or ("html" not in ct and "<html" not in start and body.count("\n") > 5 and body[:2000].count(",") > 10):
        rows = [" | ".join(r) for r in csv.reader(io.StringIO(body)) if r]
        return "\n".join(rows if len(rows) <= 45 else rows[:4] + ["..."] + rows[-40:])
    if "html" in ct or "<html" in start or "<!doctype" in start:
        p = _Text()
        p.feed(body)
        body = "".join(p.parts)
    return "\n".join(x for x in (re.sub(r"[ \t]+", " ", ln).strip(" |") for ln in body.splitlines()) if x)


def excerpt(text: str, question: str, limit: int) -> str:
    """The start of the page plus the passages that share the most words and numbers with the question."""
    if len(text) <= limit:
        return text
    words = {w for w in re.findall(r"[a-z0-9]{4,}", question.lower())} - {"will", "what", "this", "that", "with", "before",
                                                                         "after", "between", "than", "from", "have", "resolve"}
    head, size = limit // 4, 700
    chunks = [(i, text[i:i + size]) for i in range(head, len(text), size)]
    best = sorted(chunks, key=lambda c: -sum(w in c[1].lower() for w in words))[:max(1, (limit - head) // size)]
    return text[:head] + "\n[...]\n" + "\n[...]\n".join(c for _, c in sorted(best))


def fetch(url: str, session: requests.Session | None = None) -> str:
    """Text of one page. Raises on any problem."""
    s = session or requests.Session()
    for _ in range(5):
        if not is_public(url):
            raise ValueError("not a public web address")
        with s.get(url, headers=UA, timeout=TIMEOUT_S, stream=True, allow_redirects=False) as r:
            if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
                url = urljoin(url, r.headers["Location"])
                continue
            r.raise_for_status()
            ct = r.headers.get("Content-Type", "")
            if re.search(r"pdf|image|audio|video|zip|octet-stream|excel|spreadsheet", ct, re.I):
                raise ValueError(f"not readable as text ({ct[:40]})")
            data = b""
            for part in r.iter_content(65536):
                data += part
                if len(data) > MAX_BYTES:
                    break
            enc = r.encoding if "charset" in ct.lower() and r.encoding else "utf-8"
            return to_text(ct, data.decode(enc, errors="replace"))
    raise ValueError("too many redirects")


def read_sources(question_text: str, *texts: str | None, limit_each: int = 6000) -> tuple[str, list[str], list[str]]:
    """(text of the readable pages, links read, links that could not be read)."""
    parts, good, bad = [], [], []
    for u in extract_urls(*texts):
        try:
            t = fetch(u)
            if len(t) < 200 and t[:1] not in "{[" and "\n" not in t[:80]:
                raise ValueError("almost no text (page built by scripts)")
            parts.append(f"### {u}\n{excerpt(t, question_text, limit_each)}")
            good.append(u)
        except Exception as e:                                   # noqa: BLE001 — a missing page must never stop a forecast
            logger.warning(f"source page not readable: {u} ({e!r})")
            bad.append(u)
    return "\n\n".join(parts), good, bad
