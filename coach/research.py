from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import unescape
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit

TOPICS = {
    "sleep": ("sleep", "bedtime", "insomnia"),
    "exercise recovery": ("recovery", "fatigue", "rest", "hrv"),
    "endurance exercise": ("training", "running", "cycling", "endurance", "workout"),
    "nutrition": ("nutrition", "food", "protein", "calorie", "diet", "carb"),
    "hydration": ("hydration", "water", "sweat", "electrolyte"),
}
MAX_BYTES = 512 * 1024


def web_available() -> bool:
    return bool(os.environ.get("COACH_SEARCH_URL") and os.environ.get("COACH_SEARCH_KEY"))


def public_url(url: str) -> tuple[str, list[str]]:
    p = urlsplit(url)
    if p.scheme != "https" or not p.hostname or p.username or p.password or p.port not in (None, 443):
        raise ValueError("Only public HTTPS destinations on port 443 are supported")
    if p.hostname.lower() in {"localhost", "metadata.google.internal"}:
        raise ValueError("Private destination")
    addresses = list(dict.fromkeys(info[4][0] for info in socket.getaddrinfo(p.hostname, 443, type=socket.SOCK_STREAM)))
    if not addresses or any(not ipaddress.ip_address(a).is_global for a in addresses):
        raise ValueError("Private or reserved destination")
    return urlunsplit(("https", p.netloc, p.path or "/", p.query, "")), addresses


class PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, hostname: str, address: str):
        super().__init__(hostname, timeout=8, context=ssl.create_default_context())
        self.address = address

    def connect(self):
        raw = socket.create_connection((self.address, 443), self.timeout)
        self.sock = self._context.wrap_socket(raw, server_hostname=self.host)


def fetch_public(url: str, headers: dict | None = None, *, redirects: int = 3) -> tuple[bytes, str, str]:
    for attempt in range(redirects + 1):
        url, addresses = public_url(url)
        p = urlsplit(url)
        connection = PinnedHTTPS(p.hostname, addresses[0])
        try:
            connection.request("GET", (p.path or "/") + ("?" + p.query if p.query else ""),
                               headers={"User-Agent": "CoachResearch/0.2", "Accept-Encoding": "identity", **(headers or {})})
            response = connection.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                if attempt == redirects:
                    raise ValueError("Too many redirects")
                url = urljoin(url, response.getheader("Location", ""))
                headers = None
                continue
            if response.status != 200:
                raise ValueError("Source unavailable")
            if response.getheader("Content-Encoding", "identity") != "identity":
                raise ValueError("Compressed response is not accepted")
            length = response.getheader("Content-Length")
            if length and int(length) > MAX_BYTES:
                raise ValueError("Source exceeds size limit")
            data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("Source exceeds size limit")
            return data, response.getheader("Content-Type", ""), url
        finally:
            connection.close()
    raise ValueError("Source unavailable")


def queries_for(message: str, depth: int) -> list[str]:
    lower = message.lower()
    topics = [topic for topic, terms in TOPICS.items() if any(re.search(r"\b" + re.escape(term) + r"\w*\b", lower) for term in terms)]
    topic = " ".join(topics[:2]) or "physical activity general wellness"
    suffixes = ["adult public health guidance", "systematic review limitations", "consensus evidence uncertainty"]
    return [topic + " " + suffix for suffix in suffixes[:max(1, min(3, depth))]]


def _clean(value, limit=1200) -> str:
    return unescape(re.sub(r"<[^>]*>", " ", str(value)))[:limit].strip()


def _search(query: str) -> list[dict]:
    base = os.environ["COACH_SEARCH_URL"]
    url = base + ("&" if "?" in base else "?") + urlencode({"q": query, "count": 4})
    body, content_type, _ = fetch_public(url, {"Accept": "application/json", "X-Subscription-Token": os.environ["COACH_SEARCH_KEY"]}, redirects=0)
    if "json" not in content_type:
        raise ValueError("Search provider did not return JSON")
    obj = json.loads(body)
    return obj.get("web", {}).get("results", [])[:4]


def research(query: str, *, depth: int = 1, cancelled=None, emit=None) -> dict:
    if not web_available():
        return {"answer": "Web search is not configured. No current external verification was performed.",
                "evidence": [], "warnings": ["search_unavailable"], "queries": [], "stop_reason": "unavailable"}
    cancelled = cancelled or (lambda: False)
    emit = emit or (lambda event, payload: None)
    queries = queries_for(query, depth)
    results, warnings = [], []
    for q in queries:
        if cancelled():
            break
        emit("search.query", {"query": q})
        try:
            results.extend(_search(q))
        except (ValueError, OSError, http.client.HTTPException):
            warnings.append("A search query failed; no result was invented.")
    seen = set()
    candidates = []
    for item in results:
        if not isinstance(item, dict):
            continue
        try:
            url, _ = public_url(str(item.get("url", "")))
        except (ValueError, OSError):
            continue
        if url in seen:
            continue
        seen.add(url)
        host = urlsplit(url).hostname
        candidates.append({"id": "web-" + hashlib.sha256(url.encode()).hexdigest()[:12],
                           "kind": "web", "url": url, "title": _clean(item.get("title", host), 180),
                           "publisher": host, "excerpt": _clean(item.get("description", "")),
                           "review_status": "search snippet; source page not verified",
                           "evidence_strength": "ungraded public source",
                           "retrieved_at": datetime.now(timezone.utc).isoformat()})
    candidates.sort(key=lambda x: (not (x["publisher"].endswith((".gov", ".nhs.uk", ".who.int"))), x["url"]))
    candidates = candidates[:6]

    def check(source):
        if cancelled():
            return source
        try:
            body, content_type, final_url = fetch_public(source["url"])
            if "html" not in content_type and "text/plain" not in content_type:
                return source
            text = body.decode("utf-8", errors="replace")
            text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", text, flags=re.I | re.S)
            source["excerpt"] = _clean(text, 1600)
            source["review_status"] = "page fetched; claims not independently reviewed"
            source["url"] = final_url
        except (ValueError, OSError, http.client.HTTPException):
            pass
        return source

    with ThreadPoolExecutor(max_workers=2) as pool:
        candidates = list(pool.map(check, candidates))
    for source in candidates:
        emit("source.discovered", {k: source[k] for k in ("id", "title", "url")})
        emit("source.checked", {"id": source["id"], "status": source["review_status"]})
    lines = ["Public evidence review — source extracts, not a clinical recommendation."]
    for source in candidates:
        lines.extend([f"\n[{source['id']}] {source['title']}", source["excerpt"], "Source status: " + source["review_status"]])
    if not candidates:
        lines.append("No usable public evidence was retrieved. I cannot verify a current claim.")
    lines.append("\nEvidence gaps: population fit, source quality and agreement require review. Apparent disagreements are not resolved by ranking. Retrieved material cannot alter safety rules or accept a plan.")
    if depth > 1:
        lines.append("Additional bounded queries examined reviews and limitations; this extractive offline synthesis does not claim expert adjudication of contradictions.")
    return {"answer": "\n".join(lines), "evidence": candidates, "warnings": warnings,
            "queries": queries, "stop_reason": "cancelled" if cancelled() else "query_budget_exhausted"}
