import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx

from .config import settings

UA = "UrlAiAssistant/0.1 (+https://example.com/bot)"


class FetchError(Exception):
    pass


async def validate_url(url: str) -> str:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise FetchError("Only http(s) URLs are supported.")
    if p.port not in (None, 80, 443):
        raise FetchError("Only ports 80 and 443 are allowed.")
    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, p.hostname, None)
    except socket.gaierror:
        raise FetchError("Could not resolve that host.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise FetchError("That address is not allowed.")
    return infos[0][4][0]


async def fetch(url: str) -> tuple[str, str, bytes]:
    """Returns (final_url, content_type, body). Redirects are re-validated per hop."""
    async with httpx.AsyncClient(
        timeout=settings.fetch_timeout, follow_redirects=False, headers={"User-Agent": UA}
    ) as client:
        for _ in range(settings.max_redirects + 1):
            await validate_url(url)
            try:
                async with client.stream("GET", url) as r:
                    if r.is_redirect:
                        url = urljoin(url, r.headers.get("location", ""))
                        continue
                    if r.status_code >= 400:
                        raise FetchError(f"The site returned HTTP {r.status_code}.")
                    ctype = r.headers.get("content-type", "").lower()
                    if not (ctype.startswith("text/") or "html" in ctype):
                        raise FetchError(f"Unsupported content type: {ctype or 'unknown'}.")
                    buf = bytearray()
                    async for chunk in r.aiter_bytes():
                        buf += chunk
                        if len(buf) > settings.max_bytes:
                            raise FetchError("The page is too large.")
                    return url, ctype, bytes(buf)
            except httpx.TimeoutException:
                raise FetchError("The page took too long to respond.")
            except httpx.HTTPError as e:
                raise FetchError(f"Could not fetch the page ({type(e).__name__}).")
        raise FetchError("Too many redirects.")
