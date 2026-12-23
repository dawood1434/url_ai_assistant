"""Render sparse HTML in an isolated context on a reusable Chromium process."""
import asyncio
import ssl
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import certifi
import httpx

from .config import settings
from .extractor import InsufficientContent, check_content, extract
from .fetcher import FetchError, UA, validate_url

# Windows reload servers can use a selector loop without subprocess support.
# Keep Playwright and its event loop on one dedicated worker on all platforms.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="renderer")
_runner = None
_driver = None
_browser = None


@lru_cache(maxsize=1)
def _tls_context():
    return ssl.create_default_context(cafile=certifi.where())


async def _get_browser():
    global _driver, _browser
    if _browser and _browser.is_connected():
        return _browser
    from playwright.async_api import async_playwright

    if _driver is None:
        _driver = await async_playwright().start()
    # Only intercepted requests fulfilled by HTTPX should reach the network.
    _browser = await _driver.chromium.launch(
        proxy={"server": "http://127.0.0.1:1"},
        args=["--proxy-bypass-list=<-loopback>", "--disable-quic",
              "--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
    )
    return _browser


async def _render(url, ctype, raw):
    browser = await _get_browser()
    context = await browser.new_context(service_workers="block", accept_downloads=False)
    remaining = settings.max_bytes
    requests = 0
    initial = True

    async def intercept(route):
        nonlocal remaining, requests, initial
        req = route.request
        if initial and req.resource_type == "document":
            initial = False
            await route.fulfill(body=raw, content_type=ctype)
            return
        requests += 1
        if (requests > 80 or remaining <= 0 or req.method != "GET"
                or req.resource_type not in {"script", "stylesheet", "xhr", "fetch"}):
            await route.abort()
            return
        try:
            # Pin each connection to its checked IP, preserving HTTP Host and TLS SNI.
            target = httpx.URL(req.url)
            if target.userinfo:
                raise FetchError("Credentials in a resource URL are not allowed.")
            ip = await validate_url(str(target))
            headers = {"Host": target.netloc.decode("ascii"), "User-Agent": UA}
            async with httpx.AsyncClient(trust_env=False, verify=_tls_context()) as client:
                async with client.stream(
                    "GET", target.copy_with(host=ip), headers=headers,
                    extensions={"sni_hostname": target.raw_host.decode("ascii")},
                ) as response:
                    if response.status_code != 200:
                        raise FetchError("Resource unavailable.")
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise FetchError("Resource budget exceeded.")
                        data.extend(chunk)
                    allowed = {"content-type", "access-control-allow-origin"}
                    safe_headers = {k: v for k, v in response.headers.items() if k in allowed}
            await route.fulfill(body=bytes(data), headers=safe_headers)
        except (FetchError, ValueError, httpx.HTTPError, httpx.InvalidURL):
            await route.abort()

    try:
        await context.route("**/*", intercept)
        page = await context.new_page()
        await page.goto(url, wait_until="domcontentloaded", timeout=0)
        previous = None
        while True:
            visible = await page.locator("body").inner_text(timeout=0)
            if visible != previous:
                previous = visible
                try:
                    check_content(visible)
                    rendered = (await page.content()).encode("utf-8")
                    if len(rendered) > settings.max_bytes:
                        raise FetchError("The rendered page is too large.")
                    doc = await asyncio.to_thread(extract, url, ctype, rendered)
                except InsufficientContent:
                    pass
                else:
                    return doc, rendered
            await asyncio.sleep(0.3)
    finally:
        await context.close()


def _run(url, ctype, raw):
    global _runner
    if _runner is None:
        factory = asyncio.ProactorEventLoop if sys.platform == "win32" else None
        _runner = asyncio.Runner(loop_factory=factory)
    try:
        return _runner.run(asyncio.wait_for(_render(url, ctype, raw), settings.render_timeout))
    except TimeoutError as exc:
        raise FetchError("No readable text appeared in time. Try a public article or shared link.") from exc
    except (FetchError, ValueError):
        raise
    except Exception as exc:
        raise FetchError("Browser rendering failed. Check the Playwright Chromium installation.") from exc


async def render(url, ctype, raw):
    return await asyncio.get_running_loop().run_in_executor(_worker, _run, url, ctype, raw)


def _close():
    global _driver, _browser, _runner
    if _runner:
        try:
            if _driver:
                _runner.run(_driver.stop())
        finally:
            _runner.close()
            _runner = _browser = _driver = None


async def close_renderer():
    await asyncio.get_running_loop().run_in_executor(_worker, _close)
