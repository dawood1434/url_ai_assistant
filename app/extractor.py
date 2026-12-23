import re

import trafilatura
from langchain_core.documents import Document


class InsufficientContent(ValueError):
    """The HTML may need a browser before it can be indexed."""


_GATE = re.compile(
    r"\b(?:sign in|log in) to (?:continue|view|access|read)|"
    r"\b(?:login|authentication) required|verify (?:that )?you are human|"
    r"checking your browser|access denied|(?:enable|requires?) javascript|"
    r"javascript (?:is )?(?:disabled|required|not available)", re.I
)


def check_content(text: str) -> None:
    plain = " ".join(text.split())
    gate = _GATE.search(plain[:500])
    if gate and len(plain) < 1200:
        if "javascript" not in gate.group().lower():
            raise ValueError("This page appears to require sign-in or verification. Try a public link.")
        raise InsufficientContent("The site still shows a JavaScript notice. Try a public article link.")
    words = re.findall(r"\w+", plain.casefold())
    if len(plain) < 200 or (len(words) >= 20 and len(set(words)) < 8):
        raise InsufficientContent(
            "Couldn't find enough readable content. Try a public page with more text."
        )


def extract(url: str, ctype: str, body: bytes) -> Document:
    text = body.decode("utf-8", errors="replace")
    title = url
    if "html" in ctype:
        meta = trafilatura.extract_metadata(text)
        if meta and meta.title:
            title = meta.title
        text = trafilatura.extract(
            text, output_format="markdown", include_tables=True, favor_recall=True
        ) or ""
    text = text.strip()
    check_content(text)
    return Document(page_content=text, metadata={"source": url, "title": title})
