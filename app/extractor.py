import trafilatura
from langchain_core.documents import Document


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
    if len(text) < 200:
        raise ValueError(
            "Couldn't find readable text on that page. It may need JavaScript or a login."
        )
    return Document(page_content=text, metadata={"source": url, "title": title})