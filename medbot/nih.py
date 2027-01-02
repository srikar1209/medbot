"""Get the newest health topic pages from NIH MedlinePlus and cut them into short passages.

MedlinePlus publishes all its health topics as one XML file, almost every day: https://medlineplus.gov/xml.html
The topic summaries are written by the U.S. National Library of Medicine and are in the public domain.
"""
import html
import re
import urllib.request
import xml.etree.ElementTree as ET

LIST_PAGE = "https://medlineplus.gov/xml.html"


def download_topics() -> bytes:
    """Find the newest 'mplus_topics_YYYY-MM-DD.xml' on the list page and download it."""
    get = lambda url: urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "medbot (student project)"}), timeout=120).read()
    days = re.findall(r"mplus_topics_(\d{4}-\d{2}-\d{2})\.xml", get(LIST_PAGE).decode("utf-8", "ignore"))
    if not days:
        raise RuntimeError("no topic file found on " + LIST_PAGE)
    return get(f"https://medlineplus.gov/xml/mplus_topics_{max(days)}.xml")


def plain(summary_html: str) -> str:
    """HTML summary -> plain text. Every paragraph and every list ends with a full stop, and list items are joined with ';'."""
    t = html.unescape(summary_html or "")
    t = re.sub(r"<li[^>]*>(.*?)</li>\s*", lambda m: "\n* " + " ".join(re.sub(r"<[^>]+>", " ", m[1]).split()), t, flags=re.I | re.S)
    t = re.sub(r"</(?:p|ul|ol|h\d|div)>|<br\s*/?>", "\n\n", t, flags=re.I)
    t = html.unescape(re.sub(r"<[^>]+>", "", t)).replace("\xa0", " ")
    out = []
    for block in re.split(r"\n\s*\n", t):
        lines = [" ".join(x.split()) for x in block.split("\n") if x.strip()]
        if not lines:
            continue
        items = [x[1:].strip().rstrip(".;,") for x in lines if x.startswith("*")]
        text = " ".join(x for x in lines if not x.startswith("*"))
        if items:                                                  # a list belongs to the sentence before it
            joined = "; ".join(i for i in items if i)
            if not text and out and out[-1].endswith(":"):
                out[-1] += " " + joined + "."
                continue
            text = (text + " " + joined).strip() + "."
        out.append(text)
    return "\n".join(x for x in out if x)


def split_credit(text: str) -> tuple[str, str]:
    """The last line of a page often names the agency that wrote it ('NIH: National Eye Institute'). Keep it apart from the text."""
    body, _, last = text.rpartition("\n")
    if body and len(last.split()) < 16 and not re.search(r"[.!?:;]$", last) and re.search(r"NIH|Cent|Agency|Dept|Department|Administration|Institute|Bureau|Service", last):
        return body, last
    return text, ""


def parse_topics(xml: bytes) -> tuple[str, list[dict]]:
    """XML file -> (date of the file, English pages). One page = {id, title, also, groups, url, credit, text}."""
    root = ET.fromstring(xml)
    pages = []
    for t in root.iter("health-topic"):
        if t.get("language") != "English":
            continue
        text, credit = split_credit(plain(t.findtext("full-summary")))
        if len(text.split()) < 20:
            continue
        also = [x.text.strip() for x in t.findall("also-called") + t.findall("see-reference") if x.text]
        pages.append({"id": t.get("id"), "title": " ".join(t.get("title").split()), "also": list(dict.fromkeys(also)),
                      "groups": [g.text for g in t.findall("group") if g.text], "url": t.get("url"),
                      "credit": credit, "text": text})
    return (root.get("date-generated") or "").split(" ")[0], sorted(pages, key=lambda p: p["title"].lower())


def sentences(text: str) -> list[str]:
    """Split into sentences. 'e.g.', 'Dr.' and 'U.S.' do not end a sentence."""
    t = re.sub(r"\b(e\.g|i\.e|etc|vs|Dr|Mr|Ms|St|U\.S|approx|No)\.(?=\s)", lambda m: m[0].replace(".", "\u2024"), text)
    return [s.replace("\u2024", ".").strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip()]


def passages(pages: list[dict], max_words: int = 110) -> list[dict]:
    """Cut every page into passages of whole sentences. The last sentence is repeated in the next passage."""
    out = []
    for n, p in enumerate(pages):
        now, size = [], 0
        for s in sentences(p["text"]):
            k = len(s.split())
            if now and size + k > max_words:
                out.append({"page": n, "text": " ".join(now)})
                last = now[-1]
                now, size = ([last], len(last.split())) if len(last.split()) < 40 else ([], 0)
            now.append(s)
            size += k
        if now:
            out.append({"page": n, "text": " ".join(now)})
    return out
