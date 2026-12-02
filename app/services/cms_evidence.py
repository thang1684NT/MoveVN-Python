"""Render supported CMS blocks as visible text without changing citation snapshots."""
from html.parser import HTMLParser
import json
import re


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        if tag in {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "tr"}:
            self.parts.append("\n")
        if tag == "img":
            self.parts.append(dict(attrs).get("alt", ""))

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)
        if tag in {"p", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def visible_html(value):
    # Some older CMS blocks encode their HTML a second time as literal \u003c.
    def unescape(match):
        code = int(match[1], 16)
        return match[0] if 0xD800 <= code <= 0xDFFF else chr(code)
    value = re.sub(r"\\u([0-9a-fA-F]{4})", unescape, value)
    parser = VisibleText()
    parser.feed(value)
    return "\n".join(line.strip() for line in "".join(parser.parts).splitlines() if line.strip())


def readable_excerpt(excerpt):
    try:
        document = json.loads(excerpt)
    except (ValueError, TypeError):
        return excerpt
    if not isinstance(document, dict) or not isinstance(document.get("sections"), list) or document.keys() - {"version", "sections"}:
        return excerpt
    paragraphs = []
    def read(block):
        if not isinstance(block, dict) or block.keys() - {"id", "type", "title", "content", "items"}:
            raise ValueError("Unknown CMS layout; preserve original evidence")
        if block.get("type") not in (None, "richtext", "accordion"):
            raise ValueError("Unknown CMS block")
        for key in ("title", "content"):
            if key in block:
                if not isinstance(block[key], str):
                    raise ValueError("Unknown CMS content")
                paragraphs.append(visible_html(block[key]))
        if "items" in block:
            if not isinstance(block["items"], list):
                raise ValueError("Unknown CMS items")
            for item in block["items"]:
                read(item)
    try:
        for section in document["sections"]:
            read(section)
    except (ValueError, TypeError, RecursionError):
        return excerpt
    return "\n\n".join(part for part in paragraphs if part) or excerpt
