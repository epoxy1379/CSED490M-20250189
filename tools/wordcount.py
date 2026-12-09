"""Count words in index.html the way the 1,200-word limit applies:
visible text only, excluding the References section, scripts, styles and math.
Usage:  python tools/wordcount.py
"""
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

LIMIT = 1200


class TextCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if self.skip_depth:
            self.skip_depth += 1 if tag not in ("br", "img", "input", "meta", "link") else 0
            return
        if tag in ("script", "style", "head") or attrs.get("id") == "references":
            self.skip_depth = 1

    def handle_endtag(self, tag):
        if self.skip_depth:
            self.skip_depth -= 1

    def handle_data(self, data):
        if not self.skip_depth:
            self.chunks.append(data)


def main():
    path = Path(__file__).resolve().parent.parent / "index.html"
    html = path.read_text(encoding="utf-8")
    html = re.sub(r"<!--.*?-->", " ", html, flags=re.S)
    p = TextCollector()
    p.feed(html)
    text = " ".join(p.chunks)
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.S)  # display math
    text = re.sub(r"\$[^$]*\$", " MATH ", text)             # inline math = 1 word
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-.]*", text)
    n = len(words)
    status = "OK" if n <= LIMIT else "OVER LIMIT"
    print(f"{n} / {LIMIT} words  [{status}]")
    sys.exit(0 if n <= LIMIT else 1)


if __name__ == "__main__":
    main()
