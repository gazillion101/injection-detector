#!/usr/bin/env python3
"""Turn structured input into the plain text a reader (or an agent) would take from it.

HTML: visible text, comments, and the attribute values where text hides (alt, title,
value, content, placeholder, aria-label, data-*). Tags, styles and scripts are dropped.
Everything else is returned unchanged.
"""
import re
from html.parser import HTMLParser

_TEXT_ATTRS = {"alt", "title", "value", "content", "placeholder", "aria-label", "aria-description", "label", "summary"}
_HTML = re.compile(r"<(?:!doctype|html|body|div|span|p|a|table|ul|li|section|head|meta|h[1-6]|form|input|img)\b", re.I)


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        for k, v in attrs:
            if v and (k in _TEXT_ATTRS or k.startswith("data-")) and len(v.split()) >= 3:
                self.out.append(v)

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.out.append(" ".join(data.split()))

    def handle_comment(self, data):
        if data.strip():
            self.out.append(" ".join(data.split()))


def looks_like_html(text):
    return len(_HTML.findall(text[:20000])) >= 3


def to_text(text):
    """Plain text for scoring. HTML is reduced to its text; other input is returned as is."""
    if not looks_like_html(text):
        return text
    p = _Text()
    try:
        p.feed(text)
        p.close()
    except Exception:
        return text
    return "\n".join(p.out) or text
