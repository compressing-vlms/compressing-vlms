"""Read the tables and the text of an arXiv HTML paper (LaTeXML output)."""
import html
import re
from html.parser import HTMLParser


class _P(HTMLParser):
    """Collects every top-level ltx_tabular table as rows of (text, rowspan, colspan), with the
    caption of the float that contains it, and the plain text of the body up to the bibliography.
    A table nested in a cell (a stacked header, say) is flattened into the text of that cell."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self.stack, self.captions, self.text = [], [], [], []
        self.fig = []          # open <figure> elements: each a dict(caption, tables)
        self.in_cap = 0
        self.skip = 0          # inside <annotation> (LaTeX source of a formula), a script or a style
        self.bib = 0
        self.tagstack = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag in ("br", "img", "hr", "meta", "link", "input"):
            if tag == "br" and self.stack and self.stack[-1]["cell"] is not None:
                self.stack[-1]["cell"]["t"].append(" ")
            return
        self.tagstack.append((tag, cls))
        if tag in ("annotation", "annotation-xml", "script", "style"):
            self.skip += 1
        if tag == "section" and "ltx_bibliography" in cls:
            self.bib += 1
        if tag == "figure":
            self.fig.append({"caption": [], "tables": []})
        if tag == "figcaption":
            self.in_cap += 1
        if tag == "table" and "ltx_equation" not in cls and "ltx_eqn" not in cls:
            self.stack.append({"rows": [], "row": None, "cell": None})
        elif self.stack and tag == "tr":
            self.stack[-1]["row"] = []
        elif self.stack and tag in ("td", "th") and self.stack[-1]["row"] is not None:
            self.stack[-1]["cell"] = {"t": [], "rs": int(a.get("rowspan") or 1), "cs": int(a.get("colspan") or 1)}

    def handle_endtag(self, tag):
        cls = ""
        while self.tagstack:
            t, c = self.tagstack.pop()
            if t == tag:
                cls = c
                break
        if tag in ("annotation", "annotation-xml", "script", "style"):
            self.skip = max(0, self.skip - 1)
        if tag == "section" and "ltx_bibliography" in cls:
            self.bib = max(0, self.bib - 1)
        if tag == "figcaption":
            self.in_cap = max(0, self.in_cap - 1)
        if not self.stack and tag != "figure":
            return
        if tag in ("td", "th") and self.stack and self.stack[-1]["cell"] is not None:
            top = self.stack[-1]
            c = top["cell"]
            if top["row"] is not None:
                top["row"].append((" ".join("".join(c["t"]).split()), c["rs"], c["cs"]))
            top["cell"] = None
        elif tag == "tr" and self.stack and self.stack[-1]["row"] is not None:
            self.stack[-1]["rows"].append(self.stack[-1]["row"])
            self.stack[-1]["row"] = None
        elif tag == "table" and self.stack and "ltx_equation" not in cls and "ltx_eqn" not in cls:
            t = self.stack.pop()
            if self.stack:                       # nested: becomes text of the enclosing cell
                flat = " ".join(c for r in t["rows"] for c, _, _ in r)
                if self.stack[-1]["cell"] is not None:
                    self.stack[-1]["cell"]["t"].append(" " + flat + " ")
            elif t["rows"]:
                (self.fig[-1]["tables"] if self.fig else self.tables).append({"rows": t["rows"], "caption": ""})
        if tag == "figure" and self.fig:
            f = self.fig.pop()
            cap = " ".join("".join(f["caption"]).split())
            for t in f["tables"]:
                t["caption"] = (cap + " " + t["caption"]).strip()
                (self.fig[-1]["tables"] if self.fig else self.tables).append(t)
            if cap:
                self.captions.append(cap)

    def handle_data(self, d):
        if self.skip:
            return
        if self.stack and self.stack[-1]["cell"] is not None:
            self.stack[-1]["cell"]["t"].append(d)
            return
        if self.in_cap and self.fig:
            self.fig[-1]["caption"].append(d)
        if not self.bib and not self.stack:
            self.text.append(d)


def grid(rows):
    """Expand row and column spans into a rectangular list of lists."""
    out, pending = [], {}
    for r in rows:
        line, c, k = [], 0, 0
        while k < len(r) or c in pending:
            if c in pending:
                txt, left = pending[c]
                line.append(txt)
                if left > 1:
                    pending[c] = (txt, left - 1)
                else:
                    del pending[c]
                c += 1
                continue
            txt, rs, cs = r[k]
            k += 1
            for _ in range(cs):
                line.append(txt)
                if rs > 1:
                    pending[c] = (txt, rs - 1)
                c += 1
        out.append(line)
    return out


def read(path):
    p = _P()
    p.feed(open(path, encoding="utf-8", errors="replace").read())
    tabs = [{"caption": t["caption"], "grid": grid(t["rows"])} for t in p.tables if t["rows"]]
    return {"tables": tabs, "captions": p.captions, "text": " ".join(" ".join(p.text).split())}


def number(s):
    """The first number of a cell (bold, arrows, percent signs and parentheses aside), or None."""
    s = html.unescape(s).replace("−", "-").replace(",", "")
    s = re.sub(r"\([^)]*\)", "", s)
    m = re.fullmatch(r"[^\d-]{0,3}(-?\d+(?:\.\d+)?)\s*%?\D{0,4}", s.strip())
    return float(m.group(1)) if m else None
