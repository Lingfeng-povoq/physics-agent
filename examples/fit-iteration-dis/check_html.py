"""Check local references throughout a native validphys report tree."""

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


class ReportPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = set()
        self.ids = set()
        self.figures = 0
        self.tables = 0

    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs)
        self.ids.update(value for key,value in attrs.items() if key in ("id","name") and value)
        self.urls.update(value for key,value in attrs.items() if key in ("src","href") and value)
        self.figures += tag=="img"
        self.tables += tag=="table"


def scan_report(root):
    root=root.resolve()
    pages={}
    for path in sorted(root.rglob("*.html")):
        parser=ReportPage()
        parser.feed(path.read_text(encoding="utf-8"))
        pages[path]=parser
    assert (root/"index.html") in pages
    references=set()
    for path,page in pages.items():
        for url in sorted(page.urls):
            link=urlsplit(url)
            if link.scheme or link.netloc:
                continue
            target=(path.parent/unquote(link.path)).resolve() if link.path else path
            if not target.is_relative_to(root) or not target.exists():
                raise ValueError(f"Invalid local report reference: {path.name} → {url}")
            if target in pages and link.fragment and unquote(link.fragment) not in pages[target].ids:
                raise ValueError(f"Missing report anchor: {path.name} → {url}")
            if target.suffix==".css":
                if re.search(r"url\(\s*['\"]?[^)'\"]+",target.read_text(encoding="utf-8")):
                    raise ValueError(f"Expected self-contained local CSS in {target.name}")
            references.add((path.relative_to(root).as_posix(),url))
    figures=sum(page.figures for page in pages.values())
    tables=sum(page.tables for page in pages.values())
    assert figures>0 and tables>0
    return {"pages":len(pages),"figures":figures,"tables":tables,"local_references":len(references)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=scan_report(a.root)
    with a.output.open("x") as stream:
        json.dump(data,stream,indent=2)
    print(data)


if __name__=="__main__":
    main()
