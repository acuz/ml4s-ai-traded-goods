"""Extract the text of every report PDF, one row per page.

Each report sits in its own folder: REPORTS_DIR/<name>/report.pdf, with an optional
meta.json next to it holding title, url, licence and header_pattern (a regular
expression for the running page header, which is removed).

Usage: python3 extract_reports.py REPORTS_DIR   (needs pypdf)
"""
import json
import os
import re
import sys

from pypdf import PdfReader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import write_jsonl


def main(reports_dir):
    rows = []
    for name in sorted(os.listdir(reports_dir)):
        pdf = os.path.join(reports_dir, name, "report.pdf")
        if not os.path.isfile(pdf):
            continue
        meta_path = os.path.join(reports_dir, name, "meta.json")
        meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}
        pages = PdfReader(pdf).pages
        kept = 0
        for number, page in enumerate(pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            if meta.get("header_pattern"):
                text = re.sub(meta["header_pattern"], "", text).strip()
            if len(text) < 300:  # covers, blank pages, figure-only pages
                continue
            rows.append({
                "id": f"report:{name}:p{number}",
                "source": "report",
                "topic": name,
                "title": meta.get("title", name),
                "page": number,
                "text": text,
                "url": meta.get("url", ""),
                "licence": meta.get("licence", ""),
            })
            kept += 1
        print(f"{name}: {kept} of {len(pages)} pages kept", flush=True)
    write_jsonl(os.path.join(reports_dir, "reports.jsonl"), rows)
    print(f"total: {len(rows)} pages")


if __name__ == "__main__":
    main(sys.argv[1])
