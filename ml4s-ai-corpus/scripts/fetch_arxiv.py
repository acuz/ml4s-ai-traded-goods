"""Fetch arXiv abstracts on AI infrastructure and AI-embedded hardware.

Usage: python3 fetch_arxiv.py OUTDIR
"""
import os
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, write_jsonl

API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
PER_QUERY = 300
PAGE = 100

# topic -> arXiv search query (abstract field)
QUERIES = {
    "dc_cooling": 'abs:"data center" AND (abs:cooling OR abs:chiller OR abs:"thermal management")',
    "dc_power": 'abs:"data center" AND (abs:"power distribution" OR abs:"uninterruptible power" OR abs:transformer OR abs:battery OR abs:generator)',
    "dc_energy": 'abs:"data center" AND abs:"energy consumption"',
    "dc_network": 'abs:"data center" AND (abs:"optical interconnect" OR abs:transceiver OR abs:"optical fiber")',
    "dc_hardware": '(abs:"data center" OR abs:hyperscale) AND (abs:server OR abs:rack) AND abs:hardware',
    "ai_accelerator": 'abs:"AI accelerator" OR abs:"deep learning accelerator" OR abs:"neural network accelerator"',
    "gpu_cluster": 'abs:"GPU cluster" OR abs:"GPU server"',
    "memory": 'abs:"high bandwidth memory" OR (abs:DRAM AND abs:"deep learning")',
    "chip_fab": 'abs:"semiconductor manufacturing" OR abs:"wafer fabrication" OR (abs:lithography AND abs:semiconductor)',
    "supply_chain": 'abs:"semiconductor supply chain" OR (abs:"critical minerals" AND abs:semiconductor) OR (abs:"supply chain" AND abs:"AI chips")',
    "ai_energy_demand": 'abs:"artificial intelligence" AND (abs:"electricity demand" OR abs:"power demand") AND abs:"data center"',
    "edge_ai_devices": 'abs:"on-device" AND (abs:smartphone OR abs:"mobile device") AND abs:"neural network"',
    "robots": 'abs:"industrial robot" AND (abs:"deep learning" OR abs:"machine learning")',
    "drones": '(abs:drone OR abs:UAV) AND abs:onboard AND abs:"deep learning"',
    "smart_camera": 'abs:"smart camera" OR abs:"embedded vision"',
}


def parse(xml_bytes):
    root = ET.fromstring(xml_bytes)
    for entry in root.findall(ATOM + "entry"):
        url = entry.findtext(ATOM + "id", "")
        cat = entry.find(ARXIV + "primary_category")
        yield {
            "id": "arxiv:" + url.rsplit("/abs/", 1)[-1],
            "title": " ".join(entry.findtext(ATOM + "title", "").split()),
            "text": " ".join(entry.findtext(ATOM + "summary", "").split()),
            "year": entry.findtext(ATOM + "published", "")[:4],
            "category": cat.get("term") if cat is not None else "",
            "url": url,
        }


def main(outdir):
    seen, rows = set(), []
    for topic, query in QUERIES.items():
        got = 0
        for start in range(0, PER_QUERY, PAGE):
            body = get(API, {"search_query": query, "start": start, "max_results": PAGE,
                             "sortBy": "relevance", "sortOrder": "descending"})
            page = list(parse(body))
            for row in page:
                if row["id"] in seen or not row["text"]:
                    continue
                seen.add(row["id"])
                row.update(source="arxiv", topic=topic, licence="arXiv metadata, CC0 1.0")
                rows.append(row)
                got += 1
            time.sleep(3.1)  # arXiv asks for one request every 3 seconds
            if len(page) < PAGE:
                break
        print(f"{topic}: {got} new abstracts", flush=True)
    write_jsonl(os.path.join(outdir, "arxiv.jsonl"), rows)
    print(f"total: {len(rows)}")


if __name__ == "__main__":
    main(sys.argv[1])
