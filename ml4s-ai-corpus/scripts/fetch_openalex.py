"""Fetch abstracts of journal and conference papers from OpenAlex.

Usage: python3 fetch_openalex.py OUTDIR
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import append_jsonl, get, read_jsonl

API = "https://api.openalex.org/works"
PAGES = 1  # 200 works per page; without an API key the daily budget is small
FIELDS = "id,doi,title,publication_year,abstract_inverted_index,open_access,primary_location,type"

# topic -> full-text search query
QUERIES = {
    "dc_cooling": "data center cooling system chiller",
    "dc_liquid_cooling": "data center liquid immersion cooling servers",
    "dc_thermal": "server rack thermal management airflow",
    "dc_power": "data center power distribution uninterruptible power supply",
    "dc_backup_power": "data center backup diesel generator battery energy storage",
    "dc_electrical": "data center transformer switchgear busbar",
    "dc_construction": "hyperscale data center construction building design",
    "dc_energy": "data center energy consumption artificial intelligence workloads",
    "dc_network": "data center optical transceiver interconnect fiber",
    "dc_materials": "data center material demand copper aluminium steel",
    "ai_accelerator": "AI accelerator chip hardware deep learning",
    "gpu": "graphics processing unit hardware deep learning training",
    "memory": "high bandwidth memory DRAM artificial intelligence",
    "chip_fab": "semiconductor manufacturing equipment lithography wafer",
    "chip_packaging": "advanced semiconductor packaging chip-on-wafer interposer",
    "supply_chain": "semiconductor supply chain trade export controls",
    "critical_minerals": "critical minerals semiconductors gallium germanium rare earth",
    "edge_ai_devices": "on-device artificial intelligence smartphone neural processing unit",
    "robots": "industrial robot machine learning perception",
    "drones": "autonomous drone onboard deep learning",
    "smart_camera": "smart camera embedded vision edge inference",
    "ai_trade": "artificial intelligence goods international trade",
}


def abstract(inverted):
    """Rebuild the abstract text from OpenAlex's inverted index."""
    words = {}
    for word, positions in (inverted or {}).items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


def main(outdir):
    path = os.path.join(outdir, "openalex.jsonl")
    done = read_jsonl(path)
    seen = {row["id"] for row in done}
    done_topics = {row["topic"] for row in done}
    for topic, query in QUERIES.items():
        if topic in done_topics:
            continue
        rows = []
        for page in range(1, PAGES + 1):
            body = get(API, {"search": query, "per-page": 200, "page": page, "select": FIELDS,
                             "filter": "has_abstract:true,language:en,from_publication_date:2012-01-01"})
            results = json.loads(body).get("results", [])
            for work in results:
                text = abstract(work.get("abstract_inverted_index"))
                work_id = "openalex:" + work["id"].rsplit("/", 1)[-1]
                if work_id in seen or len(text) < 200:
                    continue
                seen.add(work_id)
                location = work.get("primary_location") or {}
                rows.append({
                    "id": work_id,
                    "source": "openalex",
                    "topic": topic,
                    "title": work.get("title") or "",
                    "text": text,
                    "year": str(work.get("publication_year") or ""),
                    "type": work.get("type") or "",
                    "url": work.get("doi") or work["id"],
                    "is_open_access": bool((work.get("open_access") or {}).get("is_oa")),
                    "licence": location.get("license") or "abstract via OpenAlex; publisher copyright may apply",
                })
            time.sleep(5.0)
            if len(results) < 200:
                break
        append_jsonl(path, rows)
        print(f"{topic}: {len(rows)} new abstracts", flush=True)
    print(f"total: {len(read_jsonl(path))}")


if __name__ == "__main__":
    main(sys.argv[1])
