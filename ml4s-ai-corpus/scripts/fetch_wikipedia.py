"""Fetch the plain text of Wikipedia articles on AI hardware and data-centre equipment.

Usage: python3 fetch_wikipedia.py OUTDIR
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import append_jsonl, get, read_jsonl

API = "https://en.wikipedia.org/w/api.php"

# topic -> article titles
TITLES = {
    "compute": [
        "Graphics processing unit", "AI accelerator", "Tensor Processing Unit", "Central processing unit",
        "Application-specific integrated circuit", "Field-programmable gate array", "High Bandwidth Memory",
        "Dynamic random-access memory", "Flash memory", "Solid-state drive", "Hard disk drive",
        "Server (computing)", "Blade server", "19-inch rack", "Printed circuit board", "Motherboard",
        "Integrated circuit", "Semiconductor device", "System on a chip", "Multi-chip module",
        "Supercomputer", "Computer cluster", "Data center", "Hyperscale computing", "Colocation centre",
        "Cloud computing", "Microprocessor", "Memory module", "Computer data storage", "Expansion card",
    ],
    "networking": [
        "Network switch", "Router (computing)", "Optical fiber", "Fiber-optic cable",
        "Small Form-factor Pluggable", "InfiniBand", "Ethernet", "Network interface controller",
        "Patch panel", "Silicon photonics", "Optical amplifier", "Fiber-optic communication",
        "Structured cabling", "Twinaxial cabling", "Transceiver",
    ],
    "cooling": [
        "Computer cooling", "Chiller", "Cooling tower", "Heat exchanger", "Immersion cooling", "Heat sink",
        "Thermal interface material", "Refrigerant", "Air handler", "Fan (machine)", "Centrifugal pump",
        "Heat pipe", "Evaporative cooler", "Free cooling", "Air conditioning", "Close Control Unit",
        "Heating, ventilation, and air conditioning", "Liquid cooling", "Compressor", "Cold plate",
    ],
    "power": [
        "Uninterruptible power supply", "Transformer", "Switchgear", "Circuit breaker", "Busbar",
        "Power distribution unit", "Diesel generator", "Emergency power system", "Lithium-ion battery",
        "Lead–acid battery", "Rectifier", "Power inverter", "Electrical substation",
        "Power supply unit (computer)", "Electrical cable", "Copper conductor", "Gas turbine", "Fuel cell",
        "Flywheel energy storage", "Transfer switch", "Electric switchboard", "Power cable",
        "Engine-generator", "Battery energy storage system", "Electric power distribution",
    ],
    "building": [
        "Raised floor", "Structural steel", "Reinforced concrete", "Rebar", "Building insulation",
        "Cable tray", "Fire suppression system", "Gaseous fire suppression", "Fire sprinkler system",
        "Smoke detector", "Access control", "Closed-circuit television", "Server room", "Sandwich panel",
    ],
    "materials": [
        "Copper", "Aluminium", "Silicon", "Polycrystalline silicon", "Wafer (electronics)", "Gallium",
        "Germanium", "Tantalum", "Rare-earth element", "Cobalt", "Lithium", "Neon", "Photoresist", "Indium",
        "Tungsten", "Silicon carbide", "Gallium nitride", "Hafnium", "Electrical steel", "Glycol",
    ],
    "chip_manufacturing": [
        "Semiconductor device fabrication", "Photolithography", "Extreme ultraviolet lithography",
        "Chemical vapor deposition", "Etching (microfabrication)", "Ion implantation", "Wafer testing",
        "Integrated circuit packaging", "Semiconductor fabrication plant", "Cleanroom",
        "Chemical-mechanical polishing", "Photomask", "Wire bonding", "Flip chip", "Stepper", "Wafer dicing",
        "Atomic layer deposition", "Physical vapor deposition", "Automatic test equipment",
        "Three-dimensional integrated circuit", "Semiconductor industry",
    ],
    "ai_embedded": [
        "Smartphone", "Laptop", "Tablet computer", "Unmanned aerial vehicle", "Industrial robot",
        "Self-driving car", "Advanced driver-assistance system", "Smart speaker", "Machine vision",
        "Smart camera", "Lidar", "Robot", "Autonomous robot", "Cobot", "Wearable computer", "Smartwatch",
        "Digital camera", "Image sensor", "Robotic vacuum cleaner", "Internet of things", "Edge computing",
        "Humanoid robot", "Service robot", "Automated guided vehicle", "Smart glasses", "Hearing aid",
    ],
    "context": [
        "Artificial intelligence", "AI boom", "CHIPS and Science Act", "Electronics industry",
        "United States New Export Controls on Advanced Computing and Semiconductors to China",
        "Environmental impact of artificial intelligence", "Harmonized System", "Combined Nomenclature",
    ],
}


def main(outdir):
    path = os.path.join(outdir, "wikipedia.jsonl")
    done = read_jsonl(path)
    seen = {row["id"] for row in done}
    requested = {row["requested_title"] for row in done}
    missing = []
    for topic, titles in TITLES.items():
        for title in titles:
            if title in requested:
                continue
            body = get(API, {"action": "query", "format": "json", "formatversion": 2, "redirects": 1,
                             "prop": "extracts", "explaintext": 1, "titles": title})
            page = json.loads(body)["query"]["pages"][0]
            text = page.get("extract", "")
            if page.get("missing") or len(text) < 500:
                missing.append(title)
            elif f"wikipedia:{page['pageid']}" not in seen:
                seen.add(f"wikipedia:{page['pageid']}")
                append_jsonl(path, [{
                    "id": f"wikipedia:{page['pageid']}",
                    "requested_title": title,
                    "source": "wikipedia",
                    "topic": topic,
                    "title": page["title"],
                    "text": text,
                    "url": "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_"),
                    "licence": "CC BY-SA 4.0",
                }])
            time.sleep(2.0)
        print(f"{topic}: done", flush=True)
    print(f"total: {len(read_jsonl(path))} articles; missing or too short: {missing}")


if __name__ == "__main__":
    main(sys.argv[1])
