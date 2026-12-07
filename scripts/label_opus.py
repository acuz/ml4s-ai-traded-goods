"""Step 2 of the pipeline: label sampled CN8 codes with Claude Opus and a codebook.

For every code in a sample CSV (from sample_random.py or sample_waugh_oversample.py) the script
sends one request to the Message Batches API (half the price of direct calls):

    system message   the codebook file, unchanged (cached for 1 hour, shared by all requests)
    user message     "Classify this product.\\nCN8 code: <cn8>\\nDescription: <description>"
    answer           JSON with description, reason and label, enforced by a JSON schema whose
                     allowed labels are read from the codebook's "Answer with exactly one of
                     these N labels" list (so v3 gets its 15 labels, v5 and v6 their 13)

The description is the CN8 line of Eurostat's CN.txt valid on --valid-on.

The run is resumable. Everything is kept in the output folder:

    run.json              settings, codebook hash and label list; a rerun with other settings stops
    batches.json          the batches submitted, so a rerun can collect them
    raw_responses.jsonl   every result as returned by the API (the permanent record)
    labels.csv            one row per sampled code: cn8, label, category, level, reason,
                          llm_description, flag, the sample's stratum and weight, and the settings

Codes that already have an answer are never sent again. Errored or expired requests are sent
again on the next run; answers that came back unusable (refusal, cut off, invalid label) are
flagged and only sent again with --retry-flagged.

The API key is read from the ANTHROPIC_API_KEY environment variable.

Usage (from the repository root):
    python scripts/label_opus.py --sample outputs/samples/random_n1000_seed2026.csv \\
        --codebook scripts/codebook_v6.md --dry-run              # check prompts, no API calls
    python scripts/label_opus.py --sample ... --codebook ... --limit 20   # small paid test
    python scripts/label_opus.py --sample ... --codebook ...              # full run
"""
import argparse
import hashlib
import json
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CN_FILE = REPO / "data" / "eurostat" / "CN.txt"
DEFAULT_OUT_ROOT = REPO / "outputs" / "labels"

LEVELS = ["None", "Minor", "Major", "Dedicated"]
LABEL_RE = re.compile(r"^[1-7]-(Dedicated|Major|Minor|None)$")

# US$ per million tokens for claude-opus-5-5 at standard prices; the Batch API charges half.
PRICE = {"input": 4.00, "output": 20.00, "cache_write_1h": 8.00, "cache_read": 0.20}
BATCH_DISCOUNT = 0.5
POLL_SECONDS = 60


# ---------------------------------------------------------------------------------------------
# Inputs

def load_descriptions(cn_file: Path, valid_on: date) -> dict[str, str]:
    """CN8 code -> description for the codes valid on a date (codes with letters are skipped)."""
    out = {}
    with open(cn_file, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            code, valid_from, valid_to, desc = parts[:4]
            if len(code) != 8 or not code.isdigit():
                continue
            start = datetime.strptime(valid_from, "%d/%m/%Y").date()
            end = datetime.strptime(valid_to, "%d/%m/%Y").date()
            if start <= valid_on <= end:
                if code in out:
                    raise ValueError(f"{cn_file} lists {code} twice for {valid_on}")
                out[code] = " ".join(desc.split())
    return out


def load_sample(path: Path) -> pd.DataFrame:
    sample = pd.read_csv(path, dtype={"cn8": str})
    if "cn8" not in sample:
        raise ValueError(f"{path} has no cn8 column")
    sample["cn8"] = sample.cn8.str.strip()
    bad = sample.loc[~sample.cn8.str.fullmatch(r"\d{8}", na=False), "cn8"]
    if len(bad):
        raise ValueError(f"{path}: {len(bad)} codes are not 8 digits, e.g. {bad.iloc[0]!r} "
                         "(was the file saved by a program that dropped leading zeros?)")
    dup = sample.cn8[sample.cn8.duplicated()]
    if len(dup):
        raise ValueError(f"{path}: code {dup.iloc[0]} appears more than once")
    return sample


def labels_from_codebook(text: str) -> list[str]:
    """The allowed labels, from the line after 'Answer with exactly one of these N labels:'."""
    m = re.search(r"Answer with exactly one of these (\d+) labels:\s*\n\s*\n?([^\n]+)", text)
    if not m:
        raise ValueError("codebook has no 'Answer with exactly one of these N labels:' list")
    labels = [l.strip() for l in m.group(2).split(",")]
    if len(labels) != int(m.group(1)):
        raise ValueError(f"codebook says {m.group(1)} labels but lists {len(labels)}")
    wrong = [l for l in labels if not LABEL_RE.match(l)]
    if wrong or len(set(labels)) != len(labels):
        raise ValueError(f"codebook label list is malformed: {wrong or 'duplicates'}")
    return labels


def answer_schema(labels: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "description": {"type": "string",
                            "description": "2 to 3 sentences: what the product is and its role in AI, if any"},
            "reason": {"type": "string",
                       "description": "one sentence: why this category and level, referring to the codebook rules"},
            "label": {"type": "string", "enum": labels},
        },
        "required": ["description", "reason", "label"],
        "additionalProperties": False,
    }


def user_message(cn8: str, description: str) -> str:
    return f"Classify this product.\nCN8 code: {cn8}\nDescription: {description}"


def request_params(cfg: dict, codebook: str, schema: dict, cn8: str, description: str) -> dict:
    return {
        "model": cfg["model"],
        "max_tokens": cfg["max_tokens"],
        "system": [{"type": "text", "text": codebook, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        "messages": [{"role": "user", "content": user_message(cn8, description)}],
        "output_config": {"effort": cfg["effort"], "format": {"type": "json_schema", "schema": schema}},
    }


# ---------------------------------------------------------------------------------------------
# State files in the output folder

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_answer(message: dict, labels: list[str]) -> dict:
    """Label, category, level, reason and description from one API message, or a flag."""
    out = {"label": None, "category": None, "level": None, "reason": None, "llm_description": None, "flag": None}
    stop = message.get("stop_reason")
    if stop == "refusal":
        out["flag"] = "refusal"
        return out
    if stop != "end_turn":
        out["flag"] = f"stop_{stop}"
        return out
    text = "".join(b.get("text", "") for b in message.get("content", []) if b.get("type") == "text")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        out["flag"] = "invalid_json"
        return out
    label = obj.get("label")
    out["reason"], out["llm_description"] = obj.get("reason"), obj.get("description")
    if label not in labels:
        out["flag"] = "invalid_label"
        return out
    category, level = label.split("-", 1)
    out.update(label=label, category=int(category), level=level)
    return out


def latest_results(raw: list[dict]) -> dict[str, dict]:
    """The most recent result per code."""
    latest = {}
    for r in raw:
        latest[r["cn8"]] = r
    return latest


def usage_cost(usage: dict) -> float:
    cache_write = usage.get("cache_creation_input_tokens") or 0
    cost = ((usage.get("input_tokens") or 0) * PRICE["input"]
            + (usage.get("output_tokens") or 0) * PRICE["output"]
            + cache_write * PRICE["cache_write_1h"]
            + (usage.get("cache_read_input_tokens") or 0) * PRICE["cache_read"])
    return cost / 1e6 * BATCH_DISCOUNT


# ---------------------------------------------------------------------------------------------
# Batches

def collect(client, out: Path, batch_ids: list[str], done_batches: set[str], wait: bool) -> list[str]:
    """Download the results of finished batches into raw_responses.jsonl. Returns the ids still running."""
    raw_file = out / "raw_responses.jsonl"
    running = []
    for batch_id in batch_ids:
        if batch_id in done_batches:
            continue
        while True:
            batch = client.messages.batches.retrieve(batch_id)
            if batch.processing_status == "ended":
                break
            if not wait:
                running.append(batch_id)
                break
            c = batch.request_counts
            print(f"  {time.strftime('%H:%M')} batch {batch_id}: {c.processing} processing, "
                  f"{c.succeeded} succeeded, {c.errored} errored", flush=True)
            time.sleep(POLL_SECONDS)
        if batch.processing_status != "ended":
            continue
        rows, now = [], datetime.now(timezone.utc).isoformat(timespec="seconds")
        for res in client.messages.batches.results(batch_id):
            row = {"cn8": res.custom_id, "batch_id": batch_id, "time": now, "result_type": res.result.type}
            if res.result.type == "succeeded":
                row["message"] = res.result.message.model_dump(mode="json")
            elif res.result.type == "errored":
                row["error"] = res.result.error.model_dump(mode="json")
            rows.append(row)
        append_jsonl(raw_file, rows)
        done_batches.add(batch_id)
        print(f"collected batch {batch_id}: {len(rows)} results", flush=True)
    return running


# ---------------------------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Label sampled CN8 codes with Claude Opus and a codebook (Batch API).")
    p.add_argument("--sample", type=Path, required=True, help="sample CSV with a cn8 column")
    p.add_argument("--codebook", type=Path, required=True, help="codebook markdown file (the system message)")
    p.add_argument("--out", type=Path, default=None,
                   help="output folder (default outputs/labels/<sample>__<codebook>/)")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-tokens", type=int, default=8000, help="cap on thinking + answer per code")
    p.add_argument("--valid-on", type=date.fromisoformat, default=date(2026, 1, 1),
                   help="take descriptions valid on this date, YYYY-MM-DD (default 2026-01-01)")
    p.add_argument("--cn-file", type=Path, default=DEFAULT_CN_FILE, help="Eurostat CN.txt")
    p.add_argument("--limit", type=int, default=None,
                   help="only label the first N codes of the sample (for a small test); a rerun with the "
                        "same N sends nothing new")
    p.add_argument("--retry-flagged", action="store_true",
                   help="also resend codes whose answer was flagged (refusal, cut off, invalid label)")
    p.add_argument("--no-wait", action="store_true", help="submit and exit; rerun later to collect the results")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation before submitting")
    p.add_argument("--dry-run", action="store_true",
                   help="build the requests and show one, without calling the API or writing files")
    args = p.parse_args()

    # ---- inputs
    try:
        sample = load_sample(args.sample)
        descriptions = load_descriptions(args.cn_file, args.valid_on)
        codebook = args.codebook.read_text(encoding="utf-8").strip()
        labels = labels_from_codebook(codebook)
    except (ValueError, OSError) as err:
        sys.exit(f"error: {err}")
    missing = sorted(set(sample.cn8) - set(descriptions))
    if missing:
        sys.exit(f"{len(missing)} sample codes have no description valid on {args.valid_on}, e.g. {missing[0]}")
    schema = answer_schema(labels)
    cfg = {
        "model": args.model, "effort": args.effort, "max_tokens": args.max_tokens,
        "valid_on": str(args.valid_on), "codebook": args.codebook.name,
        "codebook_sha256": hashlib.sha256(codebook.encode()).hexdigest()[:12],
        "labels": labels, "sample": args.sample.name,
        "user_message": user_message("<cn8>", "<description>"),
    }
    out = args.out or DEFAULT_OUT_ROOT / f"{args.sample.stem}__{args.codebook.stem}"
    print(f"sample {args.sample} ({len(sample)} codes), codebook {args.codebook.name} "
          f"(sha {cfg['codebook_sha256']}, {len(labels)} labels), model {args.model}, effort {args.effort}")

    if args.dry_run:
        first = sample.cn8.iloc[0]
        print(f"\n---- user message for {first} ----\n{user_message(first, descriptions[first])}")
        params = request_params(cfg, codebook, schema, first, descriptions[first])
        params["system"][0]["text"] = f"<codebook, {len(codebook.split())} words>"
        print("\n---- request parameters ----\n" + json.dumps(params, indent=1))
        print(f"\nallowed labels: {', '.join(labels)}")
        print(f"dry run: {len(sample)} requests would be built; nothing was sent or written ({out})")
        return

    # ---- state
    out.mkdir(parents=True, exist_ok=True)
    run_file, batches_file, raw_file = out / "run.json", out / "batches.json", out / "raw_responses.jsonl"
    if run_file.exists():
        old = json.loads(run_file.read_text())
        changed = [k for k in cfg if old.get(k) != cfg[k]]
        if changed:
            sys.exit(f"{out} was started with other settings ({', '.join(changed)}); use another --out")
    else:
        run_file.write_text(json.dumps({**cfg, "created": datetime.now().isoformat(timespec="seconds")}, indent=1))
    batches = json.loads(batches_file.read_text()) if batches_file.exists() else []

    import anthropic                                     # only needed from here on
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()

    # ---- collect earlier batches first, so their codes are not sent twice
    collected = {r["batch_id"] for r in read_jsonl(raw_file)}
    running = collect(client, out, [b["id"] for b in batches], collected, wait=not args.no_wait)
    if running:
        print(f"{len(running)} earlier batch(es) still running; rerun later to collect them")
        return

    latest = latest_results(read_jsonl(raw_file))
    done = set()
    for cn8, r in latest.items():
        if r["result_type"] == "succeeded":
            flagged = parse_answer(r["message"], labels)["flag"] is not None
            if not (flagged and args.retry_flagged):
                done.add(cn8)
    scope = sample.cn8 if args.limit is None else sample.cn8.iloc[: args.limit]   # --limit: the first N codes
    todo = [c for c in scope if c not in done]

    # ---- submit
    if todo:
        print(f"{len(done)} codes already answered; {len(todo)} to send "
              f"(roughly ${len(todo) * 0.003:.2f} at the v2 run's cost of ~$0.003 per code)")
        if not args.yes and input("submit this batch? [y/N] ").strip().lower() != "y":
            sys.exit("not submitted")
        requests = [Request(custom_id=c, params=MessageCreateParamsNonStreaming(
                        **request_params(cfg, codebook, schema, c, descriptions[c]))) for c in todo]
        try:
            batch = client.messages.batches.create(requests=requests)
        except anthropic.AuthenticationError:
            sys.exit("the API rejected the key: set ANTHROPIC_API_KEY to a valid key")
        batches.append({"id": batch.id, "n": len(todo), "created": datetime.now().isoformat(timespec="seconds")})
        batches_file.write_text(json.dumps(batches, indent=1))
        print(f"submitted batch {batch.id} with {len(todo)} requests", flush=True)
        if args.no_wait:
            print("rerun the same command later to collect the results")
            return
        collect(client, out, [batch.id], collected, wait=True)
    else:
        print("nothing to send: every code" + (f" of the first {args.limit}" if args.limit is not None else "")
              + " has an answer")

    # ---- labels.csv
    latest = latest_results(read_jsonl(raw_file))
    rows, cost = [], 0.0
    for r in read_jsonl(raw_file):
        if r["result_type"] == "succeeded":
            cost += usage_cost(r["message"].get("usage", {}))
    for cn8 in sample.cn8:
        r = latest.get(cn8)
        if r is None:
            parsed = {"flag": "not_sent"}
        elif r["result_type"] != "succeeded":
            parsed = {"flag": r["result_type"]}
        else:
            parsed = parse_answer(r["message"], labels)
        rows.append({"cn8": cn8, "description": descriptions[cn8], **parsed})
    table = pd.DataFrame(rows)
    extra = [c for c in sample.columns if c != "cn8"]                  # e.g. stratum, weight
    table = table.merge(sample, on="cn8", how="left")[["cn8", "description", *extra, "label", "category", "level",
                                                         "reason", "llm_description", "flag"]]
    table["category"] = table.category.astype("Int64")
    for k in ("model", "effort", "codebook", "codebook_sha256"):
        table[k] = cfg[k]
    table.to_csv(out / "labels.csv", index=False)

    ok = table.flag.isna()
    print(f"\nwrote {out / 'labels.csv'}: {ok.sum()} of {len(table)} codes labelled")
    print("flags:", table.flag.value_counts(dropna=False).to_dict())
    print("levels:", table.level.value_counts().reindex(LEVELS[::-1]).dropna().astype(int).to_dict())
    print(f"cost of all answers so far, at batch prices: ${cost:.2f}")


if __name__ == "__main__":
    main()
