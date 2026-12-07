"""Run label_opus.py on every sample x codebook combination (by default 2 samples x 3 codebooks = 6 runs).

It works in two passes:

    1. submit   every combination is submitted as its own batch without waiting, so Anthropic
                processes all of them at the same time
    2. collect  every combination is run again: it waits for its batch, downloads the answers
                and writes outputs/labels/<sample>__<codebook>/labels.csv

The script asks once before submitting anything (skip with --yes). Like label_opus.py it is safe to
rerun: codes that already have an answer are never sent again, so after an interruption the same
command just carries on. Requests that errored are resent in the collect pass.

Usage (from the repository root, with ANTHROPIC_API_KEY set):
    python scripts/run_opus_all.py --dry-run          # check all prompts, no API calls
    python scripts/run_opus_all.py --limit 20         # small paid test: 20 codes per run
    python scripts/run_opus_all.py                    # the full runs
    python scripts/run_opus_all.py --submit-only      # submit and exit; rerun later to collect
"""
import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
LABEL_SCRIPT = SCRIPTS / "label_opus.py"
DEFAULT_SAMPLES = [REPO / "outputs" / "samples" / "random_n1000_seed2026.csv",
                   REPO / "outputs" / "samples" / "waugh_oversample_n1000_seed2026.csv"]
DEFAULT_CODEBOOKS = [SCRIPTS / "codebook_v3.md", SCRIPTS / "codebook_v5.md", SCRIPTS / "codebook_v6.md"]


def run(sample: Path, codebook: Path, extra: list[str]) -> int:
    cmd = [sys.executable, str(LABEL_SCRIPT), "--sample", str(sample), "--codebook", str(codebook), *extra]
    print(f"\n=== {sample.stem} x {codebook.stem}", flush=True)
    return subprocess.run(cmd).returncode


def main() -> None:
    p = argparse.ArgumentParser(description="Run label_opus.py on every sample x codebook combination.")
    p.add_argument("--samples", type=Path, nargs="+", default=DEFAULT_SAMPLES,
                   help="sample CSVs (default: the random and the Waugh-oversampled sample, n=1000, seed 2026)")
    p.add_argument("--codebooks", type=Path, nargs="+", default=DEFAULT_CODEBOOKS,
                   help="codebook files (default: scripts/codebook_v3.md, v5 and v6)")
    p.add_argument("--limit", type=int, default=None,
                   help="only label the first N codes of each sample (for a test)")
    p.add_argument("--submit-only", action="store_true", help="only submit; rerun later to collect the results")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation before submitting")
    p.add_argument("--dry-run", action="store_true", help="build all prompts without calling the API")
    args = p.parse_args()

    missing = [str(f) for f in [*args.samples, *args.codebooks] if not f.exists()]
    if missing:
        sys.exit("missing input files:\n  " + "\n  ".join(missing) +
                 "\n(create the samples with sample_random.py and sample_waugh_oversample.py)")
    combos = [(s, c) for s in args.samples for c in args.codebooks]
    limit = ["--limit", str(args.limit)] if args.limit is not None else []

    if args.dry_run:
        failed = [f"{s.stem} x {c.stem}" for s, c in combos if run(s, c, ["--dry-run"]) != 0]
        print(f"\ndry run of {len(combos)} combinations: " + (f"FAILED {failed}" if failed else "all fine"))
        sys.exit(1 if failed else 0)

    per_run = f"up to {args.limit}" if args.limit is not None else "all"
    print(f"{len(combos)} runs, {per_run} codes each (codes already answered are skipped):")
    for s, c in combos:
        print(f"  {s.name}  x  {c.name}")
    if not args.yes and input("submit these batches? [y/N] ").strip().lower() != "y":
        sys.exit("nothing submitted")

    print("\n##### pass 1: submit")
    failed = [f"{s.stem} x {c.stem}" for s, c in combos if run(s, c, ["--yes", "--no-wait", *limit]) != 0]
    if args.submit_only:
        print("\nsubmitted; run the same command without --submit-only later to collect the results")
    else:
        print("\n##### pass 2: collect (waits for each batch)")
        failed += [f"{s.stem} x {c.stem} (collect)" for s, c in combos if run(s, c, ["--yes", *limit]) != 0]
    if failed:
        sys.exit(f"\n{len(failed)} run(s) failed: {failed}")
    print("\ndone" + ("" if args.submit_only else ": labels.csv written for every combination in outputs/labels/"))


if __name__ == "__main__":
    main()
