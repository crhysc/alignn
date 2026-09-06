#!/usr/bin/env python3
"""Turn a raw-candidates CSV into an AtomBench prediction CSV, no force field.

    python raw_from_candidates.py --candidates bench/nosym/raw_candidates.csv \
        --data-dir <split dir> --split test --output-csv bench/raw/pred.csv [--candidate 0]

``raw_candidates.csv`` is written by generate_benchmark.py --save-raw-candidates
and holds every sampled structure before prescreen or relaxation.  This picks
one candidate index per target (default 0, i.e. the first sample -- no energy
ranking, because ranking is the force field's opinion) and writes the
``id,target,prediction`` CSV that scripts/atombench/score.sh scores.  Diverged
candidates are skipped in favour of the next finite one for that target.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

csv.field_size_limit(10**8)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from alignn.inverse.data import compositions_from_split  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--candidate", type=int, default=0, help="candidate index to take per target")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N targets (match the --limit the candidates were generated with)")
    args = ap.parse_args()

    items = compositions_from_split(Path(args.data_dir) / f"{args.split}.json")
    if args.limit:
        items = items[: args.limit]
    targets = {it["material_id"]: it for it in items}
    chosen: dict[str, str] = {}
    fallback: dict[str, str] = {}
    n_div = 0
    with open(args.candidates, newline="") as fh:
        for row in csv.DictReader(fh):
            if int(row["diverged"]):
                n_div += 1
                continue
            if int(row["candidate"]) == args.candidate:
                chosen[row["id"]] = row["poscar"]
            fallback.setdefault(row["id"], row["poscar"])
    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_fb = 0
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "prediction"])
        for mid, it in targets.items():
            pred = chosen.get(mid)
            if pred is None:
                pred = fallback.get(mid)
                n_fb += 1
            if pred is None:
                print(f"no finite candidate for {mid}", file=sys.stderr)
                return 1
            w.writerow([mid, it["target_poscar"].replace("\n", r"\n"), pred])
    print(f"wrote {out}: {len(targets)} targets, candidate {args.candidate} "
          f"({n_fb} fell back to the first finite candidate; {n_div} diverged rows skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
