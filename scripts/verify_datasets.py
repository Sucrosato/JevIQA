#!/usr/bin/env python3
"""Verify 100% image path match between Data-DeQA-Score metas and image files."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def verify_datasets(deqa_root: str, datasets: list[str]) -> bool:
    all_ok = True
    for ds in datasets:
        ds_dir = os.path.join(deqa_root, ds)
        img_dir = os.path.join(ds_dir, "images")
        metas_dir = os.path.join(ds_dir, "metas")
        if not os.path.isdir(img_dir) or not os.path.isdir(metas_dir):
            print(f"[FAIL] {ds}: missing images/ or metas/ under {ds_dir}")
            all_ok = False
            continue
        n_files = sum(1 for f in os.listdir(img_dir) if os.path.isfile(os.path.join(img_dir, f)))
        print(f"=== {ds} (files in images/: {n_files}) ===")
        for meta_path in sorted(glob.glob(os.path.join(metas_dir, "*.json"))):
            name = os.path.basename(meta_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                total = len(data)
                missing = [item["image"] for item in data if not os.path.exists(os.path.join(deqa_root, item["image"]))]
                hit = total - len(missing)
                status = "OK" if not missing else "MISSING"
                print(f"  [{status}] {name}: {hit}/{total} ({hit * 100.0 / max(total, 1):.2f}%)")
                if missing:
                    all_ok = False
                    print(f"    sample missing: {missing[:5]}")
            elif isinstance(data, dict) and name == "mos.json":
                total = len(data)
                missing = [k for k in data if not os.path.exists(os.path.join(img_dir, k))]
                hit = total - len(missing)
                status = "OK" if not missing else "MISSING"
                print(f"  [{status}] {name}: {hit}/{total} ({hit * 100.0 / max(total, 1):.2f}%)")
                if missing:
                    all_ok = False
                    print(f"    sample missing: {missing[:5]}")
    return all_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deqa-root", default="/data/langqingqian/scrst/data/Data-DeQA-Score")
    parser.add_argument("--datasets", nargs="+", default=["KONIQ", "LIVE-WILD", "AGIQA3K", "KADID10K"])
    args = parser.parse_args()
    ok = verify_datasets(args.deqa_root, args.datasets)
    print(f"ALL_100_PERCENT: {ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
