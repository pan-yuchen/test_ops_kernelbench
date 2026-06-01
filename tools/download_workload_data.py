#!/usr/bin/env python3
"""Download safetensors workload data from HuggingFace.

Downloads the blob/workloads/ directory from the flashinfer-ai/flashinfer-trace
dataset to the local flashinfer-bench-main/flashinfer_trace/ directory.

Usage:
    python tools/download_workload_data.py
    python tools/download_workload_data.py --dry-run
"""

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AGENT_BENCH_DIR = SCRIPT_DIR.parent
FLASHINFER_BENCH_ROOT = AGENT_BENCH_DIR.parent / "flashinfer-bench-main"
FLASHINFER_TRACE_ROOT = FLASHINFER_BENCH_ROOT / "flashinfer_trace"
WORKLOADS_DIR = FLASHINFER_TRACE_ROOT / "workloads"

REPO_ID = "flashinfer-ai/flashinfer-trace"
REPO_TYPE = "dataset"


def collect_safetensors_paths() -> set[str]:
    """Scan all workload jsonl files and collect unique safetensors paths."""
    paths = set()
    for jsonl_file in WORKLOADS_DIR.rglob("*.jsonl"):
        with open(jsonl_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                workload = entry.get("workload", {})
                inputs = workload.get("inputs", {})
                for input_spec in inputs.values():
                    if isinstance(input_spec, dict) and input_spec.get("type") == "safetensors":
                        path = input_spec.get("path", "")
                        if path:
                            # Normalize: remove leading "./"
                            paths.add(path.lstrip("./"))
    return paths


def download_files(paths: set[str], dry_run: bool = False):
    """Download safetensors files from HuggingFace."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Error: huggingface_hub package required. Install: pip install huggingface_hub")
        sys.exit(1)

    dest_root = FLASHINFER_TRACE_ROOT
    total = len(paths)
    print(f"Total safetensors files to download: {total}")

    if dry_run:
        for p in sorted(paths):
            dest = dest_root / p
            status = "EXISTS" if dest.exists() else "MISSING"
            print(f"  [{status}] {p}")
        existing = sum(1 for p in paths if (dest_root / p).exists())
        print(f"\nExisting: {existing}/{total}, Need download: {total - existing}")
        return

    downloaded = 0
    skipped = 0
    failed = 0

    for i, rel_path in enumerate(sorted(paths), 1):
        dest = dest_root / rel_path
        if dest.exists():
            skipped += 1
            continue

        print(f"[{i}/{total}] Downloading {rel_path}...")
        dest.parent.mkdir(parents=True, exist_ok=True)

        try:
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=rel_path,
                repo_type=REPO_TYPE,
                local_dir=str(dest_root),
            )
            downloaded += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            failed += 1

    print(f"\nDone. Downloaded: {downloaded}, Skipped (existing): {skipped}, Failed: {failed}")


def main():
    parser = argparse.ArgumentParser(description="Download workload safetensors from HuggingFace")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show what would be downloaded",
    )
    args = parser.parse_args()

    if not WORKLOADS_DIR.exists():
        print(f"Error: Workloads directory not found: {WORKLOADS_DIR}")
        sys.exit(1)

    print(f"Scanning workload files in: {WORKLOADS_DIR}")
    paths = collect_safetensors_paths()

    if not paths:
        print("No safetensors paths found in workload files.")
        return

    print(f"Found {len(paths)} unique safetensors files referenced in workloads")
    download_files(paths, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
