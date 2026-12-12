#!/usr/bin/env python3
"""Download the confirmed official ACE-Step 1.5 Python model repositories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from huggingface_hub import HfApi, snapshot_download
except ImportError:
    print("[ERROR] huggingface_hub is required. Run acestep_download_models_py.bat.", file=sys.stderr)
    raise SystemExit(2)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / ".models" / "py"

# These repositories are published by the official ACE-Step Hugging Face account.
# The core snapshot contains the default turbo/LM/encoder/VAE stack.
REPOSITORIES = {
    "core": "ACE-Step/Ace-Step1.5",
    "dit-base": "ACE-Step/acestep-v15-base",
    "dit-sft": "ACE-Step/acestep-v15-sft",
    "dit-shift1": "ACE-Step/acestep-v15-turbo-shift1",
    "dit-shift3": "ACE-Step/acestep-v15-turbo-shift3",
    "dit-continuous": "ACE-Step/acestep-v15-turbo-continuous",
    "dit-xl-base": "ACE-Step/acestep-v15-xl-base",
    "dit-xl-sft": "ACE-Step/acestep-v15-xl-sft",
    "dit-xl-turbo": "ACE-Step/acestep-v15-xl-turbo",
    "diffusers-xl-base": "ACE-Step/acestep-v15-xl-base-diffusers",
    "diffusers-xl-sft": "ACE-Step/acestep-v15-xl-sft-diffusers",
    "diffusers-xl-turbo": "ACE-Step/acestep-v15-xl-turbo-diffusers",
    "lm-0.6B": "ACE-Step/acestep-5Hz-lm-0.6B",
    "lm-4B": "ACE-Step/acestep-5Hz-lm-4B",
    "captioner": "ACE-Step/acestep-captioner",
    "transcriber": "ACE-Step/acestep-transcriber",
    "vae-stable-audio": "ACE-Step/ace-step-v1.5-1d-vae-stable-audio-format",
    "lora-chinese-new-year": "ACE-Step/ACE-Step-v1.5-chinese-new-year-LoRA",
    # Legacy v1 adapter retained for experiments; not part of the 1.5 runtime baseline.
    "lora-chinese-rap-experimental": "ACE-Step/ACE-Step-v1-chinese-rap-LoRA",
}


def repository_files(repo_id: str) -> list[str]:
    return sorted(HfApi().list_repo_files(repo_id=repo_id, repo_type="model"))


def selected_repositories(model: str) -> list[tuple[str, str]]:
    if model == "all":
        return list(REPOSITORIES.items())
    return [(model, REPOSITORIES[model])]


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official ACE-Step 1.5 Python models.")
    parser.add_argument(
        "--model",
        choices=(*REPOSITORIES, "all"),
        default="all",
        help="Official repository to download (default: all)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output root (default: ./.models/py)")
    parser.add_argument("--force", action="store_true", help="Redownload files instead of reusing local snapshots")
    parser.add_argument("--list", action="store_true", help="List official repositories and files without downloading")
    args = parser.parse_args()

    output_dir = args.output.resolve()
    print(f"Output: {output_dir}")
    print(f"Selection: {args.model}")

    try:
        repositories = selected_repositories(args.model)
    except KeyError:
        print(f"[ERROR] Unknown model selection: {args.model}", file=sys.stderr)
        return 1

    failures = 0
    for name, repo_id in repositories:
        print(f"\n[{name}] {repo_id}")
        try:
            files = repository_files(repo_id)
        except Exception as error:
            print(f"[ERROR] Could not inspect {repo_id}: {error}", file=sys.stderr)
            failures += 1
            continue

        print(f"Found {len(files)} file(s).")
        for path in files:
            print(f"  {path}")

        if args.list:
            continue

        target_dir = output_dir / name
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                local_dir=target_dir,
                force_download=args.force,
            )
            print(f"[OK] {target_dir}")
        except Exception as error:
            print(f"[ERROR] Download failed for {repo_id}: {error}", file=sys.stderr)
            failures += 1

    if failures:
        print(f"[ERROR] {failures} repository operation(s) failed.", file=sys.stderr)
        return 1
    if args.list:
        print("\n[SUCCESS] Official repository listing completed; no files were downloaded.")
    else:
        print(f"\n[SUCCESS] Official Python models are available in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
