#!/usr/bin/env python3
"""Run the official ACE-Step Python profile and preserve its generated audio.

Usage: acestep_benchmark_inference.bat OUTPUT_DIR [profile_inference.py arguments...]

Use a fresh OUTPUT_DIR for every run. Pass options such as --mode profile,
--device cuda|cpu, --example acestep-golden-v1.json, --duration, --seed,
and --no-warmup directly to the pinned official profiler. Generated audio is
preserved, and each run records revision, configuration, environment, and
artifact hashes beside the audio.
"""

from __future__ import annotations

import os
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(
            "usage: acestep_benchmark_inference.bat OUTPUT_DIR PROFILE_ARGS..."
        )

    output = Path(sys.argv[1]).resolve()
    project = Path(os.environ["ACE_STEP_PYTHON_ROOT"]).resolve()
    profile = project / "profile_inference.py"
    if not profile.is_file():
        raise SystemExit(f"Official profiler not found: {profile}")
    if output.exists():
        if not output.is_dir() or any(output.iterdir()):
            raise SystemExit(f"OUTPUT_DIR must be a new or empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started_at_utc = datetime.now(timezone.utc).isoformat()

    sys.path.insert(0, str(project))
    os.chdir(project)
    import profile_inference

    def preserve_profile_output(source: str) -> None:
        shutil.copytree(source, output, dirs_exist_ok=True)

    profile_inference._cleanup_dir = preserve_profile_output
    sys.argv = [str(profile), *sys.argv[2:]]
    profile_inference.main()

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def git_revision(path: Path) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-C", str(path), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    args = sys.argv[1:]
    example_name = next(
        (args[index + 1] for index, value in enumerate(args[:-1]) if value == "--example"),
        None,
    )
    example_path = project / "examples" / "text2music" / example_name if example_name else None
    audio_files = [
        {
            "path": str(path.relative_to(output)),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "benchmark-run.json"
    ]
    if not audio_files:
        raise RuntimeError("The official profiler returned without a preserved audio artifact")
    try:
        import torch

        torch_info = {"version": torch.__version__, "cuda_runtime": torch.version.cuda}
        if torch.cuda.is_available():
            torch_info["cuda_device"] = torch.cuda.get_device_name(0)
            torch_info["cuda_device_total_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except Exception as error:  # profiler import already succeeded; keep metadata best-effort
        torch_info = {"error": str(error)}

    metadata = {
        "schema_version": 1,
        "started_at_utc": started_at_utc,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "reference_project": str(project),
        "reference_git_revision": git_revision(project),
        "benchmark_workspace_revision": git_revision(project.parent.parent),
        "profile_arguments": args,
        "example": (
            {
                "name": example_name,
                "sha256": sha256(example_path) if example_path and example_path.is_file() else None,
            }
            if example_name
            else None
        ),
        "torch": torch_info,
        "audio_outputs": audio_files,
    }
    (output / "benchmark-run.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

if __name__ == "__main__":
    main()
