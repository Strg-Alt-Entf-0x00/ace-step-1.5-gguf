#!/usr/bin/env python3
"""Run the official ACE-Step Python profile and preserve its generated audio.

Usage: acestep_benchmark_inference.bat RUN_LABEL [profile_inference.py arguments...]

Each run is saved to a new timestamped directory. Pass options such as --mode profile,
--device cuda|cpu, --example acestep-golden-v1.json, --duration, --seed,
and --no-warmup directly to the pinned official profiler. Generated audio is
preserved, and each run records revision, configuration, environment, and
artifact hashes beside the audio.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

PINNED_REFERENCE_REVISION = "ca1e85fe9430179831e6bc6be790c332190a3866"


def total_memory_bytes() -> int | None:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        return None
    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError):
            return None
    return None


def read_system_cpu_times() -> tuple[int, int, int]:
    class FileTime(ctypes.Structure):
        _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

    idle, kernel, user = FileTime(), FileTime(), FileTime()
    get_system_times = ctypes.WinDLL("kernel32", use_last_error=True).GetSystemTimes
    get_system_times.argtypes = [
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
    ]
    get_system_times.restype = ctypes.c_int
    if not get_system_times(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise ctypes.WinError(ctypes.get_last_error())

    def as_integer(value: FileTime) -> int:
        return (value.high << 32) | value.low

    return as_integer(idle), as_integer(kernel), as_integer(user)


def sample_system_cpu(
    stop: threading.Event,
    started_monotonic: float,
    samples: list[dict[str, object]],
    errors: list[str],
) -> None:
    if os.name != "nt":
        errors.append("UnsupportedPlatform")
        return
    try:
        previous = read_system_cpu_times()
        while not stop.wait(1.0):
            current = read_system_cpu_times()
            idle_delta = current[0] - previous[0]
            total_delta = (current[1] - previous[1]) + (current[2] - previous[2])
            if total_delta > 0:
                samples.append(
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "elapsed_seconds": round(time.monotonic() - started_monotonic, 3),
                        "utilization_percent": round(
                            100.0 * (1.0 - idle_delta / total_delta), 2
                        ),
                    }
                )
            previous = current
    except OSError as error:
        errors.append(type(error).__name__)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(
            "usage: acestep_benchmark_inference.bat RUN_LABEL PROFILE_ARGS..."
        )

    run_label = sys.argv[1]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", run_label):
        raise SystemExit("RUN_LABEL must contain only letters, numbers, dots, underscores, or hyphens")
    project = Path(os.environ["ACE_STEP_PYTHON_ROOT"]).resolve()
    project_root = Path(__file__).resolve().parents[2]
    profile = project / "profile_inference.py"
    if not profile.is_file():
        raise SystemExit("The pinned official profiler is not prepared; run the benchmark setup tool first.")

    def git_revision(path: Path) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-C", str(path), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    reference_revision = git_revision(project)
    if reference_revision != PINNED_REFERENCE_REVISION:
        raise SystemExit(
            "The reference checkout does not match the pinned benchmark revision "
            f"({PINNED_REFERENCE_REVISION})."
        )

    started = datetime.now(timezone.utc)
    timestamp = started.strftime("%Y-%m-%d_%H-%M-%S")
    runs_root = project_root / ".data" / "benchmarks" / "runs"
    requested_output = os.environ.get("ACE_STEP_BENCHMARK_RUN_DIR")
    if requested_output:
        output = Path(requested_output).resolve()
        if output.parent != runs_root.resolve():
            raise SystemExit("The requested output directory must be a direct child of the benchmark runs directory.")
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise SystemExit("The requested output directory must be new or empty.")
    else:
        output = runs_root / f"{timestamp}_python_{run_label}"
        suffix = 1
        while output.exists():
            output = runs_root / f"{timestamp}_python_{run_label}_{suffix:02d}"
            suffix += 1
    output.mkdir(parents=True, exist_ok=False)
    started_at_utc = started.isoformat()

    sys.path.insert(0, str(project))
    os.chdir(project)
    import profile_inference

    def preserve_profile_output(source: str) -> None:
        shutil.copytree(source, output, dirs_exist_ok=True)

    profile_inference._cleanup_dir = preserve_profile_output
    sys.argv = [str(profile), *sys.argv[2:]]
    system_cpu_samples: list[dict[str, object]] = []
    system_cpu_sampling_errors: list[str] = []
    cpu_stop = threading.Event()
    cpu_started = time.monotonic()
    cpu_sampler = threading.Thread(
        target=sample_system_cpu,
        args=(cpu_stop, cpu_started, system_cpu_samples, system_cpu_sampling_errors),
        name="system-cpu-sampler",
        daemon=True,
    )
    cpu_sampler.start()
    try:
        profile_inference.main()
    finally:
        cpu_stop.set()
        cpu_sampler.join(timeout=3)

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    args = sys.argv[1:]
    example_name = next(
        (args[index + 1] for index, value in enumerate(args[:-1]) if value == "--example"),
        None,
    )
    example_path = (
        (project / "examples" / "text2music" / example_name).resolve()
        if example_name
        else None
    )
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
        torch_info = {"error_type": type(error).__name__}

    try:
        gpu_info = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        gpu_info = {"error_type": type(error).__name__}

    sanitized_arguments = []
    redact_next = False
    path_flags = {"--config-path", "--output-dir", "--model-dir", "--example"}
    for argument in args:
        if redact_next:
            sanitized_arguments.append(Path(argument).name)
            redact_next = False
            continue
        sanitized_arguments.append(argument)
        if argument in path_flags:
            redact_next = True
        elif Path(argument).is_absolute():
            sanitized_arguments[-1] = "<local-path-omitted>"

    metadata = {
        "schema_version": 2,
        "started_at_utc": started_at_utc,
        "python_executable": Path(sys.executable).name,
        "python_version": sys.version,
        "host": {
            "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "memory_total_bytes": total_memory_bytes(),
            "gpu_nvidia_smi": gpu_info,
        },
        "system_cpu_utilization_pct_samples": system_cpu_samples,
        "system_cpu_sampling_errors": system_cpu_sampling_errors,
        "system_cpu_sampling_status": (
            "sampled"
            if system_cpu_samples
            else system_cpu_sampling_errors[0]
            if system_cpu_sampling_errors
            else "no_samples"
        ),
        "reference_project": project.name,
        "reference_git_revision": reference_revision,
        "benchmark_workspace_revision": git_revision(project.parent.parent),
        "run_label": run_label,
        "profile_arguments": sanitized_arguments,
        "example": (
            {
                "name": Path(example_name).name,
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
    print(f"Run artifacts: {output}")

if __name__ == "__main__":
    main()
