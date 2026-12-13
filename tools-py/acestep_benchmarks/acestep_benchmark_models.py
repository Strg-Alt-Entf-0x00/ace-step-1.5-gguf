#!/usr/bin/env python3
"""Measure end-to-end checkpoint conversion time and GGUF output inventory."""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONVERTER_DIRECTORY = PROJECT_ROOT / "tools-py" / "acestep_models_converter"
sys.path.insert(0, str(CONVERTER_DIRECTORY))

import gguf

import acestep_convert_models as converter


CONVERTER_PATH = CONVERTER_DIRECTORY / "acestep_convert_models.py"
DEFAULT_WORK_ROOT = PROJECT_ROOT / ".data" / "benchmarks" / ".work"


def command_output(arguments: list[str], timeout: int = 10) -> str | None:
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return (completed.stdout or completed.stderr).strip()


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


def build_configuration(cache_path: Path | None) -> dict[str, str] | None:
    if cache_path is None or not cache_path.is_file():
        return None
    wanted = {
        "CMAKE_BUILD_TYPE",
        "CMAKE_GENERATOR",
        "ACESTEP_USE_CUDA",
        "ACESTEP_USE_VULKAN",
        "ACESTEP_ENABLE_PROFILING",
    }
    found: dict[str, str] = {}
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("//") or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.split(":", 1)[0]
        if key in wanted:
            found[key] = value
    return found


def environment_info(cache_path: Path | None) -> dict:
    try:
        gguf_version = importlib.metadata.version("gguf")
    except importlib.metadata.PackageNotFoundError:
        gguf_version = "unknown"
    windows_cpu = command_output([
        "powershell",
        "-NoProfile",
        "-Command",
        "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
    ]) if os.name == "nt" else None
    gpu = command_output([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader",
    ])
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": windows_cpu or platform.processor() or platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "memory_total_bytes": total_memory_bytes(),
        "gpu_nvidia_smi": gpu,
        "cuda_compiler": command_output(["nvcc", "--version"]),
        "cmake": command_output(["cmake", "--version"]),
        "gguf_python_package": gguf_version,
        "ggml_revision": "v1.2.0",
        "build_configuration": build_configuration(cache_path),
    }


def parse_job(value: str, specs: dict[str, converter.ModelSpec]) -> tuple[converter.ModelSpec, str]:
    model_name, separator, quantization = value.partition(":")
    if not separator or model_name not in specs or quantization not in converter.QUANTIZATIONS:
        raise argparse.ArgumentTypeError(
            f"invalid job {value!r}; expected MODEL:bf16|q8_0|q4_k|q5_k|q6_k"
        )
    return specs[model_name], quantization


def inspect_output(path: Path) -> tuple[int, dict[str, int]]:
    reader = gguf.GGUFReader(str(path))
    tensor_types = Counter(tensor.tensor_type.name for tensor in reader.tensors)
    if not reader.tensors:
        raise ValueError(f"GGUF has no tensors: {path.name}")
    return len(reader.tensors), dict(sorted(tensor_types.items()))


def run_conversion(
    spec: converter.ModelSpec,
    quantization: str,
    repetition: int,
    input_root: Path,
    output_parent: Path,
    work_root: Path,
    keep_artifacts: bool,
    quantizer: Path | None,
) -> dict:
    source_files = converter.find_safetensors(input_root / spec.relative_path)
    source_bytes = sum(path.stat().st_size for path in source_files if path.is_file())
    output_name = f"{spec.name}-{quantization.upper()}.gguf"
    output_bytes = 0
    tensor_count = 0
    tensor_types: dict[str, int] = {}
    if keep_artifacts:
        run_directory = output_parent / f"{spec.name}-{quantization}-run-{repetition}"
        run_directory.mkdir(parents=True, exist_ok=False)
        run_context = None
    else:
        run_context = tempfile.TemporaryDirectory(
            prefix=f"{spec.name}-{quantization}-",
            dir=work_root,
        )
        run_directory = Path(run_context.name)

    output_root = run_directory / "models"
    command = [
        sys.executable,
        str(CONVERTER_PATH),
        "--input",
        str(input_root),
        "--output",
        str(output_root),
        "--model",
        spec.name,
        "--quantization",
        quantization,
        "--force",
        "--profile",
    ]
    if quantizer is not None:
        command.extend(["--quantizer", str(quantizer)])

    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - started
        result = {
            "model": spec.name,
            "role": spec.role,
            "quantization": quantization,
            "repetition": repetition,
            "status": "ok" if completed.returncode == 0 else "failed",
            "elapsed_seconds": round(elapsed, 6),
            "gguf_writer_seconds": None,
            "native_quantizer_seconds": None,
            "converter_total_seconds": None,
            "source_shards": len(source_files),
            "checkpoint_bytes": source_bytes,
            "checkpoint_mib_per_second": (
                round(source_bytes / (1024 * 1024) / elapsed, 3) if elapsed else None
            ),
            "output_file": output_name,
            "output_bytes": output_bytes,
            "output_to_source_size_ratio": None,
            "output_mib_per_second": None,
            "tensor_count": tensor_count,
            "tensor_types": tensor_types,
            "error": None,
        }
        if completed.returncode != 0:
            error = (completed.stderr or completed.stdout).strip()
            result["error"] = error[-4000:] or f"converter exit code {completed.returncode}"
        else:
            timing = re.search(
                r"\[TIMING\].*writer_seconds=([0-9.]+), "
                r"native_quantizer_seconds=([0-9.]+), "
                r"total_seconds=([0-9.]+)",
                completed.stderr,
            )
            if timing:
                result["gguf_writer_seconds"] = float(timing.group(1))
                result["native_quantizer_seconds"] = float(timing.group(2))
                result["converter_total_seconds"] = float(timing.group(3))
            output_path = output_root / spec.role / output_name
            if not output_path.is_file():
                result["status"] = "failed"
                result["error"] = "converter returned success but the GGUF output is missing"
            else:
                output_bytes = output_path.stat().st_size
                tensor_count, tensor_types = inspect_output(output_path)
                result["output_bytes"] = output_bytes
                result["output_to_source_size_ratio"] = (
                    round(output_bytes / source_bytes, 4) if source_bytes else None
                )
                result["output_mib_per_second"] = (
                    round(output_bytes / (1024 * 1024) / elapsed, 3) if elapsed else None
                )
                result["tensor_count"] = tensor_count
                result["tensor_types"] = tensor_types
        return result
    except (OSError, ValueError, RuntimeError, struct.error, subprocess.SubprocessError) as exception:
        elapsed = time.perf_counter() - started
        return {
            "model": spec.name,
            "role": spec.role,
            "quantization": quantization,
            "repetition": repetition,
            "status": "failed",
            "elapsed_seconds": round(elapsed, 6),
            "gguf_writer_seconds": None,
            "native_quantizer_seconds": None,
            "converter_total_seconds": None,
            "source_shards": len(source_files),
            "checkpoint_bytes": source_bytes,
            "checkpoint_mib_per_second": None,
            "output_file": output_name,
            "output_bytes": 0,
            "output_to_source_size_ratio": None,
            "output_mib_per_second": None,
            "tensor_count": 0,
            "tensor_types": {},
            "error": str(exception),
        }
    finally:
        if run_context is not None:
            run_context.cleanup()


def compare_results(current: list[dict], baseline_path: Path) -> list[dict]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    old: dict[tuple[str, str], list[float]] = {}
    for item in baseline.get("results", []):
        if item.get("status") == "ok":
            key = (item["model"], item["quantization"])
            old.setdefault(key, []).append(float(item["elapsed_seconds"]))

    comparisons = []
    current_times: dict[tuple[str, str], list[float]] = {}
    for item in current:
        if item.get("status") == "ok":
            key = (item["model"], item["quantization"])
            current_times.setdefault(key, []).append(float(item["elapsed_seconds"]))
    for key, times in current_times.items():
        if key not in old:
            continue
        old_median = statistics.median(old[key])
        current_median = statistics.median(times)
        comparisons.append({
            "model": key[0],
            "quantization": key[1],
            "baseline_median_seconds": round(old_median, 6),
            "current_median_seconds": round(current_median, 6),
            "speedup": round(old_median / current_median, 4) if current_median else None,
            "change_percent": (
                round((old_median / current_median - 1) * 100, 2)
                if current_median else None
            ),
        })
    return comparisons


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark end-to-end GGUF conversion and save machine-readable results."
    )
    parser.add_argument("--input", type=Path, default=converter.DEFAULT_INPUT)
    parser.add_argument("--preset", choices=tuple(converter.PRESETS))
    parser.add_argument(
        "--job",
        action="append",
        default=[],
        metavar="MODEL:QUANTIZATION",
        help="Add a conversion job; may be repeated.",
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--build-cache", type=Path)
    parser.add_argument("--quantizer", type=Path)
    parser.add_argument("--keep-artifacts", action="store_true")
    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("--repetitions must be at least one")

    specs = {spec.name: spec for spec in converter.MODEL_SPECS}
    try:
        jobs = [
            (specs[model_name], quantization)
            for model_name, quantization in converter.PRESETS[args.preset]
        ] if args.preset else []
        jobs.extend(parse_job(value, specs) for value in args.job)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    if not jobs:
        jobs = [
            (specs[model_name], quantization)
            for model_name, quantization in converter.PRESETS["recommended"]
        ]

    results_path = args.results
    if results_path is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_UTC")
        results_path = PROJECT_ROOT / ".data" / "benchmarks" / f"{timestamp}_conversion.json"
        suffix = 1
        while results_path.exists():
            results_path = (
                PROJECT_ROOT
                / ".data"
                / "benchmarks"
                / f"{timestamp}_conversion_{suffix:02d}.json"
            )
            suffix += 1
    output_parent = results_path.parent.resolve()
    work_root = DEFAULT_WORK_ROOT.resolve()
    output_parent.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    artifact_root = output_parent
    if args.keep_artifacts:
        artifact_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_UTC")
        artifact_root = PROJECT_ROOT / ".data" / "benchmarks" / "runs" / (
            f"{artifact_timestamp}_conversion-artifacts"
        )
        suffix = 1
        while artifact_root.exists():
            artifact_root = (
                PROJECT_ROOT
                / ".data"
                / "benchmarks"
                / "runs"
                / f"{artifact_timestamp}_conversion-artifacts_{suffix:02d}"
            )
            suffix += 1
        artifact_root.mkdir(parents=True, exist_ok=False)
    input_root = args.input.resolve()
    build_cache = args.build_cache.resolve() if args.build_cache else None

    results = []
    for spec, quantization in jobs:
        for repetition in range(1, args.repetitions + 1):
            result = run_conversion(
                spec,
                quantization,
                repetition,
                input_root,
                artifact_root,
                work_root,
                args.keep_artifacts,
                args.quantizer.resolve() if args.quantizer else None,
            )
            results.append(result)
            print(
                f"[{result['status']}] {spec.name} {quantization}: "
                f"{result['elapsed_seconds']:.2f}s, "
                f"{result['checkpoint_mib_per_second'] or 0:.2f} MiB/s input, "
                f"writer {result['gguf_writer_seconds'] or 0:.2f}s, "
                f"native quantizer {result['native_quantizer_seconds'] or 0:.2f}s, "
                f"{result['output_bytes']:,} output bytes"
            )

    comparisons = compare_results(results, args.compare) if args.compare else []
    payload = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment_info(build_cache),
        "configuration": {
            "input_root_name": input_root.name,
            "repetitions": args.repetitions,
            "kept_artifacts": args.keep_artifacts,
            "artifacts_directory": artifact_root.name if args.keep_artifacts else None,
        },
        "results": results,
        "comparison": comparisons,
    }
    results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {results_path}")
    if comparisons:
        for item in comparisons:
            print(
                f"[compare] {item['model']} {item['quantization']}: "
                f"{item['speedup']:.3f}x ({item['change_percent']:+.2f}%)"
            )
    return 0 if all(item["status"] == "ok" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
