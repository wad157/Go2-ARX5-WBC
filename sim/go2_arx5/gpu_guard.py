"""Shared-GPU preflight checks. This module must not import Isaac/Omni."""

from __future__ import annotations

import os
import subprocess


class GpuError(RuntimeError):
    pass


def _run(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GpuError(f"failed to run {' '.join(command)}: {exc}") from exc


def _parse_csv(output: str) -> list[list[str]]:
    rows = []
    for line in output.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("no running processes"):
            continue
        rows.append([part.strip() for part in line.split(",")])
    return rows


def select_gpu(index: int, min_free_mib: int = 10_240, allow_busy: bool = False) -> dict:
    """Validate that physical GPU `index` is idle enough to use."""
    if index < 0:
        raise GpuError(f"invalid GPU index: {index}")

    gpu_rows = _parse_csv(
        _run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
        )
    )
    gpus = {}
    for row in gpu_rows:
        if len(row) != 5:
            continue
        gpu_index = int(row[0])
        gpus[gpu_index] = {
            "index": gpu_index,
            "uuid": row[1],
            "memory_used_mib": int(row[2]),
            "memory_total_mib": int(row[3]),
            "utilization_pct": int(row[4]),
        }

    if index not in gpus:
        raise GpuError(f"GPU {index} not found; available: {sorted(gpus)}")
    gpu = gpus[index]
    free_mib = gpu["memory_total_mib"] - gpu["memory_used_mib"]
    if free_mib < min_free_mib:
        raise GpuError(
            f"GPU {index} has only {free_mib} MiB free (need {min_free_mib} MiB); "
            "choose another GPU or stop if all are busy"
        )

    try:
        app_rows = _parse_csv(
            _run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid,used_memory",
                    "--format=csv,noheader,nounits",
                ]
            )
        )
    except GpuError:
        app_rows = []
        print("warning: could not query GPU compute processes; relying on memory preflight")

    busy = [row for row in app_rows if len(row) >= 3 and row[0] == gpu["uuid"]]
    if busy and not allow_busy:
        detail = ", ".join(f"pid {row[1]} ({row[2]} MiB)" for row in busy)
        raise GpuError(
            f"GPU {index} already has compute processes: {detail}. "
            "Pick an idle GPU or pass --allow-busy-gpu after confirming with the owner."
        )
    gpu["free_mib"] = free_mib
    gpu["compute_processes"] = busy
    return gpu


def activate(index: int) -> None:
    """Pin the process to one physical GPU before importing Isaac Sim."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        selected = [part.strip() for part in visible.split(",") if part.strip()]
        if selected != [str(index)]:
            raise GpuError(
                f"CUDA_VISIBLE_DEVICES={visible!r} conflicts with --gpu {index}; "
                "unset it or set it to the single chosen index"
            )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
