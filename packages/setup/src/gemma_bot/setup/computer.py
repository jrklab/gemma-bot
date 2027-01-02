"""Step 1: is this computer enough, and for which models (docs/setup/computer.md, section 1)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

GIB = 1024**3
# computer.md section 1. A "16 GB" Linux laptop reports a little less than 16 (the kernel's share):
# the one tested, an HP with a Ryzen 7 4700U.
BOTH_MAC_GIB, BOTH_GPU_GIB = 32, 26
SMALL_RAM_GIB, SMALL_GPU_GIB = 14.5, 6


def _gpu_gib() -> float:
    """The largest NVIDIA GPU's memory, 0 without one."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return max(float(x) for x in out.split()) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def facts(folder: Path) -> dict:
    """What this computer has; `folder` is where the models go (or the nearest parent there is)."""
    at = folder
    while not at.exists():
        at = at.parent
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "memory_gib": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB,
        "gpu_gib": _gpu_gib() if platform.system() == "Linux" else 0.0,
        "disk_free_gib": shutil.disk_usage(at).free / GIB,
        "llama_server": shutil.which("llama-server"),
    }


def judge(f: dict) -> dict:
    """{"models": "both" | "small" | None, "problems": [...], "notes": [...]}: a problem stops the
    step, each with what to do about it; a note doesn't."""
    problems, notes, models = [], [], None
    mac = f["system"] == "Darwin"
    if f["system"] not in ("Darwin", "Linux"):
        problems.append("gemma-bot runs on macOS or Ubuntu, not on this system.")
    elif mac and f["machine"] != "arm64":
        problems.append("This Mac has an Intel processor. gemma-bot needs Apple Silicon (M1 or later).")
    elif (mac and f["memory_gib"] >= BOTH_MAC_GIB) or (not mac and f["gpu_gib"] >= BOTH_GPU_GIB):
        models = "both"
    elif f["memory_gib"] >= SMALL_RAM_GIB or f["gpu_gib"] >= SMALL_GPU_GIB:
        models = "small"
        if mac:
            notes.append("The small model should fit a 16 GB Mac, but we haven't tried one yet.")
        elif f["gpu_gib"] < SMALL_GPU_GIB:
            notes.append("No large enough NVIDIA graphics card found, so the model runs on the processor: it works, but slowly.")
    else:
        problems.append(f"This computer has {f['memory_gib']:.0f} GB of memory. The small model needs a 16 GB computer.")
    if not mac and f["system"] == "Linux":
        notes.append("On Ubuntu, picking has been tested. Calibrating the arm and placing haven't yet.")
    if not f["llama_server"]:
        problems.append("The program that runs Gemma (llama-server) isn't installed. Run install.sh again in Terminal"
                        + (", or: brew install llama.cpp" if mac else "") + ".")
    return {"models": models, "problems": problems, "notes": notes}
