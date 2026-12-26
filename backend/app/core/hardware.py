"""Screen hardware and libraries. Loads no model and installs nothing.

Runs with only the standard library; uses psutil and torch when present.
Nothing reported here is verified execution: only a real run can do that.
"""
import argparse
import csv
import ctypes
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

LIBRARIES = ["torch", "transformers", "accelerate", "bitsandbytes", "vllm",
             "flash-attn", "safetensors", "tokenizers", "fastapi", "streamlit"]
GB = 1024**3


def library_versions():
    found = {}
    for name in LIBRARIES:
        try:
            found[name] = md.version(name)
        except md.PackageNotFoundError:
            found[name] = None
    return found


def _windows_ram():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
            (n, ctypes.c_uint64) for n in (
                "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullTotalPhys, status.ullAvailPhys


def system_ram_gb(system=None):
    """Return {'total': GB, 'available': GB or None}."""
    total = available = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, available = vm.total, vm.available
    except ImportError:
        try:
            if (system or platform.system()) == "Windows":
                total, available = _windows_ram() or (None, None)
            else:
                total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            pass
    return {"total": round(total / GB, 1) if total else None,
            "available": round(available / GB, 1) if available else None}


def disk_gb(path):
    """Space on the drive holding `path`, which does not need to exist yet."""
    target = Path(path).expanduser().resolve()
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    shown = str(target).replace(str(Path.home()), "~")  # keep the username out of reports
    try:
        usage = shutil.disk_usage(probe)
    except OSError as exc:
        return {"path": shown, "error": exc.strerror}
    return {"path": shown, "free": round(usage.free / GB, 1), "total": round(usage.total / GB, 1)}


def model_cache_dir():
    """Where Hugging Face will download models (often C: on Windows)."""
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    return os.path.join(os.environ.get("HF_HOME", "~/.cache/huggingface"), "hub")


def _run(args):
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def nvidia_smi():
    """Driver's view of the GPUs. Works without PyTorch."""
    fields = ["name", "memory.total", "memory.free", "driver_version", "compute_cap"]
    for wanted in (fields, fields[:-1]):  # older drivers lack compute_cap
        out = _run(["nvidia-smi", "--query-gpu=" + ",".join(wanted),
                    "--format=csv,noheader,nounits"])
        if out:
            break
    else:
        return {"gpus": [], "driver": None, "max_cuda": None}
    gpus, driver = [], None
    for row in csv.reader(out.strip().splitlines(), skipinitialspace=True):
        info = dict(zip(wanted, row))
        driver = info["driver_version"]
        cap = re.match(r"(\d+)\.(\d+)", info.get("compute_cap", ""))
        gpus.append({"name": info["name"],
                     "memory_gb": _mib(info["memory.total"]),
                     "free_gb": _mib(info["memory.free"]),
                     "compute_capability": [int(cap[1]), int(cap[2])] if cap else None})
    header = re.search(r"CUDA[ \w]*Version:\s*([\d.]+)", _run(["nvidia-smi"]) or "")
    return {"gpus": gpus, "driver": driver, "max_cuda": header[1] if header else None}


def _mib(text):
    try:
        return round(float(text) / 1024, 2)
    except ValueError:
        return None  # e.g. "[N/A]"


def torch_info():
    info = {"gpus": [], "cuda_build": None, "error": None}
    try:
        import torch
        info["cuda_build"] = torch.version.cuda
        if not torch.cuda.is_available():
            info["error"] = "PyTorch cannot use CUDA (CPU-only build or driver mismatch)"
            return info
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            info["gpus"].append({"name": p.name, "memory_gb": round(total / GB, 2),
                                 "free_gb": round(free / GB, 2),
                                 "compute_capability": [p.major, p.minor]})
    except ImportError:
        info["error"] = "PyTorch is not installed"
    except Exception as exc:  # broken installs and drivers raise various types
        info["error"] = str(exc)
    return info


def _version(text):
    return tuple(int(n) for n in re.findall(r"\d+", text.split("+")[0])[:3])


def assess(gpus, libs, system="Linux", python="3.12"):
    """Screen prerequisites. gpus=None means GPU presence could not be determined."""
    def result(status, reason):
        return {"status": status, "reason": reason, "verified": False}

    def need(packages, min_gpus=0, min_cc=None, linux=False):
        if linux and system != "Linux":
            return result("blocked", "vLLM needs Linux (use Colab or WSL2)")
        if _version(python) < (3, 11):
            return result("blocked", "Python 3.11 or newer is required")
        if min_gpus:
            if gpus is None:
                return result("unknown", "Could not determine whether a GPU is present")
            if len(gpus) < min_gpus:
                return result("blocked", f"Needs {min_gpus} NVIDIA GPU(s), found {len(gpus)}")
        if min_cc:
            cc = gpus[0]["compute_capability"]
            if cc is None:
                return result("unknown", "GPU compute capability not reported")
            if tuple(cc) < min_cc:
                return result("blocked", "Needs compute capability %d.%d, found %d.%d" % (*min_cc, *cc))
        missing = [p for p in packages if not libs.get(p)]
        if missing:
            return result("missing_dependency", "Not installed here: " + ", ".join(missing))
        if "transformers" in packages and _version(libs["torch"]) < (2, 6):
            return result("missing_dependency", "Upgrade torch to 2.6 or newer")
        note = "" if gpus else " (CPU only: expect slow runs)"
        return result("prerequisites_met", "Not yet run" + note)

    hf = ("torch", "transformers")
    return {
        "kv_cache": need(hf),
        "paged_attention": need(("vllm",), 1, (7, 5), linux=True),
        "quantization": need(hf + ("accelerate", "bitsandbytes"), 1),
        "flash_attention": need(hf + ("flash-attn",), 1, (8, 0)),
        "speculative_decoding": need(hf),
        "sliding_window": need(hf),
        "continuous_batching": need(("vllm",), 1, (7, 5), linux=True),
        "mixture_of_experts": need(hf + ("accelerate",), 1),
        "tensor_parallelism": need(("vllm",), 2, (7, 5), linux=True),
    }


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def collect():
    torch = torch_info()
    smi = nvidia_smi()
    libs = library_versions()
    gpus = torch["gpus"] or smi["gpus"]
    if not gpus and not libs["torch"] and shutil.which("nvidia-smi"):
        gpus = None  # a driver tool exists but told us nothing
    system, python = platform.system(), platform.python_version()
    return {
        "os": platform.platform(),
        "python": python,
        "cpu": cpu_name(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": system_ram_gb(),
        "disk_gb": {"project": disk_gb("."), "model_cache": disk_gb(model_cache_dir())},
        "torch": torch,
        "nvidia_smi": smi,
        "libraries": libs,
        "techniques": assess(gpus, libs, system, python),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="also save the report to this JSON file")
    args = parser.parse_args()
    text = json.dumps(collect(), indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
