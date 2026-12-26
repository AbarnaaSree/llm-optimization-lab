"""Unit tests with fake hardware and fake OS calls. No model is run."""
import ctypes
import sys
from types import SimpleNamespace

from app.core import hardware

ALL = {name: "9.0" for name in hardware.LIBRARIES}
T4 = {"compute_capability": [7, 5]}
A100 = {"compute_capability": [8, 0]}


def status(technique, gpus, libs=ALL, **kw):
    return hardware.assess(gpus, libs, **kw)[technique]["status"]


def test_flash_attention_depends_on_compute_capability():
    assert status("flash_attention", [T4]) == "blocked"
    assert status("flash_attention", [A100]) == "prerequisites_met"


def test_missing_library_is_not_a_hardware_block():
    assert status("flash_attention", [A100], {**ALL, "torch": None}) == "missing_dependency"


def test_undetermined_gpu_is_unknown():
    assert status("quantization", None) == "unknown"


def test_vllm_is_blocked_on_native_windows():
    assert status("paged_attention", [A100], system="Windows") == "blocked"


def test_tensor_parallelism_needs_two_gpus():
    assert status("tensor_parallelism", [T4]) == "blocked"
    assert status("tensor_parallelism", [T4, T4]) == "prerequisites_met"


def test_old_torch_and_old_python_are_reported():
    assert status("kv_cache", [], {**ALL, "torch": "2.5.1+cu121"}) == "missing_dependency"
    assert status("kv_cache", [], python="3.10.4") == "blocked"


def test_nothing_is_ever_marked_verified():
    assert not any(t["verified"] for t in hardware.assess([A100, A100], ALL).values())


def test_windows_ram_without_psutil(monkeypatch):
    def fake_status(ref):
        ref._obj.ullTotalPhys, ref._obj.ullAvailPhys = 16 * hardware.GB, 6 * hardware.GB
        return 1

    kernel32 = SimpleNamespace(GlobalMemoryStatusEx=fake_status)
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel32), raising=False)
    assert hardware.system_ram_gb("Windows") == {"total": 16.0, "available": 6.0}


def test_disk_space_for_folder_that_does_not_exist_yet(tmp_path):
    assert hardware.disk_gb(tmp_path / "not" / "there")["total"] > 0


def test_nvidia_smi_parsing(monkeypatch):
    def fake_run(args):
        if len(args) == 1:
            return "Driver Version: 1.0   CUDA Version: 13.0"
        return "Tesla T4, 15360, 15000, 1.0, 7.5\n"

    monkeypatch.setattr(hardware, "_run", fake_run)
    smi = hardware.nvidia_smi()
    assert smi["max_cuda"] == "13.0"
    assert smi["gpus"][0]["memory_gb"] == 15.0
    assert smi["gpus"][0]["compute_capability"] == [7, 5]


def test_collect_runs_on_any_machine():
    assert len(hardware.collect()["techniques"]) == 9
