"""Isolated Plant Simulation 13 COM session helpers (self-contained).

Requires the companion open-source bridge `psbridge`
(https://github.com/AmaneSuzuha000/PlantSimulationBridge) configured via
`PLANT_SIM_BRIDGE_ROOT` (or installed in the active Python environment).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

PROG_ID_13 = "Tecnomatix.PlantSimulation.RemoteControl.13.0"


def resolve_bridge_root(override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    env_val = os.environ.get("PLANT_SIM_BRIDGE_ROOT", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "PlantSimulationBridge").resolve()


def resolve_template_spp(override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    env_val = os.environ.get("PLANT_SIM_TEMPLATE_SPP", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return Path("Examples/3D/CarbodyProduction.spp")


def ensure_bridge_importable(bridge_root: Path | None = None) -> Path:
    """Import `psbridge` from `bridge_root` (if provided) or the active environment."""
    if bridge_root is not None and (bridge_root / "psbridge" / "__init__.py").is_file():
        s = str(bridge_root.resolve())
        if s not in sys.path:
            sys.path.insert(0, s)
    try:
        import psbridge  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "psbridge is required for live Plant Simulation COM automation. "
            "Clone https://github.com/AmaneSuzuha000/PlantSimulationBridge and set "
            "PLANT_SIM_BRIDGE_ROOT=/path/to/PlantSimulationBridge (or pip install -e it)."
        ) from exc
    return Path(psbridge.__file__).resolve()


@dataclass(frozen=True)
class ProcessSnapshot:
    pid: int
    name: str
    executable_path: str
    creation_date: str


class SessionIsolationError(RuntimeError):
    """Raised when exclusive COM session ownership cannot be guaranteed."""


def list_plantsim_processes() -> list[ProcessSnapshot]:
    """Query running PlantSimulation processes via PowerShell CIM (read-only)."""
    ps_cmd = (
        "Get-CimInstance Win32_Process -Filter \"Name LIKE 'PlantSimulation%.exe'\" "
        "| Select-Object ProcessId,Name,ExecutablePath,"
        "@{N='CreationDate';E={if($_.CreationDate){$_.CreationDate.ToString('o')}else{''}}} "
        "| ConvertTo-Json -Compress"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=15,
    )
    raw = (proc.stdout or "").strip()
    if not raw:
        return []
    data = json.loads(raw)
    if isinstance(data, dict):
        data = [data]
    return [
        ProcessSnapshot(
            pid=int(item["ProcessId"]),
            name=str(item.get("Name") or ""),
            executable_path=str(item.get("ExecutablePath") or ""),
            creation_date=str(item.get("CreationDate") or ""),
        )
        for item in data
    ]


def verify_new_owned_process(
    before: list[ProcessSnapshot],
    after: list[ProcessSnapshot],
    expected_exe_substr: str = "PlantSimulation13.exe",
) -> ProcessSnapshot:
    if before:
        raise SessionIsolationError(
            f"Refusing COM launch: {len(before)} existing PlantSimulation process(es) detected: "
            f"{[p.pid for p in before]}"
        )
    before_pids = {p.pid for p in before}
    spawned = [p for p in after if p.pid not in before_pids]
    if len(spawned) != 1:
        raise SessionIsolationError(
            f"Expected exactly 1 newly spawned PlantSimulation process, observed {len(spawned)}: {spawned}"
        )
    proc = spawned[0]
    if expected_exe_substr.lower() not in (proc.name + " " + proc.executable_path).lower():
        raise SessionIsolationError(f"Spawned process does not match {expected_exe_substr}: {proc}")
    return proc


def make_isolated_win32_backend(
    bridge_root: Path | None,
    model_root: Path,
    process_lister: Callable[[], list[ProcessSnapshot]] = list_plantsim_processes,
    dispatch_ex_fn: Callable[[str], Any] | None = None,
) -> Any:
    """Create a Win32ComBackend subclass enforcing strict new-instance DispatchEx isolation."""
    ensure_bridge_importable(bridge_root)
    from psbridge.com.win32 import Win32ComBackend  # noqa: PLC0415

    class IsolatedWin32ComBackend(Win32ComBackend):
        def __init__(self) -> None:
            super().__init__(
                prog_id=PROG_ID_13,
                visible=False,
                model_root=model_root,
                quit_on_disconnect=None,
                prefer_running_instance=False,
            )
            self.owned_process: ProcessSnapshot | None = None

        def _acquire_app(self, win32_client: Any) -> tuple[Any, bool]:
            before = process_lister()
            if before:
                raise SessionIsolationError(
                    f"Existing PlantSimulation session(s) active (PIDs {[p.pid for p in before]}); "
                    "aborting before COM dispatch to protect user sessions."
                )
            launcher = dispatch_ex_fn if dispatch_ex_fn is not None else win32_client.DispatchEx
            app = launcher(self._prog_id)
            after = process_lister()
            owned = verify_new_owned_process(before, after, expected_exe_substr="PlantSimulation13.exe")
            self.owned_process = owned
            return app, False

    return IsolatedWin32ComBackend()
