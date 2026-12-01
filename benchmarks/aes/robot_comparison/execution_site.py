"""Execution policy for the split-host robot comparison."""
import os
from contextlib import contextmanager
from pathlib import Path
import platform
import socket
import sys


REMOTE = "1110server2"
REMOTE_ENGINES = {"cad", "native", "nurbscontact", "reference", "mujoco", "drake",
                  "drake-region", "render", "prepare"}


def require_site(engine):
    name = engine.lower()
    if name == "recurdyn":
        if sys.platform != "win32":
            raise RuntimeError("RecurDyn requires the local Windows workstation.")
    elif name in REMOTE_ENGINES:
        if (sys.platform != "linux" or socket.gethostname().split(".")[0].lower() != REMOTE
                or "microsoft" in platform.release().lower()):
            raise RuntimeError(f"{engine} requires 1110-server2. No local execution.")
    else:
        raise ValueError(f"Unknown comparison engine: {engine}")


@contextmanager
def local_recurdyn_slot():
    """Hold a per-user Windows lock and constrain the child to one inherited CPU."""
    require_site("recurdyn")
    import msvcrt
    import psutil

    directory = Path(os.environ["LOCALAPPDATA"]) / "NurbsCONTACT"
    directory.mkdir(exist_ok=True)
    with (directory / "recurdyn.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another local RecurDyn comparison is active.") from exc
        # Catch a standalone solver left behind if a previous controller exited.
        for proc in psutil.process_iter(["name"]):
            name = (proc.info["name"] or "").lower()
            if name.startswith(("rdsolver", "recurdynsolver")):
                raise RuntimeError(f"Local solver is already active (PID {proc.pid}).")
        current = psutil.Process()
        cpus = current.cpu_affinity()
        current.cpu_affinity(cpus[:1])
        try:
            yield
        finally:
            current.cpu_affinity(cpus)
