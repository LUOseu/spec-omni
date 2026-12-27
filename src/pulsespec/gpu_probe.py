"""Linux helpers for short, isolated single-GPU service measurements."""

import json
import os
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def status(index):
    def query(fields):
        return subprocess.check_output(
            ["nvidia-smi", f"--id={index}", f"--query-{fields}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()

    line = query("gpu=index,uuid,memory.total,memory.used,utilization.gpu")
    physical, uuid, total, used, util = map(str.strip, line.split(","))
    if int(physical) != index or not uuid.startswith("GPU-"):
        raise RuntimeError("could not identify requested device")
    pids = []
    for line in query("compute-apps=gpu_uuid,pid").splitlines():
        device, pid = map(str.strip, line.split(","))
        if device == uuid:
            pids.append(int(pid))
    return uuid, int(total), int(used), int(util), pids


def idle(index, minimum=0):
    uuid, total, used, util, pids = status(index)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not {str(index), uuid}.intersection(visible.split(",")):
        raise RuntimeError("GPU is not visible to this process")
    if pids or used >= 200 or util >= 5 or total < minimum:
        raise RuntimeError("GPU occupied or below requested capacity")
    return uuid


def belongs_to(pid, root):
    """Match the server and its descendants. Count inaccessible PIDs as unknown."""
    seen = set()
    while pid > 0 and pid not in seen:
        if pid == root:
            return True
        seen.add(pid)
        try:
            # The executable name may itself contain spaces and closing parentheses.
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, UnicodeError, IndexError, ValueError):
            return False
    return False


def sample(index, expected, root):
    uuid, _, used, util, pids = status(index)
    if uuid != expected:
        raise RuntimeError("device changed during measurement")
    workers = sum(belongs_to(pid, root) for pid in pids)
    return dict(used_mib=used, util_pct=util, foreign=len(pids) - workers, workers=workers)


class Monitor:
    def __init__(self, process):
        self.process = process
        self.phase = "startup"
        self.start = time.monotonic()
        self.error = None
        self.finished = threading.Event()

    def record(self, path, index, uuid):
        try:
            with path.open("x", encoding="utf-8") as file:
                while not self.finished.is_set():
                    phase = self.phase
                    result = sample(index, uuid, self.process.pid)
                    elapsed = round(1000 * (time.monotonic() - self.start))
                    file.write(json.dumps(dict(ms=elapsed, phase=phase, **result)) + "\n")
                    file.flush()
                    if result["foreign"]:
                        raise RuntimeError("shared GPU detected, exclude these timings")
                    self.finished.wait(0.5)
        except Exception as error:
            self.error = error

    def check(self):
        if self.error is not None:
            raise self.error
        if self.process.poll() is not None:
            raise RuntimeError("private server exited early, see server.log")


@contextmanager
def server(command, out, index, env, minimum=0):
    """Run a new server in a private process group, recording only aggregate telemetry."""
    with (out / "server.log").open("x") as log:
        uuid = idle(index, minimum)
        proc = subprocess.Popen(
            command,
            env=dict(env, CUDA_VISIBLE_DEVICES=uuid),
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        monitor = Monitor(proc)
        thread = threading.Thread(target=monitor.record, args=(out / "device.jsonl", index, uuid))
        try:
            thread.start()
            yield monitor
            monitor.check()
        finally:
            monitor.finished.set()
            try:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                proc.wait()
                if thread.ident is not None:
                    thread.join()
        if monitor.error is not None:
            raise monitor.error
