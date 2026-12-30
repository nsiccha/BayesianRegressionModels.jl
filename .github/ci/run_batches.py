"""Run one job from TestGroups.matrix. Each batch stays in one Julia process."""
from collections import deque
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import tomllib


# The two-process trial peaked at 4339 MiB per Julia across both arms.
# Allow for native builds and memory growth beyond the measured RSS.
MAX_MIB = 4352
HEADROOM_MIB = 4096
STOP_MIB = 2048


@dataclass(frozen=True)
class Batch:
    name: str
    files: tuple[str, ...]
    seconds: float = 0
    peak_mib: int = 0


def measurements(path):
    records = {}
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = tuple(row["files"].split("+"))
            seconds, peak = float(row["seconds"]), int(row["peak_mib"])
            if key in records or not 0 < seconds < math.inf or peak <= 0:
                raise ValueError(f"Invalid or repeated batch measurement: {row}")
            records[key] = seconds, peak
    return records


def plan(names, groups, records, profile, threads):
    # Julia already selected the groups and put partial groups in file order.
    # A changed group, or even a different subset, needs its own measurement.
    seen = set()
    eligible, serial, original = [], [], []
    for name in names:
        files = tuple(groups.get(name, name.split("+")))
        for file in files:
            if file in seen:
                raise ValueError(f"Repeated test file: {file}")
            seen.add(file)
        batch = Batch(name, files, *records.get(files, (0, 0)))
        original.append(batch)
        if profile == "models" and threads == 1 and 0 < batch.peak_mib <= MAX_MIB:
            eligible.append(batch)
        else:
            serial.append(batch)
    if not seen:
        raise ValueError("Empty test job")
    if len(eligible) < 2:
        return [], original
    # Give the next longest batch to whichever worker finishes first.
    eligible.sort(key=lambda b: b.seconds, reverse=True)
    return eligible, serial


def available_mib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("No MemAvailable reading on the Linux runner")


def resident_mib(child):
    # Credit only anonymous resident pages. File-backed pages may already
    # count towards MemAvailable. Without a reading, reserve the full peak.
    pid = getattr(child, "pid", None)
    if pid is not None:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) // 1024
        except OSError:  # The worker may have finished since poll().
            pass
    return 0


def report(batch, stream):
    """Forward the complete log once, retaining only the runner's receipts."""
    files = ["test/" + file for file in batch.files]
    expected = [f"queued {path}" for path in files]
    for path in files:
        expected.extend((f"start {path}", f"scope {path} full", f"passed {path}"))
    actual = []
    results = {path: [] for path in files}
    for line in stream:
        sys.stdout.write(line)
        if not line.startswith("TEST_FILE "):
            continue
        event = line.removeprefix("TEST_FILE ").rstrip("\r\n")
        timed = re.fullmatch(r"(passed|failed) (\S+) \d+(?:\.\d+)? s", event)
        if timed:
            state, path = timed.groups()
            results.setdefault(path, []).append(state)
            event = f"{state} {path}"
        elif event.startswith(("passed ", "failed ")):
            event = f"invalid timing: {event}"
        actual.append(event)
    if actual != expected:
        # A nonzero process or bad receipt never erases a sibling's result.
        print(f"\nInvalid or unsuccessful file sequence for {batch.name}: {actual}")
        for path, states in results.items():
            print(f"  {path}: {', '.join(states) or 'missing timed result'}")
        return False
    return True


def launch(command, batch, folder, output):
    detail = f" ({batch.seconds:g} s, {batch.peak_mib} MiB measured)" if batch.peak_mib else ""
    print(f"Starting batch {batch.name}{detail}")
    env = dict(os.environ, TMPDIR=folder, TMP=folder, TEMP=folder)
    return subprocess.Popen([*command, batch.name], env=env, stdout=output,
                            stderr=subprocess.STDOUT, text=True, errors="replace",
                            start_new_session=True)


def stop(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    child.wait()


def run_parallel(command, batches, root):
    pending = deque(batches)
    running = {}
    failed = []
    next_report = 0
    low = math.inf

    def finish(child):
        batch, folder = running.pop(child)
        print(f"::group::{batch.name} (exit {child.returncode})")
        with Path(folder.name, "test.log").open(errors="replace") as log:
            ok = report(batch, log)
        print("\n::endgroup::")
        folder.cleanup()
        if not ok or child.returncode:
            failed.append(batch.name)

    try:
        while pending or running:
            for child in list(running):
                if child.poll() is not None:
                    finish(child)
            # A survivor can still grow to its measured peak. Deduct only
            # memory already resident before the available-memory sample.
            growth = 0
            if pending and len(running) == 1:
                child, (other, _) = next(iter(running.items()))
                growth = max(0, other.peak_mib - resident_mib(child))
            free = available_mib()
            low = min(low, free)
            if free < STOP_MIB:
                raise RuntimeError(f"Runner memory reserve exhausted: {free} MiB available")
            while pending and len(running) < 2:
                if running and free < growth + pending[0].peak_mib + HEADROOM_MIB:
                    break
                batch = pending.popleft()
                folder = tempfile.TemporaryDirectory(dir=root)
                with Path(folder.name, "test.log").open("wb") as log:
                    child = launch(command, batch, folder.name, log)
                running[child] = batch, folder
                # Both launches on this tick share the same memory sample.
                growth = batch.peak_mib
            if running:
                if time.monotonic() >= next_report:
                    print("Running:", ", ".join(b.name for b, _ in running.values()),
                          f"({free} MiB available)")
                    next_report = time.monotonic() + 60
                time.sleep(0.5)
    finally:
        for child in running:
            stop(child)
        for child in list(running):
            finish(child)
        print(f"Minimum available memory during paired tests: {low} MiB")
    return failed


def run(command, eligible, serial, root):
    failed = []
    peaks = sorted((b.peak_mib for b in eligible), reverse=True)
    if eligible:
        free = available_mib()
        if free >= sum(peaks[:2]) + HEADROOM_MIB:
            failed.extend(run_parallel(command, eligible, root))
        else:
            print(f"Running serially with {free} MiB available")
            serial = eligible + serial

    # Keep live output for long serial batches, including unclassified groups.
    for batch in serial:
        with tempfile.TemporaryDirectory(dir=root) as folder:
            child = launch(command, batch, folder, subprocess.PIPE)
            try:
                with child.stdout:
                    ok = report(batch, child.stdout)
                code = child.wait()
            finally:
                stop(child)
            print(f"Batch {batch.name} exited {code}")
            if not ok or code:
                failed.append(batch.name)
    if failed:
        sys.exit("Failed batches: " + ", ".join(failed))


def cancel(signum, frame):
    # Unwind the worker cleanup blocks even when Actions sends SIGTERM.
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, cancel)
    with open("test/groups.toml", "rb") as stream:
        groups = tomllib.load(stream)["groups"]
    records = measurements(Path(__file__).with_name("parallel.tsv"))
    job = plan(os.environ["TEST_BATCHES"].split(), groups, records,
               os.environ["BRM_PROFILE"], int(os.environ["TEST_THREADS"]))
    run(sys.argv[1:], *job, os.environ["RUNNER_TEMP"])
