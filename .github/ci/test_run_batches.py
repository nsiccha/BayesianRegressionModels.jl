"""Run with python3 -B .github/ci/test_run_batches.py from the repository root."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import run_batches as runner


GROUPS = {"pair": ["a.jl", "b.jl"], "other": ["c.jl"], "timed": ["clock.jl"], "last": ["e.jl"]}
MEASURED = {("a.jl", "b.jl"): (60, 4000), ("c.jl",): (90, 3000),
            ("d.jl",): (5, 8000), ("e.jl",): (10, 2000)}


# Keep the two workers alive until each sees the other's private build.
# An early exit, even with no test failure, must not excuse missing receipts.
WORKER = r"""
import os, sys, time
from pathlib import Path

batch = sys.argv[1]
folder = Path(os.environ["TMPDIR"])
assert str(folder) == os.environ["TEMP"] == os.environ["TMP"]
assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
build = folder / "same-name"
build.write_text(batch)
print("stderr from", batch, file=sys.stderr)
if batch in ("pair", "other", "last") and os.environ["OVERLAP"] == "1":
    deadline = time.monotonic() + 5
    (folder.parent / batch).touch()
    while not all((folder.parent / name).exists() for name in ("pair", "other")):
        if time.monotonic() >= deadline:
            sys.exit(9)
        time.sleep(0.01)
    if batch == "pair":
        while not (folder.parent / "last").exists():
            if time.monotonic() >= deadline:
                sys.exit(10)
            time.sleep(0.01)
    if batch == "last":
        assert len(list(folder.parent.glob("*/same-name"))) <= 2
else:
    assert list(folder.parent.glob("*/same-name")) == [build]
assert build.read_text() == batch
mode = os.environ["MODE"] if batch == "pair" else ""
files = {"pair": ["a.jl", "b.jl"], "other": ["c.jl"], "timed": ["clock.jl"], "last": ["e.jl"]}[batch]
for f in files:
    print("TEST_FILE queued test/" + f)
for f in files:
    print("TEST_FILE start test/" + f)
    print("stdout from", batch, f)
    if f == "a.jl" and mode == "missing":
        continue
    for _ in range(2 if f == "a.jl" and mode == "duplicate" else 1):
        print("TEST_FILE scope test/" + f, "partial" if mode == "partial" else "full")
        state = "failed" if f == "a.jl" and mode == "failed" else "passed"
        print("TEST_FILE", state, "test/" + f, "1.2 s")
print("TEST_PROCESS gc_seconds=0 maxrss_bytes=100 elapsed_seconds=3")
sys.exit(3 if mode == "exit" else 0)
"""


class RunBatches(unittest.TestCase):
    def test_exact_membership_and_exclusions(self):
        names = ["pair", "timed", "c.jl", "d.jl", "unknown.jl"]
        eligible, serial = runner.plan(names, GROUPS, MEASURED, "models", 1)
        self.assertEqual([b.name for b in eligible], ["c.jl", "pair"])
        self.assertEqual([b.name for b in serial], ["timed", "d.jl", "unknown.jl"])
        for profile, threads in [("models", 2), ("jax", 1), ("stdlib", 1)]:
            alone = runner.plan(names, GROUPS, MEASURED, profile, threads)
            self.assertFalse(alone[0])
            self.assertEqual([b.name for b in alone[1]], names)
        for subset in ["b.jl", "b.jl+a.jl", "a.jl+b.jl+new.jl"]:
            self.assertFalse(runner.plan([subset, "other"], GROUPS, MEASURED, "models", 1)[0])
        self.assertFalse(runner.plan(["pair"], GROUPS, MEASURED, "models", 1)[0])
        for bad in [[], ["pair", "a.jl"], ["a.jl+a.jl"]]:
            with self.assertRaises(ValueError):
                runner.plan(bad, GROUPS, MEASURED, "models", 1)

    def test_records_are_ordered_single_thread_model_batches(self):
        with open("test/groups.toml", "rb") as stream:
            config = tomllib.load(stream)
        owners = {f: g for g, files in config["groups"].items() for f in files}
        records = runner.measurements(Path(__file__).with_name("parallel.tsv"))
        self.assertGreaterEqual(len(records), 2)
        for files in records:
            group = owners[files[0]]
            self.assertEqual(config["environment"].get(group, "models"), "models")
            self.assertEqual(config["threads"].get(group, 1), 1)
            self.assertEqual(tuple(f for f in config["groups"][group] if f in files), files)

    def exercise(self, mode="", free=14000):
        job = runner.plan(["last", "pair", "timed", "other"], GROUPS, MEASURED, "models", 1)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root, redirect_stdout(output), \
                patch.dict(os.environ, MODE=mode, OVERLAP=str(int(free == 14000)),
                           OPENBLAS_NUM_THREADS="1"), \
                patch.object(runner, "available_mib", return_value=free):
            if mode:
                with self.assertRaisesRegex(SystemExit, "^Failed batches: pair$"):
                    runner.run([sys.executable, "-c", WORKER], *job, root)
            else:
                runner.run([sys.executable, "-c", WORKER], *job, root)
            self.assertFalse(any(Path(root).glob("*/same-name")))
        return output.getvalue()

    def test_overlap_logs_and_serial_fallback(self):
        for free in (14000, 8000):
            log = self.exercise(free=free)
            self.assertEqual(log.count("::group::"), 3 if free == 14000 else 0)
            for batch, files in GROUPS.items():
                self.assertEqual(log.count("stderr from " + batch), 1)
                for file in files:
                    self.assertIn(f"stdout from {batch} {file}", log)
                    self.assertIn(f"TEST_FILE scope test/{file} full\n"
                                  f"TEST_FILE passed test/{file} 1.2 s", log)
            self.assertEqual(log.count("TEST_PROCESS "), 4)
            self.assertLess(log.index("Starting batch other"), log.index("Starting batch pair"))
            self.assertLess(log.index("TEST_FILE passed test/c.jl"), log.index("Starting batch last"))
            self.assertLess(log.index("TEST_FILE passed test/b.jl"), log.index("Starting batch timed"))
            self.assertNotIn("test/c.jl", log.split("test/a.jl", 1)[1].split("passed test/b.jl")[0])

    def test_failures_preserve_other_results(self):
        for mode in ("exit", "missing", "duplicate", "failed", "partial"):
            with self.subTest(mode=mode):
                log = self.exercise(mode)
                for file in ("b.jl", "c.jl", "clock.jl"):
                    self.assertEqual(log.count(f"TEST_FILE passed test/{file} "), 1)
                if mode == "failed":
                    self.assertIn("test/a.jl: failed", log)
                    self.assertIn("test/b.jl: passed", log)
                if mode == "exit":
                    self.assertIn("pair (exit 3)", log)
                    self.assertIn("TEST_FILE passed test/a.jl", log)

    def test_reserve_interrupts_both_processes(self):
        job = runner.plan(["pair", "other"], GROUPS, MEASURED, "models", 1)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root, redirect_stdout(output), \
                patch.object(runner, "available_mib", side_effect=[14000, 14000, 1000]):
            with self.assertRaisesRegex(RuntimeError, "reserve exhausted"):
                runner.run([sys.executable, "-c", "import time; time.sleep(10)"], *job, root)
            self.assertFalse(list(Path(root).iterdir()))
        self.assertEqual(output.getvalue().count("(exit -9)"), 2)

    def test_admission_after_available_memory_drops(self):
        batches = [runner.Batch(f, (f,), 100, peak) for f, peak in
                   zip("abcd", (3405, 3045, 4339, 4200))]
        for survivor, resident, starts in [(False, None, [0, 0, 1, 2]),
                                           (True, None, [0, 0, 2, 2]),
                                           (True, 500, [0, 0, 2, 2]),
                                           (True, 3405, [0, 0, 1, 2])]:
            tick = 0
            launched = []

            class Child:
                pid = None if resident is None else 123

                def __init__(self, batch):
                    self.end = tick + (2 if survivor and batch.name == "a" else 1)

                def poll(self):
                    self.returncode = 0 if self.end <= tick else None
                    return self.returncode

            def launch(command, batch, folder, log):
                launched.append((batch.name, tick))
                for event in ("queued {}", "start {}", "scope {} full", "passed {} 0.1 s"):
                    log.write(("TEST_FILE " + event.format("test/" + batch.name) + "\n").encode())
                return Child(batch)

            def advance(seconds):
                nonlocal tick
                tick += 1
                self.assertLess(tick, 6)

            status = f"RssAnon: {(resident or 0) * 1024} kB\n"
            with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()), \
                    patch.object(Path, "read_text", return_value=status), \
                    patch.object(runner, "available_mib", lambda: 8500 if tick == 1 else 14000), \
                    patch.object(runner.time, "sleep", advance), patch.object(runner, "launch", launch):
                runner.run([], batches, [], root)
            self.assertEqual(launched, list(zip("abcd", starts)))


if __name__ == "__main__":
    unittest.main()
