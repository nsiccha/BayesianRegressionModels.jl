"""Check independent native RK references in a fresh process, after relocation."""
import json
from pathlib import Path
import shutil
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from consumer import load_target


def verify(directory, reference):
    target, names, meta = load_target(directory)
    data = json.loads((directory / "data.json").read_text())
    assert meta["observations"] and set(meta["observations"]).issubset(data)
    assert len(names) == len(reference["names"]) and set(names) == set(reference["names"])
    native_index = {name: j for j, name in enumerate(reference["names"])}
    order = np.array([native_index[k] for k in names])
    vg = jax.jit(jax.value_and_grad(target.flat.fn))
    errors = []
    for point in reference["results"]:
        u = jnp.asarray(np.asarray(point["u"])[order])
        v, grad = vg(u)
        expected = np.asarray(point["gradient"])[order]
        assert np.isfinite(v) and np.isfinite(grad).all()
        np.testing.assert_allclose(v, point["lp"], rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(grad, expected, rtol=1e-12, atol=1e-10)
        errors.append((abs(float(v) - point["lp"]), np.max(np.abs(grad - expected))))
    assert len(errors) == 3
    for name in ("main.flatppl", "data.json", "map.json"):
        file = directory / name
        original = file.read_bytes()
        file.write_bytes(original + b" ")
        try:
            load_target(directory)
        except ValueError as exc:
            assert "changed" in str(exc)
        else:
            raise AssertionError(f"undetected edit to {name}")
        file.write_bytes(original)
    return len(names), len(errors), *np.max(errors, axis=0)


def main(root, references, selected):
    cases = selected or sorted(f.name for f in root.iterdir() if f.is_dir())
    if not cases:
        raise ValueError("no models to check")
    print("model", "dimension", "points", "max_abs_logdensity", "max_abs_gradient", sep="\t")
    for name in cases:
        ref = json.loads((references / (name + ".json")).read_text())
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "relocated"
            shutil.copytree(root / name, copy)
            print(name, *verify(copy, ref), sep="\t", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
