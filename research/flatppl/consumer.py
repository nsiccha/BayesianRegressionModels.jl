"""Load a saved RKPPL model with FlatPPL and return its free-coordinate order."""
import hashlib
import json
from pathlib import Path

import jax
from flatppl import Context

jax.config.update("jax_enable_x64", True)


def load_target(directory):
    root = Path(directory).resolve()
    entries = [line.split("  ") for line in (root / "SHA256SUMS").read_text().splitlines()]
    if [name for _, name in entries] != ["main.flatppl", "data.json", "map.json"]:
        raise ValueError("unexpected bundle files")
    for digest, name in entries:
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} has changed since export")
    meta = json.loads((root / "map.json").read_text())
    if meta["format"] != "RKPPL-FlatPPL-1":
        raise ValueError("unsupported RKPPL export version")
    mod = Context().load(root / "main.flatppl")
    # The pinned Python API exposes the correlation annotation needed by
    # Rust's coordinate transform only on the underlying build function.
    factors = tuple(meta["correlation_factors"])
    if factors:
        from flatppl._inference import build

        target = build(mod, None, unconstrained=True, jacobian=True, bounds=True,
                       dtype="float64", target="cpu", integration=None, optimize_forward=False,
                       correlation_factors=factors)
    else:
        target = mod.logdensity(dtype="float64", target="cpu")
    coords = meta["coordinates"]
    if (len(target.flat.names) != len(coords) or set(target.flat.names) != set(coords)
            or len(set(coords.values())) != len(coords)):
        raise ValueError("free coordinates do not match the saved map")
    return target, [coords[k] for k in target.flat.names], meta
