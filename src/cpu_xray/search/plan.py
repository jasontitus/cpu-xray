"""Small, frozen kernel experiments. Compile only the integer axes in the manifest."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
FILES = ("reference.c", "kernel.c", "search.json")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def positive(value, limit):
    return type(value) is int and 1 <= value <= limit


def validate(spec):
    if not isinstance(spec, dict):
        raise ValueError("Expected a JSON object")
    try:
        train, held = spec["train"], spec["holdout"]
        if any(not isinstance(v, list) or not 1 <= len(v) <= 16 for v in (train, held)):
            raise ValueError("Specify 1..16 training and held-out lengths each")
        tile, align = spec["multiple"], spec["alignment"]
        if not positive(tile, 256) or not positive(align, 64) or align & (align-1):
            raise ValueError("Invalid tile size or alignment")
        if (any(not positive(n, 2**20) or n % tile for n in train + held)
                or len(set(train + held)) != len(train + held)):
            raise ValueError("Training and holdout lengths must be distinct positive multiples of the tile")
        params = spec["parameters"]
        if (not isinstance(params, list) or not 1 <= len(params) <= 64
                or any(type(p) is not int or not 0 <= p < 2**31 for p in params)):
            raise ValueError("Expected up to 64 unsigned parameters")
        sizes = spec["bytes_per_element"]
        if (not isinstance(sizes, list) or len(sizes) != 2
                or any(type(b) not in (int, float) or not 0 < b <= 16 or int(tile*b) != tile*b for b in sizes)):
            raise ValueError("Each buffer must have an integral number of bytes per tile")
        if not isinstance(spec["groups"], list) or not spec["groups"]:
            raise ValueError("At least one search group is required")
        variants = {}
        for group in spec["groups"]:
            axes, label = group["axes"], group["id"]
            if (not isinstance(axes, dict) or not 1 <= len(axes) <= 8
                    or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", label)):
                raise ValueError("Use a lowercase group ID and 1..8 axes")
            for key, values in axes.items():
                if (not re.fullmatch(r"[A-Z][A-Z0-9_]{0,39}", key) or not isinstance(values, list)
                        or not values or any(type(v) is not int or not 0 <= v < 2**31 for v in values)):
                    raise ValueError("Use uppercase macro names and unsigned integer values")
            if math.prod(map(len, axes.values())) + len(variants) > 64:
                raise ValueError("At most 64 variants per plan")
            scratch = group.get("scratch_per_element", 0)
            if type(scratch) is not int or not 0 <= scratch <= 16:
                raise ValueError("Invalid scratch size")
            for choice in itertools.product(*axes.values()):
                name = "-".join([label, *map(str, choice)])
                if name in variants:
                    raise ValueError(f"Duplicate variant {name}")
                variants[name] = {"defines": dict(zip(axes, choice)), "scratch": scratch}
        return variants
    except (TypeError, KeyError, OverflowError) as e:
        raise ValueError(f"Invalid search plan ({e})") from e


def load_project(path, dest):
    source = ROOT / path if path in ("s16", "q4") else Path(path)
    contents = {f: (source / f).read_bytes() for f in FILES}
    spec = json.loads(contents["search.json"])
    variants = validate(spec)
    dest.mkdir(parents=True, exist_ok=False)
    for f, data in contents.items():
        (dest / f).write_bytes(data)
    return spec, variants


def header(spec, scratch):
    tile = spec["multiple"]
    a, b = [int(tile * x) for x in spec["bytes_per_element"]]
    fields = dict(TILE=tile, A_BYTES=a, B_BYTES=b, ALIGNMENT=spec["alignment"],
                  SCRATCH=scratch, MAX_N=max(spec["train"] + spec["holdout"]))
    for k in ("parameters", "train", "holdout"):
        fields[k.upper()] = ",".join(map(str, spec[k]))
    return "".join(f"#define {k} {v}\n" for k, v in fields.items())


def specialize(source, defines):
    return "".join(f"#define {k} {v}\n" for k, v in defines.items()) + source
