# SPDX-License-Identifier: Apache-2.0
"""Touchstone v1 read/write - the ONE Touchstone I/O module in the
repo (M3.9 product loop; pyff.touchstone delegates its file write
here since the phase-1 quality pass).

Writer: HZ / S / RI / R 50, one frequency per line, row-major
S entries (2-port uses the v1 S11 S21 S12 S22 convention).
Reader: inverse of the writer, and general enough for measured
files (units, RI/MA/DB, arbitrary wrapping) - the CLI's round-trip
gate parses its own output back and checks passivity/reciprocity on
what a USER would read, not on what the solver held in memory."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def write_touchstone(path, freqs, s_list, comments=()):
    """Multi-frequency n-port Touchstone v1 (RI, 50 ohm)."""
    freqs = np.asarray(freqs, float)
    n = np.asarray(s_list[0]).shape[0]
    lines = [f"! {c}" for c in comments]
    lines.append("# HZ S RI R 50")
    for f, s in zip(freqs, s_list):
        s = np.asarray(s)
        if n == 2:
            o = (s[0, 0], s[1, 0], s[0, 1], s[1, 1])
        else:
            o = tuple(s[i, j] for i in range(n)
                      for j in range(n))
        lines.append(f"{f:.9e} " + " ".join(
            f"{v.real:.9e} {v.imag:.9e}" for v in o))
    Path(path).write_text("\n".join(lines) + "\n")


_UNIT = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}


def _ports_from_suffix(path):
    m = re.fullmatch(r"\.s(\d+)p", Path(path).suffix.lower())
    if not m:
        raise ValueError(
            f"{path}: cannot infer the port count (expected a "
            ".sNp suffix); pass n explicitly")
    return int(m.group(1))


def read_touchstone_ex(path, n=None):
    """(freqs_hz, s_arr (nf, n, n), info) from a Touchstone v1 file.

    Reads what write_touchstone emits AND what instruments/other
    tools emit: option line units (Hz/kHz/MHz/GHz), formats RI / MA
    / DB, any line wrapping (values are consumed as one token
    stream, 1 + 2*n*n per frequency), '!' comments anywhere. n
    defaults to the .sNp suffix. info = {"format", "unit", "z0",
    "n"}. Only S-parameter files are accepted."""
    if n is None:
        n = _ports_from_suffix(path)
    unit, fmt, z0, param = "ghz", "ma", 50.0, "s"   # v1 defaults
    seen_option = False
    toks = []
    with open(path) as fh:
        for line in fh:
            line = line.split("!")[0].strip()
            if not line:
                continue
            if line[0] == "#":
                if seen_option:
                    continue            # spec: later ones ignored
                seen_option = True
                opt = line[1:].lower().split()
                i = 0
                while i < len(opt):
                    t = opt[i]
                    if t in _UNIT:
                        unit = t
                    elif t in ("ri", "ma", "db"):
                        fmt = t
                    elif t in ("s", "y", "z", "g", "h"):
                        param = t
                    elif t == "r" and i + 1 < len(opt):
                        z0 = float(opt[i + 1])
                        i += 1
                    i += 1
                continue
            toks.extend(line.split())
    if param != "s":
        raise ValueError(f"{path}: {param.upper()}-parameter files "
                         "are not supported (S only)")
    vals = np.array([float(t) for t in toks])
    per_f = 1 + 2 * n * n
    if len(vals) == 0 or len(vals) % per_f:
        raise ValueError(
            f"{path}: {len(vals)} values is not a whole number of "
            f"{n}-port records ({per_f} values each)")
    rec = vals.reshape(-1, per_f)
    freqs = rec[:, 0] * _UNIT[unit]
    a, b = rec[:, 1::2], rec[:, 2::2]
    if fmt == "ri":
        flat = a + 1j * b
    elif fmt == "ma":
        flat = a * np.exp(1j * np.deg2rad(b))
    else:
        flat = 10.0 ** (a / 20.0) * np.exp(1j * np.deg2rad(b))
    s = flat.reshape(-1, n, n)
    if n == 2:                  # v1 2-port order: S11 S21 S12 S22
        s = s.transpose(0, 2, 1)
    info = {"format": fmt.upper(), "unit": unit, "z0": z0, "n": n}
    return freqs, np.ascontiguousarray(s), info


def read_touchstone(path, n=None):
    """(freqs_hz, s_arr (nf, n, n)) - see read_touchstone_ex."""
    freqs, s, _info = read_touchstone_ex(path, n)
    return freqs, s
