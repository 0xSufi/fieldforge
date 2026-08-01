# SPDX-License-Identifier: Apache-2.0
"""Touchstone v1 read/write (M3.9 product loop).

Writer: HZ / S / RI / R 50, one frequency per line, row-major
S entries (2-port uses the v1 S11 S21 S12 S22 convention).
Reader: inverse of the writer plus tolerant of line wrapping -
the CLI's round-trip gate parses its own output back and checks
passivity/reciprocity on what a USER would read, not on what the
solver held in memory."""
from __future__ import annotations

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
    path.write_text("\n".join(lines) + "\n")


def read_touchstone(path, n):
    """(freqs, s_arr (nf, n, n)): parse a v1 RI file written by
    write_touchstone (or wrapped variants: continuation lines
    carry no frequency column, i.e. 2*n*n values exactly)."""
    freqs, mats, buf = [], [], []
    per_f = 2 * n * n
    for line in open(path):
        line = line.split("!")[0].strip()
        if not line or line[0] == "#":
            continue
        vals = [float(x) for x in line.split()]
        if not buf:
            freqs.append(vals[0])
            buf = vals[1:]
        else:
            buf += vals
        if len(buf) >= per_f:
            pairs = [complex(buf[i], buf[i + 1])
                     for i in range(0, per_f, 2)]
            s = np.empty((n, n), complex)
            if n == 2:
                (s[0, 0], s[1, 0],
                 s[0, 1], s[1, 1]) = pairs
            else:
                k = 0
                for i in range(n):
                    for j in range(n):
                        s[i, j] = pairs[k]
                        k += 1
            mats.append(s)
            buf = []
    return np.asarray(freqs), np.asarray(mats)
