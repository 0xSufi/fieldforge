# SPDX-License-Identifier: Apache-2.0
"""P0.5 validation report: FieldForge vs gerber2ems on the same coupon.

Prerequisites (run first):
  python validation/make_coupon.py
  (cd validation/boards/coupon_se && gerber2ems -a)     # antmicro flow
  python validation/run_coupon_ff.py se                 # fieldforge flow

Regenerate with:  python validation/report_crosscheck.py se
Gates (ROADMAP P0): |dS21| < 0.5 dB and |dS11| < 3 dB over the band.
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "pyff"))
REPORTS = REPO / "validation" / "reports"

GATE_S21_DB = 0.5
GATE_S11_DB = 3.0
S11_FLOOR_DB = -40.0   # below this, both tools are in numeric noise


def read_g2e_port_csv(path: Path):
    """gerber2ems Port_<n>_data.csv -> (f_hz, {(i,j): S_ij}, z0 complex).

    S values are normalized to the port's self-measured Z0 (gerber2ems calls
    CalcPort without ref_impedance), which the CSV also carries.
    """
    with open(path) as fh:
        rows = list(csv.reader(fh))
    header, data = rows[0], np.asarray([[float(v) for v in r] for r in rows[1:] if r])
    f_hz = data[:, 0] * 1e6
    out = {}
    z0 = None
    for k, col in enumerate(header):
        col = col.strip()
        if col.startswith("|S"):
            ij = col[2:].split("|")[0]
            i, j = (int(v) for v in ij.split("-"))
            mag = data[:, k]
            arg_idx = next(n for n, c in enumerate(header)
                           if c.strip().startswith(f"Arg(S{i}-{j})"))
            out[(i + 1, j + 1)] = mag * np.exp(1j * data[:, arg_idx])
        elif col.startswith("|Z0|"):
            arg_idx = next(n for n, c in enumerate(header)
                           if c.strip().startswith("Arg(Z0)"))
            z0 = data[:, k] * np.exp(1j * data[:, arg_idx])
    return f_hz, out, z0


def load_ff_network_renormalized(kind: str, nports: int, f_target):
    """FieldForge N-port renormalized to 50 ohm using each run's measured
    port Z0 (CalcPort self-normalization, same convention as gerber2ems)."""
    import json as _json

    import skrf

    work = REPORTS / f"coupon_{kind}_work"
    s_cols = []
    z0_cols = []
    freq = None
    for n in range(1, nports + 1):
        data = _json.loads((work / f"exc{n}" / "result.json").read_text())
        freq = np.asarray(data["freq_hz"])
        exc = data["ports"][str(n)]

        def c(arr):
            a = np.asarray(arr, dtype=float)
            return a[:, 0] + 1j * a[:, 1]

        a_inc = c(exc["uf_inc"])
        col = np.zeros((len(freq), nports), dtype=complex)
        for i in range(1, nports + 1):
            p = data["ports"][str(i)]
            col[:, i - 1] = c(p["uf_ref"]) / a_inc   # b_i = outgoing wave
        s_cols.append(col)
        z0_cols.append(c(exc["z0"]))

    s = np.stack(s_cols, axis=2)          # (f, i, j)
    # constant real reference = the line's quasi-static Z0 as this tool's
    # grid discretizes it (freq-dependent z0 is singular at resonances)
    band = (freq >= 1e9) & (freq <= 10e9)
    # |Re z0|: reversed-direction ports measure a sign-flipped current
    z0_const = [float(np.median(np.abs(z.real[band]))) for z in z0_cols]
    net = skrf.Network(frequency=skrf.Frequency.from_f(freq, unit="hz"),
                       s=s, z0=z0_const)
    net.renormalize(50.0)
    return net


def db(x):
    return 20 * np.log10(np.abs(np.asarray(x)) + 1e-15)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["se", "diff"], default="se", nargs="?")
    args = ap.parse_args()

    import skrf

    board_dir = REPO / "validation" / "boards" / f"coupon_{args.kind}"
    g2e_dir = board_dir / "ems" / "results"

    # --- gerber2ems side: excitation of port 1 -> S11, S21 (0-indexed files),
    # renormalized from their self-measured Z0 to 50 ohm (symmetric coupon:
    # S22=S11, S12=S21)
    f_g2e, s_raw, z0_g = read_g2e_port_csv(g2e_dir / "Port_0_data.csv")
    finite = (np.isfinite(z0_g) & (np.abs(z0_g) > 1.0)
              & np.isfinite(s_raw[(1, 1)]) & np.isfinite(s_raw[(2, 1)]))
    f_g2e = f_g2e[finite]
    s_raw = {k: v[finite] for k, v in s_raw.items()}
    z0_g = z0_g[finite]
    s_sym = np.zeros((len(f_g2e), 2, 2), dtype=complex)
    s_sym[:, 0, 0] = s_sym[:, 1, 1] = s_raw[(1, 1)]
    s_sym[:, 1, 0] = s_sym[:, 0, 1] = s_raw[(2, 1)]
    band_g = (f_g2e >= 1e9) & (f_g2e <= 10e9)
    z0_const_g = float(np.median(z0_g.real[band_g]))
    g2e_net = skrf.Network(frequency=skrf.Frequency.from_f(f_g2e, unit="hz"),
                           s=s_sym, z0=z0_const_g)
    g2e_net.renormalize(50.0)
    s_g2e = {(1, 1): g2e_net.s[:, 0, 0], (2, 1): g2e_net.s[:, 1, 0]}

    # --- fieldforge side (renormalized the same way)
    tag = f"{args.kind}_lossless"
    net = load_ff_network_renormalized(tag, nports=2, f_target=f_g2e)
    ff_ts = REPORTS / f"coupon_{tag}_ff.s2p"
    f_ff = net.f

    # common band: intersect, drop the lowest g2e point (their start freq)
    f_lo = max(f_g2e[0], f_ff[0])
    f_hi = min(f_g2e[-1], f_ff[-1])
    f = np.linspace(f_lo, f_hi, 300)

    def interp_db(fsrc, x):
        return np.interp(f, fsrc, db(x))

    s11_g = interp_db(f_g2e, s_g2e[(1, 1)])
    s21_g = interp_db(f_g2e, s_g2e[(2, 1)])
    s11_f = interp_db(f_ff, net.s[:, 0, 0])
    s21_f = interp_db(f_ff, net.s[:, 1, 0])

    d_s21 = np.abs(s21_f - s21_g)
    # |dS11|: compare only where either tool sees signal above the noise floor
    mask = (s11_g > S11_FLOOR_DB) | (s11_f > S11_FLOOR_DB)
    d_s11 = np.abs(s11_f - s11_g)[mask]

    max_d21, max_d11 = float(np.max(d_s21)), float(np.max(d_s11))
    pass21, pass11 = max_d21 < GATE_S21_DB, max_d11 < GATE_S11_DB

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    ax = axes[0][0]
    ax.plot(f / 1e9, s21_g, label="gerber2ems")
    ax.plot(f / 1e9, s21_f, "--", label="FieldForge")
    ax.set_title("|S21| dB")
    ax.legend()
    ax = axes[0][1]
    ax.plot(f / 1e9, s11_g, label="gerber2ems")
    ax.plot(f / 1e9, s11_f, "--", label="FieldForge")
    ax.set_title("|S11| dB")
    ax.legend()
    ax = axes[1][0]
    ax.plot(f / 1e9, d_s21)
    ax.axhline(GATE_S21_DB, color="r", ls="--")
    ax.set_title(f"|dS21| max {max_d21:.3f} dB (gate {GATE_S21_DB}) "
                 f"{'PASS' if pass21 else 'FAIL'}")
    ax = axes[1][1]
    ax.plot(f[mask] / 1e9, d_s11)
    ax.axhline(GATE_S11_DB, color="r", ls="--")
    ax.set_title(f"|dS11| max {max_d11:.3f} dB (gate {GATE_S11_DB}) "
                 f"{'PASS' if pass11 else 'FAIL'}")
    for a in axes.flat:
        a.set_xlabel("f (GHz)")
        a.grid(alpha=0.3)
    fig.suptitle(f"P0.5 cross-check coupon_{args.kind}: FieldForge (KiCad-native) "
                 f"vs gerber2ems (Gerber), same board")
    fig.tight_layout()
    png = REPORTS / f"p05_crosscheck_{args.kind}.png"
    fig.savefig(png, dpi=140)

    report = {
        "report": f"p05_crosscheck_{args.kind}",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "band_ghz": [f_lo / 1e9, f_hi / 1e9],
        "max_dS21_db": max_d21,
        "max_dS11_db": max_d11,
        "gate_dS21_db": GATE_S21_DB,
        "gate_dS11_db": GATE_S11_DB,
        "s11_noise_floor_db": S11_FLOOR_DB,
        "pass_dS21": bool(pass21),
        "pass_dS11": bool(pass11),
        "pass": bool(pass21 and pass11),
        "plot": png.name,
        "inputs": {"gerber2ems": str(g2e_dir), "fieldforge": ff_ts.name},
    }
    out = REPORTS / f"p05_crosscheck_{args.kind}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in
                      ("band_ghz", "max_dS21_db", "max_dS11_db", "pass")},
                     indent=1))
    print(f"wrote {out}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
