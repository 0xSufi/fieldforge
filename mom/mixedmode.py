# SPDX-License-Identifier: Apache-2.0
"""Mixed-mode S-parameters for coupled-pair solves (M3.10).

The solver stays single-ended: a P+N+GND geometry yields 2K
single-ended ports. This module pairs them into K differential
STATIONS (a P port and its nearest N port) and applies the
standard mixed-mode transform

    d_k = (P_k - N_k)/sqrt(2),   c_k = (P_k + N_k)/sqrt(2)

so Smm = M S M^T with orthogonal M, ordered [d1..dK, c1..cK].
With every single-ended port at Z0 = 50 ohm the mixed-mode blocks
are referenced to Zd = 100 ohm (DD) and Zc = 25 ohm (CC);
s_renorm() moves any block back to a common reference when a
single-ended-style extraction (L-2L + z0line scan) runs on it.
Ports not in a pair are simply left out of the sub-matrix, which
by the definition of S leaves them terminated in 50 ohm."""
from __future__ import annotations

import numpy as np


def pair_stations(iports, iport_nets, p_net, n_net):
    """[(idx_P, idx_N)] pairing each P port with its nearest
    unclaimed N port (cell distance). Raises when the counts
    differ - a half-paired model is a modeling error, not a
    fallback."""
    pi = [q for q, n in enumerate(iport_nets) if n == p_net]
    ni = [q for q, n in enumerate(iport_nets) if n == n_net]
    if not pi or len(pi) != len(ni):
        raise ValueError(
            f"cannot pair: {len(pi)} ports on {p_net!r} vs "
            f"{len(ni)} on {n_net!r} (nets tagged: "
            f"{sorted(set(iport_nets))})")
    pairs = []
    free = set(ni)
    for qp in pi:
        _, ic, jc = iports[qp][0], iports[qp][1], iports[qp][2]
        qn = min(free, key=lambda q: (iports[q][1] - ic) ** 2
                 + (iports[q][2] - jc) ** 2)
        free.discard(qn)
        pairs.append((qp, qn))
    return pairs


def mm_from_se(s, pairs):
    """Mixed-mode matrix from a single-ended S. pairs = [(iP, iN)]
    station list (indices into s). Returns (smm, labels): smm is
    2K x 2K ordered [d1..dK, c1..cK]; unpaired ports are excluded
    (= terminated in the reference impedance)."""
    k = len(pairs)
    sel = [q for qp, qn in pairs for q in (qp, qn)]
    sub = s[np.ix_(sel, sel)]
    m = np.zeros((2 * k, 2 * k))
    r = 1.0 / np.sqrt(2.0)
    for st in range(k):
        m[st, 2 * st] = r          # d_st <- +P
        m[st, 2 * st + 1] = -r     # d_st <- -N
        m[k + st, 2 * st] = r      # c_st <- +P
        m[k + st, 2 * st + 1] = r  # c_st <- +N
    smm = m @ sub @ m.T
    labels = [f"d{st + 1}" for st in range(k)] + \
             [f"c{st + 1}" for st in range(k)]
    return smm, labels


def mm_blocks(smm):
    """{'dd','dc','cd','cc'} views of a [d..., c...]-ordered
    mixed-mode matrix."""
    k = smm.shape[0] // 2
    return {"dd": smm[:k, :k], "dc": smm[:k, k:],
            "cd": smm[k:, :k], "cc": smm[k:, k:]}


def s_renorm(s, z_old, z_new):
    """Renormalize S from per-port reference z_old to z_new (real
    scalars or per-port vectors) via the impedance matrix."""
    n = s.shape[0]
    zo = np.broadcast_to(np.asarray(z_old, float), (n,))
    zn = np.broadcast_to(np.asarray(z_new, float), (n,))
    ro = np.diag(np.sqrt(zo))
    eye = np.eye(n)
    z = ro @ (eye + s) @ np.linalg.inv(eye - s) @ ro
    rn = np.diag(np.sqrt(zn))
    rni = np.diag(1.0 / np.sqrt(zn))
    zn_d = np.diag(zn)
    return rni @ (z - zn_d) @ np.linalg.inv(z + zn_d) @ rn
