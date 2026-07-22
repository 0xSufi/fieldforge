# SPDX-License-Identifier: Apache-2.0
"""Triangle surface meshes for M3.1: icosphere + flat strip. No gmsh.

Mesh = (verts (Nv,3), tris (Nt,3) int). RWG basis lives on interior
edges: build_rwg returns, per edge, the two adjacent triangles and the
opposite ('free') vertex in each - everything the EFIE assembly needs.
"""
from __future__ import annotations

import numpy as np


def icosphere(subdiv: int, radius: float = 1.0):
    """Icosahedron subdivided `subdiv` times, projected to the sphere."""
    t = (1 + np.sqrt(5)) / 2
    v = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], int)
    verts = list(v / np.linalg.norm(v[0]))
    tris = [tuple(x) for x in f]
    for _ in range(subdiv):
        cache = {}
        new_tris = []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                m = m / np.linalg.norm(m)
                cache[key] = len(verts)
                verts.append(m)
            return cache[key]

        for a, b, c in tris:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_tris += [(a, ab, ca), (b, bc, ab), (c, ca, bc),
                         (ab, bc, ca)]
        tris = new_tris
    return np.asarray(verts) * radius, np.asarray(tris, int)


def strip(length: float, width: float, n_len: int, n_w: int = 1):
    """Flat rectangular strip in the xz-plane (dipole along z),
    centered at the origin."""
    zs = np.linspace(-length / 2, length / 2, n_len + 1)
    xs = np.linspace(-width / 2, width / 2, n_w + 1)
    verts = np.array([[x, 0.0, z] for z in zs for x in xs])
    tris = []
    for i in range(n_len):
        for j in range(n_w):
            a = i * (n_w + 1) + j
            b = a + 1
            c = a + (n_w + 1)
            d = c + 1
            tris += [(a, b, d), (a, d, c)]
    return verts, np.asarray(tris, int)


def build_rwg(verts, tris):
    """Interior-edge RWG bookkeeping.

    Returns dict with per-edge arrays:
      edge_v (Ne,2) shared vertex ids; tri_pm (Ne,2) plus/minus tri
      ids; free_v (Ne,2) opposite vertex id in each; len_e (Ne);
      area (Nt); center (Nt,3).
    """
    edge_map = {}
    for ti, (a, b, c) in enumerate(tris):
        for e in ((a, b), (b, c), (c, a)):
            key = (min(e), max(e))
            edge_map.setdefault(key, []).append(ti)
    edge_v, tri_pm, free_v = [], [], []
    for (va, vb), ts in edge_map.items():
        if len(ts) != 2:
            continue                    # boundary edge - no RWG
        fv = []
        for ti in ts:
            fv.append(int(sum(tris[ti]) - va - vb))
        edge_v.append((va, vb))
        tri_pm.append(tuple(ts))
        free_v.append(tuple(fv))
    edge_v = np.asarray(edge_v, int)
    e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    center = verts[tris].mean(axis=1)
    len_e = np.linalg.norm(verts[edge_v[:, 0]] - verts[edge_v[:, 1]],
                           axis=1)
    return {"edge_v": edge_v, "tri_pm": np.asarray(tri_pm, int),
            "free_v": np.asarray(free_v, int), "len_e": len_e,
            "area": area, "center": center}
