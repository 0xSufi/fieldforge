# SPDX-License-Identifier: Apache-2.0
"""Touchstone I/O is ONE module (mom.touchstone): the MoM CLI writes
through it, pyff.touchstone delegates to it, and its reader takes the
dialects measured files arrive in (units, RI/MA/DB, wrapping)."""
import numpy as np
import pytest

from mom.touchstone import (read_touchstone, read_touchstone_ex,
                            write_touchstone)


def _rand_s(n, nf, seed=0):
    rng = np.random.default_rng(seed)
    return 0.3 * (rng.standard_normal((nf, n, n))
                  + 1j * rng.standard_normal((nf, n, n)))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_roundtrip_all_port_counts(tmp_path, n):
    freqs = np.linspace(1e9, 6e9, 7)
    s = _rand_s(n, len(freqs), seed=n)
    p = tmp_path / f"x.s{n}p"
    write_touchstone(p, freqs, list(s), comments=["hello"])
    f2, s2, info = read_touchstone_ex(p)        # n from the suffix
    assert info == {"format": "RI", "unit": "hz", "z0": 50.0, "n": n}
    assert np.allclose(f2, freqs, rtol=1e-9)
    assert np.max(np.abs(s2 - s)) < 1e-8
    f3, s3 = read_touchstone(p, n)              # explicit n, same data
    assert np.array_equal(f3, f2) and np.array_equal(s3, s2)


def _dump(path, header, freqs, s, enc, scale, wrap=None):
    """Hand-rolled writer for foreign dialects (v1 ordering)."""
    n = s.shape[1]
    lines = ["! instrument export", header]
    for f, m in zip(freqs, s):
        order = ((m[0, 0], m[1, 0], m[0, 1], m[1, 1]) if n == 2
                 else tuple(m[i, j] for i in range(n) for j in range(n)))
        toks = [f"{f / scale:.9f}"]
        for v in order:
            toks += [f"{x:.10e}" for x in enc(v)]
        if wrap:                    # spread one record over many lines
            toks = [" ".join(toks[i:i + wrap])
                    for i in range(0, len(toks), wrap)]
            lines += toks
        else:
            lines.append(" ".join(toks) + "  ! trailing comment")
    path.write_text("\n".join(lines) + "\n")


_MA = (lambda v: (abs(v), np.degrees(np.angle(v))))
_DB = (lambda v: (20 * np.log10(abs(v)), np.degrees(np.angle(v))))
_RI = (lambda v: (v.real, v.imag))


@pytest.mark.parametrize("header,enc,scale,fmt", [
    ("# GHz S MA R 50", _MA, 1e9, "MA"),
    ("# MHZ S DB R 50", _DB, 1e6, "DB"),
    ("# kHz S RI R 50", _RI, 1e3, "RI"),
    ("#", _MA, 1e9, "MA"),          # bare option line: v1 defaults
])
def test_reads_measured_dialects(tmp_path, header, enc, scale, fmt):
    freqs = np.linspace(0.5e9, 20e9, 5)
    s = _rand_s(2, len(freqs), seed=7)
    p = tmp_path / "vna.s2p"
    _dump(p, header, freqs, s, enc, scale)
    f2, s2, info = read_touchstone_ex(p)
    assert info["format"] == fmt and info["z0"] == 50.0
    assert np.allclose(f2, freqs, rtol=1e-9)
    assert np.max(np.abs(s2 - s)) < 1e-8


def test_reads_wrapped_multiport_and_reference(tmp_path):
    freqs = np.array([1e9, 2e9])
    s = _rand_s(4, 2, seed=3)
    p = tmp_path / "w.s4p"
    _dump(p, "# HZ S RI R 75", freqs, s, _RI, 1.0, wrap=9)
    f2, s2, info = read_touchstone_ex(p)
    assert info["z0"] == 75.0 and info["n"] == 4
    assert np.allclose(f2, freqs) and np.max(np.abs(s2 - s)) < 1e-8


def test_reader_rejects_what_it_cannot_represent(tmp_path):
    p = tmp_path / "y.s2p"
    p.write_text("# HZ Y RI R 50\n1e9 1 0 0 0 0 0 1 0\n")
    with pytest.raises(ValueError, match="S only"):
        read_touchstone(p)
    q = tmp_path / "short.s2p"
    q.write_text("# HZ S RI R 50\n1e9 1 0 0 0\n")
    with pytest.raises(ValueError, match="whole number"):
        read_touchstone(q)
    r = tmp_path / "noext.txt"
    r.write_text("# HZ S RI R 50\n1e9 1 0\n")
    with pytest.raises(ValueError, match="port count"):
        read_touchstone(r)
    assert read_touchstone(r, 1)[1].shape == (1, 1, 1)


def test_pyff_writer_delegates_to_the_single_writer(tmp_path):
    """pyff.touchstone.write_touchstone (FDTD/openEMS results) emits
    the same dialect as the MoM CLI and scikit-rf reads it back to
    the assembled network."""
    skrf = pytest.importorskip("skrf")
    from pyff.openems import PortSpectra, SolveResult
    from pyff.touchstone import assemble_network
    from pyff.touchstone import write_touchstone as pyff_write

    freq = np.linspace(1e9, 6e9, 11)
    rng = np.random.default_rng(5)
    results = []
    for k in (1, 2):
        ports = {}
        for i in (1, 2):
            inc = np.ones(len(freq), complex) if i == k \
                else np.zeros(len(freq), complex)
            ref = 0.2 * (rng.standard_normal(len(freq))
                         + 1j * rng.standard_normal(len(freq)))
            ports[i] = PortSpectra(uf_inc=inc, uf_ref=ref,
                                   uf_tot=inc + ref,
                                   if_tot=(inc - ref) / 50.0,
                                   z0=np.full(len(freq), 50.0 + 0j))
        results.append(SolveResult(freq_hz=freq, ports=ports,
                                   excited_port=k))
    net = assemble_network(results)
    out = pyff_write(results, tmp_path / "pair.sXp", name="pair")
    assert out.name == "pair.s2p"
    assert out.read_text().splitlines()[1] == "# HZ S RI R 50"
    f2, s2 = read_touchstone(out)
    assert np.allclose(f2, net.f) and np.max(np.abs(s2 - net.s)) < 1e-8
    back = skrf.Network(str(out))
    assert np.max(np.abs(back.s - net.s)) < 1e-8
    assert np.allclose(back.z0, 50.0)
