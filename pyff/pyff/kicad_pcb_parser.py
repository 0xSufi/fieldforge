# SPDX-License-Identifier: Apache-2.0
"""Minimal .kicad_pcb s-expression reader — the stackup fallback path.

The IPC API is primary; this parser exists because boards without a
board-setup stackup (or headless CI without KiCad) still need dielectric
data. The file format is open text (risk register #9: this path cannot
dead-end).

Only the pieces P0 needs are implemented: `(setup (stackup ...))` and
`(general (thickness ...))`. Lengths in the file are mm floats; everything
returned here is integer nanometers to match pyff.model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

MM_TO_NM = 1_000_000


def tokenize(text: str):
    """Yield s-expression tokens: '(', ')', atoms and quoted strings."""
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in "()":
            yield c
            i += 1
        elif c.isspace():
            i += 1
        elif c == '"':
            j = i + 1
            out = []
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    out.append(text[j + 1])
                    j += 2
                elif text[j] == '"':
                    break
                else:
                    out.append(text[j])
                    j += 1
            yield '"' + "".join(out)  # keep marker so numbers stay strings
            i = j + 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in '()"':
                j += 1
            yield text[i:j]
            i = j


def parse_sexpr(text: str):
    """Parse to nested lists; atoms are str (quoted strings lose the marker)."""
    stack: list[list] = [[]]
    for tok in tokenize(text):
        if tok == "(":
            new: list = []
            stack[-1].append(new)
            stack.append(new)
        elif tok == ")":
            stack.pop()
            if not stack:
                raise ValueError("unbalanced s-expression: too many ')'")
        else:
            stack[-1].append(tok[1:] if tok.startswith('"') else tok)
    if len(stack) != 1:
        raise ValueError("unbalanced s-expression: unclosed '('")
    return stack[0]


def _find_all(node: list, key: str):
    for item in node:
        if isinstance(item, list) and item and item[0] == key:
            yield item


def _find(node: list, key: str):
    return next(_find_all(node, key), None)


def _scalar(node: list, key: str, default=None):
    sub = _find(node, key)
    if sub is None or len(sub) < 2:
        return default
    return sub[1]


def _mm_to_nm(value) -> int:
    return int(round(float(value) * MM_TO_NM))


def parse_stackup(path: Union[str, Path]) -> dict:
    """Extract stackup info from a .kicad_pcb file.

    Returns::

        {
          "board_thickness_nm": int | None,
          "layers": [ {name, type, thickness_nm?, material?, epsilon_r?,
                       loss_tangent?} ... ],   # stackup order, top first
          "dielectrics": [ ... subset of layers with type core/prepreg ... ],
        }
    """
    text = Path(path).read_text(errors="replace")
    root = parse_sexpr(text)
    pcb = _find(root, "kicad_pcb")
    if pcb is None:
        raise ValueError(f"{path}: not a kicad_pcb file")

    out: dict = {"board_thickness_nm": None, "layers": [], "dielectrics": []}

    general = _find(pcb, "general")
    if general is not None:
        t = _scalar(general, "thickness")
        if t is not None:
            out["board_thickness_nm"] = _mm_to_nm(t)

    setup = _find(pcb, "setup")
    stackup = _find(setup, "stackup") if setup is not None else None
    if stackup is None:
        return out

    for layer in _find_all(stackup, "layer"):
        name = layer[1] if len(layer) > 1 else ""
        entry: dict = {"name": name}
        ltype = _scalar(layer, "type")
        if ltype is not None:
            entry["type"] = ltype
        th = _scalar(layer, "thickness")
        if th is not None:
            entry["thickness_nm"] = _mm_to_nm(th)
        mat = _scalar(layer, "material")
        if mat is not None:
            entry["material"] = mat
        er = _scalar(layer, "epsilon_r")
        if er is not None:
            entry["epsilon_r"] = float(er)
        lt = _scalar(layer, "loss_tangent")
        if lt is not None:
            entry["loss_tangent"] = float(lt)
        # multi-sublayer dielectrics: KiCad writes addsublayer groups; merge by
        # summing thickness and keeping the first er/tanD (rare; warn upstream)
        out["layers"].append(entry)
        if (entry.get("type") or "").lower() in ("core", "prepreg"):
            out["dielectrics"].append(entry)

    return out


def parse_net_names(path: Union[str, Path]) -> list[str]:
    """All net names declared in the file (order = net codes)."""
    root = parse_sexpr(Path(path).read_text(errors="replace"))
    pcb = _find(root, "kicad_pcb")
    if pcb is None:
        raise ValueError(f"{path}: not a kicad_pcb file")
    return [n[2] if len(n) > 2 else "" for n in _find_all(pcb, "net")]
