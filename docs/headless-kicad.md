# Headless KiCad 9 for extraction and CI

Verified on Ubuntu 24.04 + KiCad 9.0.9 (`ppa:kicad/kicad-9.0-releases`), kicad-python 0.7.1.

The IPC API server lives **inside the KiCad GUI process** — there is no daemon mode and
`kicad-cli` does not serve the API. Headless operation therefore means running the real
`pcbnew` under Xvfb. `pyff.kicad_session.KiCadHeadless` automates all of the below.

## The three launch blockers (and fixes)

1. **API server off by default.** `~/.config/kicad/9.0/kicad_common.json` needs
   `"api": {"enable_server": true}`. Written by `ensure_headless_config()`.
2. **First-run footprint-library dialog.** On a fresh config, pcbnew shows a modal
   "configure your global footprint library table" dialog *before* creating the API
   socket, and the socket never appears. Fix: pre-seed
   `~/.config/kicad/9.0/fp-lib-table` from `/usr/share/kicad/template/fp-lib-table`.
   (Diagnosed by screenshotting the Xvfb display with `import -window root`.)
3. **"KiCad is not ready to reply."** After the socket exists, the API returns this
   error until the frame finishes loading the board. Poll with retries (OrthoRoute
   does the same for busy states).

## Socket placement and parallelism

- Socket path: `$TMPDIR/kicad/api.sock` (plus `api.lock`). KiCad honors `TMPDIR`
  (verified empirically on 9.0.9), so each `KiCadHeadless` session gets a private
  `TMPDIR` — parallel sessions and coexistence with an interactive KiCad both work.
- `kipy.KiCad()` resolves the socket from `KICAD_API_SOCKET` if set (that env var is
  injected by KiCad when it launches plugins), else falls back to `/tmp/kicad/api.sock`.
  For headless sessions we pass the private path explicitly.

## Gotchas

- `xvfb-run -a` allocates a free display; two stale KiCad instances silently fight
  over one default socket — always give each instance its own TMPDIR.
- `kicad-demos` package supplies test boards at `/usr/share/kicad/demos` (the
  `microwave` demo is our env-check fixture).
- pcbnew needs ~10–20 s from launch to API-ready on this box; the harness allows 60 s.
