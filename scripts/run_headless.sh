#!/usr/bin/env bash
# Run a minecraft_datagen CLI headless: java 8 (environment module if one is
# available, else whatever is on PATH), xvfb wrapper, and the headless
# traps documented in the README:
#   - Some clusters set LIBGL_ALWAYS_INDIRECT=1 globally in /etc/environment,
#     which forces indirect GLX; modern Xorg rejects indirect contexts, so every
#     GL client dies with X BadValue at X_GLXCreateNewContext. Unset it and the
#     stock Xvfb serves direct llvmpipe GL 4.5.
#   - LWJGL2 enumerates display modes by shelling out to `xrandr` (often not
#     installed on compute nodes; install_minerl.sh fetches one into vendor/bin) and dies
#     with AIOOBE: 0 without it.
#   - xvfb-run's default 8-bit screen kills LWJGL's pixel-format init; RANDR
#     must be enabled for the mode listing.
#
#   bash scripts/run_headless.sh -m minecraft_datagen.cli.probe_env --out outputs/probe
#   bash scripts/run_headless.sh -m minecraft_datagen.cli.build_retrieval n_samples=4 jobs=1
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"  # python -m minecraft_datagen... resolves from the repo root cwd

# Non-interactive ssh shells have no `module` function; pull in the profile.
if ! type module >/dev/null 2>&1; then source /etc/profile 2>/dev/null || true; fi
module load jdk/8u141-b15 2>/dev/null || true

unset LIBGL_ALWAYS_INDIRECT
export PATH="$ROOT/vendor/bin:$PATH"

# Malmo copies the whole Minecraft dir per instance; keep that on local disk.
export TMPDIR=${TMPDIR:-/tmp/$USER-mcret}
mkdir -p "$TMPDIR"

# GPU rendering via VirtualGL's EGL backend (per the MineRL performance docs:
# xvfb/llvmpipe CPU rendering is 2-3x slower). vglrun intercepts the client's
# GLX and renders on the GPU headlessly; Xvfb keeps serving the 2D side. The
# faker needs libXv (loaded as an environment module where one exists, else
# the system library). Auto-enabled when the GPU and the fetched VirtualGL are
# present; NO_VGL=1 forces the CPU llvmpipe path. VirtualGL and xrandr are
# fetched binaries in vendor/ (see scripts/install_minerl.sh).
VGL=""
RENDER="CPU(llvmpipe)"
if [ -z "${NO_VGL:-}" ] && [ -x "$ROOT/vendor/virtualgl/bin/vglrun" ] \
   && nvidia-smi -L >/dev/null 2>&1; then
  module load stack/2025-06 gcc/12.2.0 libxv/1.0.12 2>/dev/null || true
  VGL="$ROOT/vendor/virtualgl/bin/vglrun -d ${VGL_DEVICE:-egl0}"
  RENDER="GPU(vgl:${VGL_DEVICE:-egl0})"
fi

echo "==== $(date '+%F %T') $(hostname) java=$(java -version 2>&1 | head -1) | render=$RENDER ===="
exec xvfb-run -a -s "-screen 0 1024x768x24 -ac +extension GLX +extension RANDR +render -noreset" \
     $VGL "$ROOT/.venv/bin/python" "$@"
