#!/usr/bin/env bash
# Build the py3.9 venv (converter + collector) at <repo>/.venv, working around
# MineRL 0.4.4 packaging issues:
#  1. gym==0.19.0 metadata is rejected by modern resolvers/setuptools (and by
#     uv) -> pinned pip 23 + setuptools 65 in-venv, --no-build-isolation.
#     Use this script, not `uv sync`.
#  2. MixinGradle:dcfaf61 (gradle buildscript dep) is not on jitpack
#     -> the jar is mirrored in vendor/maven_repo (with a hand-written pom);
#        the sdist's Malmo build.gradle is patched to consult it first.
# The gradle Minecraft build runs inside pip install and needs java 8 + internet.
# Takes ~20 min. Idempotent: rerunning skips whatever is already installed.
# Behind a proxy, export https_proxy first: it is handed to java, since gradle
# ignores the http(s)_proxy variables. The build tree + caches stay on local disk.
#
#   bash scripts/install_minerl.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# java 8 from an environment module where one exists, else whatever is on PATH.
if ! type module >/dev/null 2>&1; then source /etc/profile 2>/dev/null || true; fi
module load jdk/8u141-b15 2>/dev/null || true
java -version

if [ -n "${https_proxy:-}" ]; then
  proxy=${https_proxy#*://}
  export JAVA_TOOL_OPTIONS="-Dhttp.proxyHost=${proxy%:*} -Dhttp.proxyPort=${proxy##*:} -Dhttps.proxyHost=${proxy%:*} -Dhttps.proxyPort=${proxy##*:}${JAVA_TOOL_OPTIONS:+ $JAVA_TOOL_OPTIONS}"
fi
# mktemp below (the minerl build tree, which holds gradle's own cache) and pip's cache go
# to local disk: shared filesystems are slow for ~15k small files.
export TMPDIR=${TMPDIR:-/tmp/$USER-mcinstall}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$TMPDIR/pip-cache}
mkdir -p "$TMPDIR"

[ -d .venv ] || uv venv --python 3.9 .venv
uv pip install --python .venv/bin/python 'setuptools==65.5.0' 'wheel==0.38.4' 'pip==23.0.1'

# Converter + collector stack, py3.9-era pins (torch 2.7.0 ships cp39 wheels).
.venv/bin/python -m pip install --no-build-isolation \
    'numpy==1.23.5' 'gym==0.19.0' \
    'torch==2.7.0' 'webdataset==0.2.86' 'braceexpand==0.1.7' \
    'matplotlib==3.9.4' 'imageio==2.31.1' 'imageio-ffmpeg==0.4.9' 'pillow==11.3.0' \
    'hydra-core==1.3.2'

# Browser apps (mc-ui, mc-orbit-ui) and fastapi's TestClient. Pinned to the versions in
# requirements.lock.txt so a reinstall is the same env.
.venv/bin/python -m pip install --no-build-isolation \
    'fastapi==0.128.8' 'uvicorn==0.39.0' 'httpx==0.28.1'

# Resolve a package's .deb path from the jammy dists index. The pool listing
# mixes every Ubuntu series, so "newest by version" can silently pick a noble
# build needing a newer glibc than the nodes have. archive.ubuntu.com can reset
# long connections; point UBUNTU_MIRROR at a nearby mirror if it does.
UBUNTU_MIRROR=${UBUNTU_MIRROR:-http://archive.ubuntu.com/ubuntu}
jammy_deb() {  # $1 = component (main|universe), $2 = package name
  # No early exit in awk: closing the pipe mid-stream SIGPIPEs zcat, which
  # aborts the whole script under pipefail.
  curl -fsSL --retry 3 "$UBUNTU_MIRROR/dists/jammy/$1/binary-amd64/Packages.gz" \
    | zcat | awk -v p="$2" '$1=="Package:"{f=($2==p)} f&&$1=="Filename:"{print $2; f=0}'
}

# LWJGL2 shells out to `xrandr` at runtime and cluster nodes do not ship it;
# fetch the jammy binaries into vendor/bin (gitignored -- rebuilt here, so no
# ELF blobs live in git). glxinfo/glxgears ride along for GLX triage.
if [ ! -x vendor/bin/xrandr ]; then
  mkdir -p vendor/bin
  TMP=$(mktemp -d)
  fn=$(jammy_deb main x11-xserver-utils)
  (cd "$TMP" && curl -fsSL --retry 3 -O "$UBUNTU_MIRROR/$fn" \
    && ar x "$(basename "$fn")" && tar xf data.tar.* && cp usr/bin/xrandr "$ROOT/vendor/bin/")
  fn=$(jammy_deb universe mesa-utils-bin) \
    && (cd "$TMP" && curl -fsSL --retry 3 -O "$UBUNTU_MIRROR/$fn" \
        && ar x "$(basename "$fn")" && tar xf data.tar.* \
        && cp usr/bin/glxinfo.* "$ROOT/vendor/bin/glxinfo" \
        && cp usr/bin/glxgears.* "$ROOT/vendor/bin/glxgears") \
    || echo "WARN: glxinfo/glxgears fetch failed (triage tools only); continuing"
  chmod +x "$ROOT"/vendor/bin/* && rm -rf "$TMP"
fi

# GPU rendering: VirtualGL's EGL backend renders the client's GLX on the GPU
# under plain Xvfb (the MineRL docs' recipe; CPU llvmpipe is 2-3x slower). No
# module or root path exists for it, so the release deb is fetched from GitHub
# and relocated; .vglrun.vars64 (sourced by vglrun) points the loader at the
# relocated faker libs. Runtime also needs libXv (scripts/run_headless.sh
# loads it as a module where one exists).
if [ ! -x vendor/virtualgl/bin/vglrun ]; then
  TMP=$(mktemp -d)
  # Pinned VirtualGL release.
  VGL_VERSION=${VGL_VERSION:-3.1.5}
  url=https://github.com/VirtualGL/virtualgl/releases/download/$VGL_VERSION/virtualgl_${VGL_VERSION}_amd64.deb
  (cd "$TMP" && curl -fsSL --retry 3 -O "$url" && ar x virtualgl_*_amd64.deb && tar xf data.tar.*)
  mkdir -p vendor/virtualgl/bin vendor/virtualgl/lib
  cp -r "$TMP"/opt/VirtualGL/bin/. vendor/virtualgl/bin/
  cp "$TMP"/usr/lib/lib*faker*.so vendor/virtualgl/lib/
  cat > vendor/virtualgl/bin/.vglrun.vars64 <<'VARS'
# Sourced by vglrun (MYPATH = its own dir): point the loader at the relocated
# faker libs (the deb's /usr/lib -> this prefix's lib/), so
# LD_PRELOAD=libvglfaker.so resolves outside the system paths.
LD_LIBRARY_PATH=$MYPATH/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export LD_LIBRARY_PATH
VARS
  chmod +x vendor/virtualgl/bin/* vendor/virtualgl/bin/.vglrun.vars64
  rm -rf "$TMP"
fi

if ! .venv/bin/python -c "import minerl" 2>/dev/null; then
  WORK=$(mktemp -d)
  trap 'rm -rf "$WORK"' EXIT
  .venv/bin/python -m pip download minerl==0.4.4 --no-deps --no-build-isolation -d "$WORK"
  tar xzf "$WORK"/minerl-0.4.4.tar.gz -C "$WORK"

  BG="$WORK/minerl-0.4.4/minerl/Malmo/Minecraft/build.gradle"
  python3 - "$BG" "$ROOT/vendor/maven_repo" <<'EOF'
import sys
path, repo = sys.argv[1], sys.argv[2]
src = open(path).read()
anchor = "        maven { url 'https://jitpack.io' }"
patch = f"        maven {{ url 'file://{repo}' }}\n"
assert anchor in src, "build.gradle layout changed; patch by hand"
open(path, "w").write(src.replace(anchor, patch + anchor, 1))
print("patched", path)
EOF

  # Metric depth. Stock Malmo autoscales the depth buffer per frame into the alpha byte, which
  # cannot be inverted, so fold DepthProducerImplementation's linearization into VideoProducer.
  # want_depth frames become W*H*4 (RGBA) + W*H*4 (float32 depth in blocks); read them with
  # env.spec POVWithDepthObservation / DepthObservation, not stock POVObservation.
  VP="$WORK/minerl-0.4.4/minerl/Malmo/Minecraft/src/main/java/com/microsoft/Malmo/MissionHandlers/VideoProducerImplementation.java"
  python3 - "$VP" <<'EOF'
import sys

path = sys.argv[1]
src = open(path).read()

size_old = ("        return this.videoParams.getWidth() * this.videoParams.getHeight() * "
            "(this.videoParams.isWantDepth() ? 4 : 3);")
size_new = ("        // PATCHED (MinecraftDataGen): RGBA plane + a float32 linear depth plane.\n"
            "        return this.videoParams.getWidth() * this.videoParams.getHeight() * "
            "(this.videoParams.isWantDepth() ? 8 : 3);")
assert size_old in src, "VideoProducer buffer-size line changed; patch by hand"
src = src.replace(size_old, size_new, 1)

start = src.index("        // Now convert the depth buffer into values from 0-255")
end = src.index("        // Reset depth buffer ready for next read:")
body = """        // PATCHED (MinecraftDataGen): linear metric depth as float32, replacing the
        // stock per-frame-autoscaled 8-bit alpha. Conversion and planes are taken verbatim
        // from DepthProducerImplementation; zFar follows the client render distance, so it
        // must be pinned and recorded with any data collected through this path.
        float zNear = 0.05F;
        float zFar = (float)(Minecraft.getMinecraft().gameSettings.renderDistanceChunks * 16) * MathHelper.SQRT_2;
        int depthBase = width * height * 4;
        for (int i = 0; i < width * height; i++)
        {
            float f = this.depthBuffer.get(i);
            f = 2.0f * f - 1.0f;
            float zLinear = 2.0f * zNear * zFar / (zFar + zNear - f * (zFar - zNear));
            buffer.putFloat(depthBase + i * 4, zLinear);
        }
"""
src = src[:start] + body + src[end:]

if "import net.minecraft.util.math.MathHelper;" not in src:
    src = src.replace("import net.minecraft.client.Minecraft;",
                      "import net.minecraft.client.Minecraft;\n"
                      "import net.minecraft.util.math.MathHelper;", 1)

open(path, "w").write(src)
print("patched", path)
EOF

  .venv/bin/python -m pip install --no-build-isolation "$WORK/minerl-0.4.4"
fi

# Restore numpy 1.23: minerl's install pulls numpy 2 (through opencv-python), which minerl
# 0.4.4 / gym 0.19 cannot use. opencv-python 4.8.1.78 still accepts numpy 1.23.
.venv/bin/python -m pip install --no-build-isolation 'numpy==1.23.5' 'opencv-python==4.8.1.78'

# Editable install materializes the console scripts (mc-*, lint). Build
# isolation stays on here: our own package builds with hatchling, and only the
# legacy gym/minerl steps above need the pinned in-venv toolchain.
.venv/bin/python -m pip install --no-deps -e .

# Define every sound event with no audio. The Forge jar ships no sound assets, so a headless
# client otherwise logs ~1000 "Missing sound for event" warnings. See
# minecraft_datagen/env/sounds.py.
.venv/bin/python -c "from minecraft_datagen.env.sounds import install; print(install())"

.venv/bin/python - <<'EOF'
import cv2
import numpy

import minecraft_datagen  # noqa: F401
import minerl  # noqa: F401

assert numpy.__version__ == "1.23.5", f"numpy {numpy.__version__}, expected 1.23.5"
assert cv2.__version__ == "4.8.1", f"opencv {cv2.__version__}, expected 4.8.1 (opencv-python 4.8.1.78)"
print("venv OK")
EOF
.venv/bin/python -m pip check
