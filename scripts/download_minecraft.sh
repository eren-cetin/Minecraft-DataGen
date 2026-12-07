#!/usr/bin/env bash
# Download the raw TECO Minecraft dataset from the Internet Archive.
# Adapted from the TECO repo's scripts/download/minecraft.sh (github.com/wilson1yan/teco).
# Needs curl (default) or the `ia` CLI from the internetarchive package.
# 11 tar parts are fetched, concatenated, unpacked, then removed -- budget roughly 2x the
# dataset size (~211 GB unpacked) in free space at the target while unpacking.
#
# Usage (from anywhere):
#   ./scripts/download_minecraft.sh [target_dir] [n_parallel]   # target_dir default: ./data/minecraft
set -euo pipefail

IA="${IA:-ia}"
TARGET=${1:-data/minecraft}

mkdir -p "$TARGET"
cd "$TARGET"

# Parts fetch in parallel; IA throttles per connection, so N_PAR streams ~ N_PAR x speed.
# FETCHER=curl (default, resumable with -C -) or FETCHER=ia (the internetarchive CLI). Reruns
# skip finished parts, and curl continues partial .tmp files. One log per part.
N_PAR=${2:-4}
FETCHER=${FETCHER:-curl}

fetch_part_curl() {
    i=$1
    item="minecraft_marsh_dataset_$i"
    # Try the item's canonical servers (metadata API) first, the archive.org/download redirect
    # last. -f keeps an error page out of the .tmp; --retry-all-errors and the timeouts turn
    # connection resets and stalled mirrors into resumed retries, then the next server.
    urls=$(curl -fsSL --retry 3 "https://archive.org/metadata/$item" | python3 -c '
import json, sys
m = json.load(sys.stdin)
for s in dict.fromkeys(m.get("workable_servers") or [m["d1"], m["d2"]]):
    print("https://%s%s/minecraft.tar.part%s" % (s, m["dir"], sys.argv[1]))' "$i" 2>/dev/null || true)
    for url in $urls "https://archive.org/download/$item/minecraft.tar.part$i"; do
        echo "== $url" >> "download.part$i.log"
        if curl -fSL -C - --retry 9 --retry-all-errors --retry-delay 5 --connect-timeout 30 \
                --speed-limit 10000 --speed-time 120 \
                -o "minecraft.tar.part$i.tmp" "$url" >> "download.part$i.log" 2>&1; then
            mv "minecraft.tar.part$i.tmp" "minecraft.tar.part$i"
            return 0
        fi
    done
    return 1
}

fetch_part_ia() {
    i=$1
    "$IA" download "minecraft_marsh_dataset_$i" "minecraft.tar.part$i" > "download.part$i.log" 2>&1
    mv "minecraft_marsh_dataset_$i/minecraft.tar.part$i" .
    rmdir "minecraft_marsh_dataset_$i"
}

fetch_part() {
    if [ ! -f "minecraft.tar.part$1" ]; then
        "fetch_part_$FETCHER" "$1"
    fi
}
export -f fetch_part fetch_part_curl fetch_part_ia
export IA FETCHER
printf '%s\n' aa ab ac ad ae af ag ah ai aj ak | xargs -n1 -P "$N_PAR" -I{} bash -c 'fetch_part {}'
rm -f download.part*.log

# The archive has a single top-level minecraft/ directory; strip it so train/ and test/
# land directly in TARGET, which is where convert_minecraft.sh's RAW_ROOT looks for them.
cat minecraft.tar.part* | tar x --strip-components=1

rm minecraft.tar.part*
