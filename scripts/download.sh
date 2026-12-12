#!/usr/bin/env bash
# Downloads the two big inputs this project needs into data/ (which git ignores):
#   1. A Leela Chess Zero network (the weights lc0 runs).
#   2. The Syzygy 3-4-5 piece tablebases (~1 GB): the ground truth.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/nets data/syzygy

NET_URL="https://storage.lczero.org/files/768x15x24h-t82-swa-7464000.pb.gz"
NET_FILE="data/nets/$(basename "$NET_URL")"
if [ ! -f "$NET_FILE" ]; then
  echo "Downloading Leela network..."
  curl -fL --retry 3 -o "$NET_FILE" "$NET_URL"
fi

TB_URL="http://tablebase.sesse.net/syzygy/3-4-5"
echo "Downloading Syzygy 3-4-5 tablebases (skips files already present)..."
curl -fsL "$TB_URL/" \
  | grep -oE 'href="[^"]+\.rtb[wz]"' | sed 's/href="//;s/"//' \
  | xargs -P 8 -I{} sh -c '[ -f "data/syzygy/{}" ] || curl -fsL --retry 3 -o "data/syzygy/{}" "'"$TB_URL"'/{}"'

echo "Done: $(ls data/syzygy | wc -l | tr -d ' ') tablebase files, net at $NET_FILE"
