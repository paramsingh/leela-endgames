#!/usr/bin/env bash
# Downloads the two big inputs this project needs into data/ (which git ignores):
#   1. A Leela Chess Zero network (the weights lc0 runs).
#   2. The Syzygy 3-4-5 piece tablebases (~1 GB): the ground truth.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/nets data/syzygy

NET_URL="https://storage.lczero.org/files/768x15x24h-t82-swa-7464000.pb.gz"
NET_FILE="data/nets/$(basename "$NET_URL")"
echo "Downloading Leela network (resumes a partial download)..."
curl -fL --retry 3 -C - -o "$NET_FILE" "$NET_URL" || [ $? -eq 33 ]

# Lichess's mirror is much faster than the other public ones. WDL files
# (.rtbw) answer "win, draw or loss?"; DTZ files (.rtbz) answer "how do I
# make progress?", which we need to judge Leela's moves.
TB_URL="https://tablebase.lichess.ovh/tables/standard"
for kind in wdl dtz; do
  echo "Downloading Syzygy 3-4-5 $kind tables (skips files already present)..."
  curl -fsL "$TB_URL/3-4-5-$kind/" \
    | grep -oE 'href="[^"]+\.rtb[wz]"' | sed 's/href="//;s/"//' \
    | xargs -P 8 -I{} sh -c '[ -f "data/syzygy/{}" ] || { curl -fsL --retry 3 -o "data/syzygy/{}.part" "'"$TB_URL/3-4-5-$kind"'/{}" && mv "data/syzygy/{}.part" "data/syzygy/{}"; }'
done

echo "Done: $(ls data/syzygy | grep -c rtb) tablebase files, net at $NET_FILE"
