#!/usr/bin/env bash
# Downloads the two big inputs this project needs into data/ (which git ignores):
#   1. A Leela Chess Zero network (the weights lc0 runs).
#   2. The Syzygy 3-4-5 piece tablebases (~1 GB): the ground truth.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/nets data/syzygy

# The network is pinned: every result in this repo is about *this* set of
# weights. It's T82 (the 82nd training run), a transformer with a 768-wide
# embedding, 15 encoder layers and 24 attention heads, saved at training step
# 7,464,000 with stochastic weight averaging ("swa"). Needs lc0 >= 0.30.
# If you change it, update NET_SHA256 and say so in the results.
NET_URL="https://storage.lczero.org/files/768x15x24h-t82-swa-7464000.pb.gz"
NET_SHA256="98c8e077647092b7645c683bc60ca0c888b4904d9981a63a70ac47b0c4501b88"
NET_FILE="data/nets/$(basename "$NET_URL")"

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

echo "Downloading Leela network (resumes a partial download)..."
curl -fL --retry 3 -C - -o "$NET_FILE" "$NET_URL" || [ $? -eq 33 ]
actual=$(sha256 "$NET_FILE")
if [ "$actual" != "$NET_SHA256" ]; then
  echo "Checksum mismatch for $NET_FILE" >&2
  echo "  expected $NET_SHA256" >&2
  echo "  got      $actual" >&2
  echo "Delete the file and run this script again." >&2
  exit 1
fi
echo "Network checksum OK."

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
