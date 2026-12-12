#!/usr/bin/env bash
# Downloads the two big inputs this project needs into data/ (which git ignores):
#   1. A Leela Chess Zero network (the weights lc0 runs).
#   2. The Syzygy 3-4-5 piece tablebases (~1 GB): the ground truth.
#
# Both come from this repo's GitHub release (MIRROR_TAG) when it exists,
# because the upstream servers can be slow, and from upstream otherwise.
# Either way every file is checked against a pinned SHA-256, so the source
# doesn't matter. scripts/publish_data_release.sh creates the release.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/nets data/syzygy

MIRROR_TAG="data-v1"
MIRROR="https://github.com/paramsingh/leela-endgames/releases/download/$MIRROR_TAG"

# The network is pinned: every result in this repo is about *this* set of
# weights. It's T82 (the 82nd training run), a transformer with a 768-wide
# embedding, 15 encoder layers and 24 attention heads, saved at training step
# 7,464,000 with stochastic weight averaging ("swa"). Needs lc0 >= 0.30.
# If you change it, update NET_SHA256 and say so in the results.
NET_NAME="768x15x24h-t82-swa-7464000.pb.gz"
NET_UPSTREAM="https://storage.lczero.org/files/$NET_NAME"
NET_SHA256="98c8e077647092b7645c683bc60ca0c888b4904d9981a63a70ac47b0c4501b88"
NET_FILE="data/nets/$NET_NAME"

# Syzygy files are checked one by one against this manifest.
TB_MANIFEST="scripts/syzygy-345.sha256"
TB_UPSTREAM="https://tablebase.lichess.ovh/tables/standard"

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

# --- Network -----------------------------------------------------------------

if [ -f "$NET_FILE" ] && [ "$(sha256 "$NET_FILE")" = "$NET_SHA256" ]; then
  echo "Network already present."
else
  rm -f "$NET_FILE"
  echo "Downloading Leela network from the GitHub release..."
  if ! curl -fL --retry 3 -o "$NET_FILE" "$MIRROR/$NET_NAME"; then
    echo "Not on the release; downloading from storage.lczero.org instead..."
    curl -fL --retry 3 -o "$NET_FILE" "$NET_UPSTREAM"
  fi
  actual=$(sha256 "$NET_FILE")
  if [ "$actual" != "$NET_SHA256" ]; then
    echo "Checksum mismatch for $NET_FILE" >&2
    echo "  expected $NET_SHA256" >&2
    echo "  got      $actual" >&2
    exit 1
  fi
  echo "Network checksum OK."
fi

# --- Tablebases --------------------------------------------------------------

tb_ok() {  # true if every file in the manifest is present with the right hash
  (cd data/syzygy && while read -r hash name; do
     [ -f "$name" ] && [ "$(sha256 "$name")" = "$hash" ] || exit 1
   done < "../../$TB_MANIFEST")
}

if tb_ok; then
  echo "Tablebases already present."
else
  echo "Downloading Syzygy 3-4-5 tablebases from the GitHub release (one ~1 GB tar)..."
  if curl -fL --retry 3 -o data/syzygy-345.tar "$MIRROR/syzygy-345.tar"; then
    tar -xf data/syzygy-345.tar -C data/syzygy
    rm data/syzygy-345.tar
  else
    rm -f data/syzygy-345.tar
    # WDL files (.rtbw) answer "win, draw or loss?"; DTZ files (.rtbz)
    # answer "how do I make progress?", which we need to judge Leela's moves.
    echo "Not on the release; downloading file by file from Lichess's mirror instead..."
    while read -r _ name; do
      kind=$([ "${name##*.}" = rtbw ] && echo wdl || echo dtz)
      echo "$kind $name"
    done < "$TB_MANIFEST" \
      | xargs -P 8 -n 2 sh -c '[ -f "data/syzygy/$2" ] || { curl -fsL --retry 3 -o "data/syzygy/$2.part" "'"$TB_UPSTREAM"'/3-4-5-$1/$2" && mv "data/syzygy/$2.part" "data/syzygy/$2"; }' _
  fi
  if ! tb_ok; then
    echo "Some tablebase files are missing or don't match $TB_MANIFEST." >&2
    echo "Delete the bad ones from data/syzygy and run this script again." >&2
    exit 1
  fi
  echo "Tablebase checksums OK."
fi

echo "Done: $(ls data/syzygy | grep -c rtb) tablebase files, net at $NET_FILE"
