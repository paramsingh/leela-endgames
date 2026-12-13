#!/usr/bin/env bash
# One-off: upload the downloaded network and tablebases to a GitHub release,
# so download.sh can fetch them from GitHub instead of the slow upstream
# servers. Normally run by a manual "Publish data release" GitHub Actions
# workflow (see the step 1 PR). To run it yourself instead, you need a gh CLI
# that's logged in and can create releases on this repo.
set -euo pipefail

cd "$(dirname "$0")/.."
TAG="data-v1"   # keep in step with MIRROR_TAG in download.sh
NET="data/nets/768x15x24h-t82-swa-7464000.pb.gz"
TAR="data/syzygy-345.tar"

./scripts/download.sh   # re-verifies every checksum before we publish anything

echo "Packing tablebases into $TAR..."
tar -cf "$TAR" -C data/syzygy $(cut -d' ' -f3 scripts/syzygy-345.sha256)

gh release create "$TAG" "$NET" "$TAR" \
  --title "Data mirror $TAG: Leela T82 net + Syzygy 3-4-5" \
  --notes "Unmodified copies of the large inputs scripts/download.sh needs, because the upstream servers can be slow.

- \`$(basename "$NET")\`: Leela Chess Zero network, from https://storage.lczero.org/files/
- \`syzygy-345.tar\`: the 290 Syzygy 3-4-5 piece WDL (.rtbw) and DTZ (.rtbz) files, from https://tablebase.lichess.ovh/tables/standard/

download.sh checks the network against the SHA-256 it pins and each tablebase file against scripts/syzygy-345.sha256."
rm "$TAR"
echo "Published release $TAG."
