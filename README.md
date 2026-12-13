# leela-endgames

Interpretability experiments on [Leela Chess Zero](https://lczero.org/), using endgame tablebases as ground truth.

For any position with 5 or fewer pieces, the [Syzygy tablebases](https://syzygy-tables.info/) give the exact result with perfect play. So we can find positions where Leela's neural network is *wrong*, then look inside the network to see *why*.

## Plan

1. **Find the gaps.** Sample endgame positions, ask Leela's network for its evaluation (no search), compare with the tablebase, and group the errors by endgame type.
2. **Read neurons.** In endgames where Leela struggles, treat each MLP neuron as a function of the position (one value per square): collect its top-activating positions, guess the pattern, test the guess with hand-edited positions checked against the tablebase (move the king one square, move an unrelated piece), check weak activations and pattern matches where it stays silent, and see what its output pushes the value head toward. This also tests Cammarata's claim in "Neural Networks Are Already Clean" (Goodfire, Oct 2026) that most neurons have one main job, so SAEs may not be needed first.
3. **Probe.** For one concept where Leela struggles (e.g. "can the king catch the pawn?"), train linear probes on the network's activations to see whether and where it computes that concept.
4. **Find the mechanism.** Use activation patching to find which layers and attention heads carry the concept.
5. **Optional:** train sparse autoencoders on endgame activations. This lets us compare SAE features with what neuron reading found.

## How this repo is built

Each piece of work lands as a small pull request. Each PR description explains the concepts it relies on and links to reading, so the PRs together form a learning log.

## Setup

Requires macOS or Linux, [uv](https://docs.astral.sh/uv/), and [lc0](https://github.com/LeelaChessZero/lc0) 0.30 or newer (`brew install lc0`).

```bash
uv sync
./scripts/download.sh   # Leela network (pinned, checksummed) + Syzygy 3-4-5 tablebases (~1 GB) into data/
```

On Linux there's no lc0 package, so build it with the CPU (BLAS) backend:

```bash
sudo apt-get install -y libopenblas-dev libeigen3-dev ninja-build && pip install meson
git clone --depth 1 --branch v0.32.1 --recurse-submodules https://github.com/LeelaChessZero/lc0
cd lc0 && ./build.sh release -Dblas=true -Dopenblas=true -Dgtest=false
# then put build/release/lc0 on your PATH (or point the LC0 env var at it)
```

If meson can't find Eigen and tries to download it, change `cc.has_header('Eigen/Core')` in
`meson.build` to `cc.has_header('Eigen/Core', dependencies: eigen_dep)`. The code picks the
`metal` backend on macOS and `blas` elsewhere; set `LC0_BACKEND` to override.

## Step 1: find the gaps

```bash
uv run src/find_gaps.py     # ~45k positions; about 35 min on 4 CPU cores
uv run src/report.py        # writes reports/gaps.md
uv run src/rule50_sweep.py  # does the network read the 50-move counter?
```

## Prior work

- Jenner et al. (2024), [Evidence of Learned Look-Ahead in a Chess-Playing Neural Network](https://arxiv.org/abs/2406.00877)
- McGrath et al. (2022), [Acquisition of Chess Knowledge in AlphaZero](https://www.pnas.org/doi/10.1073/pnas.2206625119)
- Cammarata (2026), [Neural Networks Are Already Clean](https://already-clean.goodfire.com/)
- Karvonen (2024), [Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models](https://arxiv.org/abs/2403.15498)
