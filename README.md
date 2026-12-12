# leela-endgames

Interpretability experiments on [Leela Chess Zero](https://lczero.org/), using endgame tablebases as ground truth.

For any position with 5 or fewer pieces, the [Syzygy tablebases](https://syzygy-tables.info/) give the exact result with perfect play. So we can find positions where Leela's neural network is *wrong*, then look inside the network to see *why*.

## Plan

1. **Find the gaps.** Sample endgame positions, ask Leela's network for its evaluation (no search), compare with the tablebase, and group the errors by endgame type.
2. **Probe.** For one concept where Leela struggles (e.g. "can the king catch the pawn?"), train linear probes on the network's activations to see whether and where it computes that concept.
3. **Find the mechanism.** Use activation patching to find which layers and attention heads carry the concept.
4. **Optional:** train sparse autoencoders on endgame activations.

## How this repo is built

Each piece of work lands as a small pull request. Each PR description explains the concepts it relies on and links to reading, so the PRs together form a learning log.

## Setup

Requires macOS or Linux, [uv](https://docs.astral.sh/uv/), and [lc0](https://github.com/LeelaChessZero/lc0) (`brew install lc0`).

```bash
uv sync
./scripts/download.sh   # Leela network + Syzygy 3-4-5 tablebases (~1 GB) into data/
```

## Prior work

- Jenner et al. (2024), [Evidence of Learned Look-Ahead in a Chess-Playing Neural Network](https://arxiv.org/abs/2406.00877)
- McGrath et al. (2022), [Acquisition of Chess Knowledge in AlphaZero](https://www.pnas.org/doi/10.1073/pnas.2206625119)
- Karvonen (2024), [Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models](https://arxiv.org/abs/2403.15498)
