# Step 1: Leela's raw network vs the tablebase

One row per endgame. *Accuracy by true result* asks: of the positions
that really are wins (draws, losses for the side to move), how often
did Leela's most likely result match? That avoids the base-rate trap
where an endgame is 99% wins.

| endgame | n | win acc | draw acc | loss acc | confidently wrong | mean value error | top move keeps result |
|---|---|---|---|---|---|---|---|
| KPvK | 2000 | 100% (832) | 100% (549) | 100% (619) | 0.0% | 0.001 | 100.0% |
| KPvKP | 2000 | 99% (804) | 98% (659) | 100% (537) | 0.1% | 0.006 | 99.9% |
| KRvKP | 2000 | 100% (895) | 96% (259) | 100% (846) | 0.1% | 0.005 | 100.0% |
| KRPvKR | 2000 | 95% (645) | 98% (1045) | 98% (310) | 0.2% | 0.021 | 99.2% |
| KRvKB | 2000 | 98% (127) | 100% (1864) | 89% (9) | 0.1% | 0.002 | 100.0% |
| KRvKN | 2000 | 95% (273) | 99% (1644) | 95% (83) | 0.1% | 0.017 | 99.4% |
| KQvKR | 2000 | 100% (888) | 97% (66) | 100% (1046) | 0.1% | 0.002 | 100.0% |
| KQvKP | 2000 | 100% (732) | 100% (143) | 100% (1125) | 0.0% | 0.000 | 100.0% |
| KBPvK | 2000 | 100% (1021) | 100% (99) | 100% (880) | 0.0% | 0.000 | 100.0% |
| KBNvK | 2000 | 100% (1096) | 94% (16) | 100% (888) | 0.0% | 0.001 | 100.0% |
| KBBvK | 2000 | 100% (1038) | – | 100% (962) | 0.0% | 0.000 | 100.0% |
| KNNvK | 2000 | – | 100% (2000) | – | 0.0% | 0.000 | 100.0% |

## Does search fix the confident mistakes?

Share of confidently wrong positions where, after search, Leela gives
the true result at least 10%:

- 100 nodes: 14/14 fixed
- 1000 nodes: 14/14 fixed

## Does search fix the bad moves?

Positions where the network's top move throws away the result:

- 100 nodes: 27/30 fixed
- 1000 nodes: 30/30 fixed

## Worst confident mistakes

Sorted so that mistakes search *doesn't* fix come first.

| endgame | truth | Leela W/D/L | P(truth) raw | 100n | 1000n | position |
|---|---|---|---|---|---|---|
| KRvKN | win | 0.03/0.97/0.00 | 0.03 | 0.45 | 0.75 | [8/8/8/7R/8/4K3/1n6/3k4 w - - 0 1](https://lichess.org/analysis/standard/8/8/8/7R/8/4K3/1n6/3k4_w_-_-_0_1) |
| KRPvKR | loss | 0.00/0.92/0.08 | 0.08 | 0.22 | 0.80 | [8/K1k3P1/2r5/8/8/8/7R/8 b - - 0 1](https://lichess.org/analysis/standard/8/K1k3P1/2r5/8/8/8/7R/8_b_-_-_0_1) |
| KRPvKR | draw | 0.00/0.01/0.99 | 0.01 | 0.65 | 0.88 | [8/4R3/4K3/4P3/8/6k1/8/1r6 b - - 0 1](https://lichess.org/analysis/standard/8/4R3/4K3/4P3/8/6k1/8/1r6_b_-_-_0_1) |
| KRPvKR | win | 0.09/0.91/0.00 | 0.09 | 0.62 | 0.88 | [8/1K6/4kr2/8/3P4/8/3R4/8 w - - 0 1](https://lichess.org/analysis/standard/8/1K6/4kr2/8/3P4/8/3R4/8_w_-_-_0_1) |
| KRPvKR | draw | 0.00/0.09/0.91 | 0.09 | 0.76 | 0.90 | [8/8/3R4/8/5K2/8/3P4/4rk2 b - - 0 1](https://lichess.org/analysis/standard/8/8/3R4/8/5K2/8/3P4/4rk2_b_-_-_0_1) |
| KRPvKR | win | 0.08/0.92/0.00 | 0.08 | 0.74 | 0.90 | [8/2k5/6P1/3r4/5R2/8/8/5K2 w - - 0 1](https://lichess.org/analysis/standard/8/2k5/6P1/3r4/5R2/8/8/5K2_w_-_-_0_1) |
| KQvKR | draw | 0.00/0.04/0.96 | 0.04 | 0.74 | 0.92 | [8/8/8/8/2K5/3Q4/7r/2k5 b - - 0 1](https://lichess.org/analysis/standard/8/8/8/8/2K5/3Q4/7r/2k5_b_-_-_0_1) |
| KPvKP | win | 0.04/0.96/0.00 | 0.04 | 0.81 | 0.93 | [8/8/k7/3p2K1/8/5P2/8/8 b - - 0 1](https://lichess.org/analysis/standard/8/8/k7/3p2K1/8/5P2/8/8_b_-_-_0_1) |
| KRvKP | draw | 0.00/0.09/0.91 | 0.09 | 0.83 | 0.93 | [8/7K/6p1/8/8/8/6k1/4R3 b - - 0 1](https://lichess.org/analysis/standard/8/7K/6p1/8/8/8/6k1/4R3_b_-_-_0_1) |
| KRvKN | draw | 0.97/0.03/0.00 | 0.03 | 0.85 | 0.95 | [1k6/8/8/K7/8/3R4/5n2/8 w - - 0 1](https://lichess.org/analysis/standard/1k6/8/8/K7/8/3R4/5n2/8_w_-_-_0_1) |
| KPvKP | draw | 0.00/0.09/0.91 | 0.09 | 0.77 | 0.95 | [8/K7/8/7k/Pp6/8/8/8 w - - 0 1](https://lichess.org/analysis/standard/8/K7/8/7k/Pp6/8/8/8_w_-_-_0_1) |
| KRvKB | win | 0.10/0.90/0.00 | 0.10 | 0.87 | 0.95 | [3R4/8/8/8/k7/8/b2K4/8 w - - 0 1](https://lichess.org/analysis/standard/3R4/8/8/8/k7/8/b2K4/8_w_-_-_0_1) |
| KPvKP | draw | 0.00/0.07/0.93 | 0.07 | 0.93 | 0.97 | [8/3P4/8/8/8/4K3/7p/7k b - - 0 1](https://lichess.org/analysis/standard/8/3P4/8/8/8/4K3/7p/7k_b_-_-_0_1) |
| KRvKP | win | 0.03/0.97/0.00 | 0.03 | 0.89 | 0.98 | [8/K7/8/3k4/8/1p6/8/5R2 w - - 0 1](https://lichess.org/analysis/standard/8/K7/8/3k4/8/1p6/8/5R2_w_-_-_0_1) |
