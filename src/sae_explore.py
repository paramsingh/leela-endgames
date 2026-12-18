import json, sys
sys.path.insert(0, "src")
import numpy as np, torch, chess
from collections import Counter
from describe_neurons import position_pool
from sae import ACTS, MODEL, NAME, TEST, TRAIN, SAE, STATE, D
from tablebase import Tablebase
state = json.load(open(STATE)); acts = np.load(ACTS, mmap_mode="r")
sample = np.asarray(acts[np.random.default_rng(1).choice(TRAIN[1]*64, 50000, replace=False)], dtype=np.float32)
scale = float(np.sqrt((sample**2).sum(1).mean()/D))
sae = SAE(); sae.load_state_dict(torch.load(MODEL)); sae.eval()
fens = position_pool()[NAME[0]:TEST[1]]
def sig(f):
    b = chess.Board(f); w = "".join(chess.piece_symbol(p.piece_type).upper() for p in sorted(b.piece_map().values(), key=lambda p:-p.piece_type) if p.color)
    k = "".join(chess.piece_symbol(p.piece_type).upper() for p in sorted(b.piece_map().values(), key=lambda p:-p.piece_type) if not p.color)
    return w + "v" + k
sigs = [sig(f) for f in fens]
lats = [n["latent"] for n in state["named"]]
lo, hi = NAME[0]*64, TEST[1]*64
Z = []
for s0 in range(lo, hi, 8192):
    x = torch.from_numpy(np.asarray(acts[s0:min(s0+8192, hi)], dtype=np.float32)/scale)
    with torch.no_grad(): Z.append(sae.encode(x).numpy()[:, lats])
Z = np.concatenate(Z).reshape(len(fens), 64, len(lats)) > 0
nsig = len(set(sigs)); print("positions", len(fens), "signatures", nsig)
rows = []
for c, j in enumerate(lats):
    pos = Z[:, :, c].any(1); per = Z[:, :, c].sum(1)[pos]
    sc = Counter(np.array(sigs)[pos]); top, cnt = sc.most_common(1)[0]
    base = Counter(sigs)[top]
    rows.append((j, pos.mean(), per.mean(), top, cnt/pos.sum(), cnt/base))
    print(f"{j:5d} positions {pos.mean():6.1%} tokens/pos {per.mean():5.1f} top sig {top:8s} share {cnt/pos.sum():5.0%} of that sig's positions {cnt/base:5.0%}")
json.dump([dict(latent=int(r[0]), pos=float(r[1]), per=float(r[2]), sig=r[3], share=float(r[4]), cover=float(r[5])) for r in rows], open("results/sae/explore.json","w"))
