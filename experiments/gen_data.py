"""Generate (cache) training sets and streams.  python experiments/gen_data.py heat|burgers seeds..."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eisf import data as D

if __name__ == "__main__":
    kind = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] if len(sys.argv) > 2 else [0, 1, 2]
    t = time.time(); D.training_set(kind); print(kind, "training set", round(time.time() - t), "s", flush=True)
    for sd in seeds:
        for sc in D.SCENARIOS:
            t = time.time(); D.stream(kind, sc, sd); print(kind, sc, sd, round(time.time() - t), "s", flush=True)
