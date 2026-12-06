"""Generate (cache) the v2 data: training sets, surrogate ensembles (rd) and the confirm2 streams with their directly
assimilated simulator answers.  python experiments/v2_gen.py KIND"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eisf import data as D, pipeline as PL
from experiments.v2_streams import SEEDS, fault_seed

if __name__ == "__main__":
    kind = sys.argv[1]
    t0 = time.time()
    D.training_set(kind); print(kind, "training set %.0f s" % (time.time() - t0), flush=True)
    mem = PL.ensemble(kind); cal = PL.calibration(kind, mem); print(kind, "ensemble %.0f s" % (time.time() - t0), flush=True)
    for sd in SEEDS["confirm2"]:
        for sc in D.SCENARIOS:
            t1 = time.time()
            PL.context2(kind, sc, sd, mem, cal, fault_seed(kind, sc, sd), mech="v2")
            print(kind, sc, sd, "%.0f s" % (time.time() - t1), flush=True)
