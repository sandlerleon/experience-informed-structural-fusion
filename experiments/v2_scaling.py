"""Computational scaling (descriptive, PREREGISTRATION_v2.md): wall-clock cost of the simulator at increasing heat-grid
resolution versus the fast path and the controller, measured on this machine (single CPU thread per call).
python experiments/v2_scaling.py -> results/v2_scaling.json   (run alone: timings)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eisf import data as D, physics as P, pipeline as PL, experience2 as X2, experience as X
from eisf import models as Mo

GRIDS = [31, 63, 127, 255]
REPS = {31: 15, 63: 7, 127: 3, 255: 2}


def tmed(f, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


if __name__ == "__main__":
    kind = "heat"
    rng = np.random.default_rng(5)
    p8 = D.draw(kind, 8, rng, "nominal")
    one = {k: v[:1] for k, v in p8.items()}
    out = {"grids": GRIDS, "t_sim": {}, "probe": {}}
    for n in GRIDS:
        out["t_sim"][n] = tmed(lambda: P.heat_solve(one, n), REPS[n])
        out["probe"][n] = P.heat_solve(p8, n)[0].tolist()
        print("grid", n, "%.4f s" % out["t_sim"][n], flush=True)
    ref = np.array(out["probe"][255])
    out["disc_err"] = {n: float(np.abs(np.array(out["probe"][n]) - ref).mean()) for n in GRIDS}
    # fast path: 5-member ensemble, single episode and batched
    mem = PL.ensemble(kind); cal = PL.calibration(kind, mem)
    d = D.training_set(kind)
    S1, G1 = d["test_S"][:1], d["test_G"][:1]
    out["t_sur_single"] = tmed(lambda: PL.predict(mem, S1, G1), 200)
    out["t_sur_batch_per"] = tmed(lambda: PL.predict(mem, d["test_S"], d["test_G"]), 5) / len(d["test_S"])
    # perception channels per episode
    ch = PL.channels2(kind)
    out["t_perc_single"] = tmed(lambda: ch.pvalues_all(S1, G1), 200)
    # controller (decision + memory retrieval + learning) per episode, on a confirmation stream
    ctx = PL.context2(kind, "abrupt", 200, mem, cal, 50_000 + 200 * 13 + sorted(D.SCENARIOS).index("abrupt"), mech="v2")
    t = time.perf_counter(); a, e, c = X2.run2(ctx, "ei2", 1000, seed=200); out["t_ctrl"] = (time.perf_counter() - t) / ctx.T
    out["mem_records_end"] = None
    # training cost of the fast path (one member, as trained for the ensemble) and per-sample data generation at n = 31
    net = PL._make(kind, "SFP", 999)
    t = time.perf_counter()
    net.fit(d["train_S"], np.ones_like(d["train_S"]), d["train_G"], d["train_Y"], d["val_S"], np.ones_like(d["val_S"]), d["val_G"], d["val_Y"], epochs=150, seed=999)
    out["t_train_member"] = time.perf_counter() - t
    pb = D.draw(kind, 250, rng, "nominal")
    out["t_gen_per_sample_31_batched"] = tmed(lambda: P.heat_solve(pb, 31), 3) / 250
    # end-to-end validation of the accounting at n = 31 and 63: replay the ei2 decisions with real calls
    p_str = D.stream_params(kind, "abrupt", 200, mech="v2")
    act = a % 10
    out["e2e"] = {}
    for n in (31, 63):
        idx_sim = np.where(act >= 1)[0]
        t = time.perf_counter()
        for i in idx_sim:
            P.heat_solve({k: np.asarray(v)[i:i + 1] for k, v in p_str.items()}, n)
        t_sim_total = time.perf_counter() - t
        t = time.perf_counter()
        for i in np.where(act == 0)[0][:400]:
            PL.predict(mem, ctx.st["S"][i:i + 1], ctx.st["G"][i:i + 1])
        n0 = int((act == 0).sum())
        t_sur_total = (time.perf_counter() - t) / min(400, n0) * n0 if n0 else 0.0
        measured = t_sim_total + t_sur_total + out["t_ctrl"] * ctx.T
        predicted = len(idx_sim) * out["t_sim"][n] + (act == 0).sum() * out["t_sur_single"] + out["t_ctrl"] * ctx.T
        out["e2e"][n] = {"n_sim_calls": int(len(idx_sim)), "n_act": int((act == 0).sum()), "measured_s": measured, "predicted_s": float(predicted),
                         "always_verify_s": float(ctx.T * out["t_sim"][n])}
        print("e2e", n, out["e2e"][n], flush=True)
    # decisions with the measured cost ratio of acting at each resolution (cost units: simulator runs at that resolution)
    out["J_cact"] = {}
    for n in GRIDS:
        cact = (out["t_sur_single"] + out["t_perc_single"]) / out["t_sim"][n]
        Js = []
        for sd in range(200, 210):
            for sc in D.SCENARIOS:
                cx = PL.context2(kind, sc, sd, mem, cal, 50_000 + sd * 13 + sorted(D.SCENARIOS).index(sc), mech="v2")
                a2, e2, c2 = X2.run2(cx, "ei2", 1000, seed=sd, c_act=cact)
                s = X.summarize(a2, e2, c2, 1000, cx.st)
                Js.append({"sc": sc, "sd": sd, "J": s["J"], "err": s["err"], "p_act": s["p_act"], "p_ver": s["p_ver"], "p_esc": s["p_esc"]})
        out["J_cact"][n] = {"c_act": cact, "runs": Js}
        print("cact", n, cact, np.mean([j["J"] for j in Js]), flush=True)
    json.dump(out, open(os.path.join(D.ROOT, "results", "v2_scaling.json"), "w"), indent=1)
    print("done")
