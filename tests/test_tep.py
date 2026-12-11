"""Third phase: the Tennessee Eastman adapter (skipped when the data files are not present)."""
import os
import numpy as np
import pytest
from eisf import tep, experience2 as X2

HAVE = os.path.exists(os.path.join(tep.TEP_DIR, "d00.dat")) and os.path.exists(os.path.join(tep.TEP_DIR, "d06.dat"))


def test_v2_defaults_unchanged():
    c = X2.Controller.__new__(X2.Controller)
    P = dict(X2.DEFAULTS2)
    assert float(P.get("sig_meas") or X2.SIGMA_MEAS) == X2.SIGMA_MEAS and X2.SIGMA_MEAS == 0.003


@pytest.mark.skipif(not HAVE, reason="TEP data not downloaded")
def test_tep_context_and_policies():
    pl = tep.Plant()
    assert pl.val_mae["verifier"] < pl.val_mae["surrogate"] < 1.0
    ctx = tep.context(pl, "dev", 6, 1)
    assert ctx.T == 570 and ctx.st["changed"].sum() == 470 and ctx.st["y_true"].shape == (570, 2)
    for pol, kw in (("ei2", {}), ("monitor", {"alarm_key": "pca"}), ("periodic2", {})):
        over = dict(pl.over); over.update(kw)
        a, e, c = X2.run2(ctx, pol, 10, seed=0, **over)
        s = tep.summarize(a, e, c, 10, ctx.st)
        assert np.isfinite(s["J"]) and s["post"]["J"] > 0
