import json, urllib.request, urllib.parse, time, sys
DOIS = ["10.1109/ICPR.2016.7900006","10.1073/pnas.1611835114","10.1109/TPAMI.2018.2798607","10.1016/j.jcp.2018.10.045","10.1145/2523813",
"10.1093/biomet/41.1-2.100","10.1111/1467-9868.00294","10.1137/16M1082469","10.1109/TIT.1970.1054406","10.1109/TSSC.1966.300074",
"10.1037/a0016755","10.1177/1745691612460685","10.1038/415429a","10.1017/S0140525X12000477","10.1038/nrn2787","10.1016/j.tics.2016.05.004",
"10.1073/pnas.79.8.2554","10.1038/nature20101","10.1109/TKDE.2018.2876857","10.1137/1.9781611972771.42","10.1561/2200000101","10.1162/NECO_a_00912",
"10.1007/978-0-387-25061-8","10.1017/S0140525X00038188","10.1038/s42254-021-00314-5","10.1016/j.ress.2018.06.004","10.5281/zenodo.24871417"]
TITLES = ["Adaptive Computation Time for Recurrent Neural Networks", "SelectiveNet: A Deep Neural Network with an Integrated Reject Option",
 "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles", "On Calibration of Modern Neural Networks",
 "Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift", "Fourier Neural Operator for Parametric Partial Differential Equations",
 "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", "Recurrent world models facilitate policy evolution", "Adam: A Method for Stochastic Optimization",
 "Sources of power how people make decisions Klein", "Thinking, fast and slow Kahneman", "Physics-informed machine learning Karniadakis",
 "Active learning literature survey Settles", "A cognitive theory of consciousness Baars", "Multiplicative interactions and where to find them"]
out = {}
for d in DOIS:
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request("https://api.crossref.org/works/" + urllib.parse.quote(d), headers={"User-Agent": "refcheck/1.0"}), timeout=30))["message"]
        out[d] = dict(title=(r.get("title") or [""])[0], container=(r.get("container-title") or [""])[0], year=(r.get("issued", {}).get("date-parts") or [[None]])[0][0],
                      vol=r.get("volume"), issue=r.get("issue"), page=r.get("page"), authors=[[a.get("family"), a.get("given")] for a in r.get("author", [])], publisher=r.get("publisher"))
    except Exception as e:
        out[d] = dict(error=str(e))
    print(d, out[d].get("title", out[d].get("error")), out[d].get("year"), out[d].get("container"), out[d].get("vol"), out[d].get("page"))
    time.sleep(0.3)
for t in TITLES:
    q = "https://api.crossref.org/works?rows=3&query.bibliographic=" + urllib.parse.quote(t)
    r = json.load(urllib.request.urlopen(urllib.request.Request(q, headers={"User-Agent": "refcheck/1.0"}), timeout=30))["message"]["items"]
    for it in r:
        print("  Q:", t[:30], "->", it.get("DOI"), (it.get("title") or [""])[0][:90], (it.get("container-title") or [""])[0][:60], it.get("issued", {}).get("date-parts"))
json.dump(out, open("refs_crossref.json", "w"), indent=1)
