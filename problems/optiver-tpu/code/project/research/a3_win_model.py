"""Competitor model from race reconstruction: P(win | effective time T, edge)."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
r = pd.read_csv("results/o5_races.csv")
r["eb"] = pd.cut(r.edge, [0, 25, 50, 100, 200, 400, 1e9])
tab = pd.DataFrame({T: r.groupby("eb", observed=True).tcomp.apply(lambda s: (s > T).mean()) for T in range(6, 14)})
print("P(win | T, edge bucket):"); print(tab.round(3))
# fit a smooth model: tcomp - 6 ~ shifted distribution whose scale depends on log(edge)
r["le"] = np.log(r.edge)
print("\ncorr(tcomp, log edge) =", round(np.corrcoef(r.tcomp.clip(upper=14), r.le)[0,1], 3))
print("corr(tcomp, log unit edge) =", round(np.corrcoef(r.tcomp.clip(upper=14), np.log(r.unit))[0,1], 3))
print("corr(tcomp, log qty) =", round(np.corrcoef(r.tcomp.clip(upper=14), np.log(r.qty))[0,1], 3))
import statsmodels.formula.api as smf
m = smf.ols("tcomp ~ np.log(unit) + np.log(qty) + C(sym)", data=r.assign(tcomp=r.tcomp.clip(upper=14))).fit()
print(m.params.round(3).to_string()); print("R2", round(m.rsquared, 3))
