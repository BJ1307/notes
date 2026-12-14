import numpy as np
import pandas as pd


def strain_by_time(S):
    return S.pivot_table(index="day", columns="hour", values="resp", aggfunc="mean")


def strain_by_borough(S, cars):
    g = S.groupby("borough")
    out = pd.DataFrame({"calls": g.size(), "travel": g.travel.mean(), "wait": g.wait.mean()})
    out["cars"] = cars
    out["calls_per_car_day"] = out.calls / 7 / out.cars
    crit = S[S.sev == 1]
    out["crit_on_time"] = (crit.resp <= 8).groupby(crit.borough).mean()
    return out.sort_values("calls_per_car_day", ascending=False)


def erlang_c(a, n):
    terms = np.cumprod(np.r_[1.0, a / np.arange(1, n + 1)])
    tail = terms[n] * n / (n - a)
    return tail / (terms[:n].sum() + tail)


def mexclp_gain(w, k, cover, q):
    return (w[:, None] * cover * (q ** k * (1 - q))[:, None]).sum(0)
