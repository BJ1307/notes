import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV, LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def diagnose(X):
    corr = X.corr()
    vif = pd.Series(np.diag(np.linalg.inv(corr.to_numpy())), index=X.columns)
    s = np.linalg.svd(StandardScaler().fit_transform(X), compute_uv=False)
    return corr, vif, s[0] / s[-1]


def lasso_select(X, y, one_se=True, seed=0):
    Z = StandardScaler().fit_transform(X)
    cv = LassoCV(cv=KFold(5, shuffle=True, random_state=seed)).fit(Z, y)
    alpha = cv.alpha_
    if one_se:
        m = cv.mse_path_.mean(axis=1)
        se = cv.mse_path_.std(axis=1, ddof=1) / np.sqrt(cv.mse_path_.shape[1])
        alpha = cv.alphas_[m <= m.min() + se[m.argmin()]].max()
    coef = Lasso(alpha=alpha).fit(Z, y).coef_
    return list(X.columns[coef != 0]), alpha


def refit(X, y, chosen):
    return LinearRegression().fit(X[chosen], y)
