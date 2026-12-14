import numpy as np


def roc_curve(scores, labels):
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[s[1:] != s[:-1], True]
    tpr = np.r_[0, tp[last]] / tp[-1]
    fpr = np.r_[0, fp[last]] / fp[-1]
    return fpr, tpr


def auc(scores, labels):
    fpr, tpr = roc_curve(scores, labels)
    return np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2)
