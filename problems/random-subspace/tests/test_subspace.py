"""讲义里每个关键结论对应一个测试。运行：pytest problems/random-subspace/tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import subspace as s  # noqa: E402

V = np.array([3.0, -1.0, 2.0, 0.5, 1.0])
N, K = 5, 2


@pytest.fixture(scope="module")
def U():
    return s.random_basis(200_000, N, K, np.random.default_rng(0))


def test_basis_is_orthonormal_and_projection_properties(U):
    Us = U[:50]
    assert np.allclose(np.einsum("tik,til->tkl", Us, Us), np.eye(K))           # UᵀU = I
    P = np.einsum("tik,tjk->tij", Us, Us)
    assert np.allclose(P, P.transpose(0, 2, 1))                                 # P 对称
    assert np.allclose(P @ P, P)                                                # P² = P
    assert np.allclose(np.trace(P, axis1=1, axis2=2), K)                        # tr P = k


def test_mean_projection_is_k_over_n_v(U):
    vh = s.project(U, V)
    se = vh.std(0) / np.sqrt(len(vh))
    assert np.all(np.abs(vh.mean(0) - K / N * V) < 4 * se)


def test_mean_P_is_scaled_identity(U):
    assert np.abs(s.mean_P(U) - K / N * np.eye(N)).max() < 0.01


def test_second_moments(U):
    vh = s.project(U, V)
    m, e2, var = s.theory(V, N, K)
    assert abs((vh ** 2).sum(1).mean() - e2) / e2 < 0.01                         # E‖v̂‖² = (k/n)‖v‖²
    assert abs(((vh - m) ** 2).sum(1).mean() - var) / var < 0.01                 # 波动 = (k/n)(1−k/n)‖v‖²


def test_beta_distribution_of_squared_length(U):
    r = (np.einsum("tjk,j->tk", U, V) ** 2).sum(1) / (V @ V)
    assert abs(r.mean() - K / N) < 0.003
    assert abs(r.var() - s.beta_var(N, K)) / s.beta_var(N, K) < 0.03


def test_two_dim_projections_lie_on_thales_circle():
    v = np.array([1.0, 0.0])
    th = np.random.default_rng(1).uniform(0, np.pi, 1000)
    p = s.line_projections(th, v)
    assert np.allclose(np.linalg.norm(p - v / 2, axis=1), 0.5)                  # 圆心 v/2，半径 |v|/2
    th_grid = (np.arange(10_000) + 0.5) / 10_000 * np.pi
    assert np.allclose(s.line_projections(th_grid, v).mean(0), v / 2, atol=1e-6)


def test_raw_qr_biases_U_but_not_P():
    rng = np.random.default_rng(2)
    raw = s.random_basis(100_000, N, K, rng, sign_fix=False)
    fixed = s.random_basis(100_000, N, K, rng, sign_fix=True)
    m_raw = np.einsum("tjk,j->tk", raw, V).mean(0)
    m_fix = np.einsum("tjk,j->tk", fixed, V).mean(0)
    assert np.abs(m_raw).max() > 0.3                                            # 不做符号修正：E[Uᵀv] ≠ 0
    assert np.abs(m_fix).max() < 0.03                                           # 修正后：E[Uᵀv] = 0
    assert np.abs(s.mean_P(raw) - K / N * np.eye(N)).max() < 0.01                # P 不受影响


def test_which_samplers_give_k_over_n_identity():
    rng = np.random.default_rng(3)
    off = lambda M: np.abs(M - np.diag(np.diag(M))).max()
    assert off(s.mean_P(s.random_basis(100_000, N, K, rng, "unif01"))) > 0.05     # 全正元素：有偏
    for kind in ["unifpm", "coord"]:                                             # 换序+翻符号下不变就够了
        M = s.mean_P(s.random_basis(100_000, N, K, rng, kind))
        assert np.abs(M - K / N * np.eye(N)).max() < 0.01


def test_coordinate_subspace_variance_depends_on_v():
    rng = np.random.default_rng(4)
    U = s.random_basis(100_000, N, K, rng, "coord")
    for v in [np.eye(N)[0], np.ones(N), V]:
        r = (np.einsum("tjk,j->tk", U, v) ** 2).sum(1) / (v @ v)
        assert abs(r.var() - s.coord_var(v, K)) < 0.01
    assert s.coord_var(np.ones(N), K) == 0                                       # 分散的 v：长度不变
    assert s.coord_var(np.eye(N)[0], K) > s.beta_var(N, K)                       # 集中在一个坐标：比均匀子空间波动大


def test_compressed_regression_on_whitened_features_is_projection():
    rng = np.random.default_rng(5)
    m, n, k = 2000, 12, 4
    X = rng.standard_normal((m, n)) @ rng.standard_normal((n, n))               # 相关的特征
    y = X @ rng.standard_normal(n) + rng.standard_normal(m)
    mu, W = s.whiten(X)
    Z = (X - mu) @ W
    yc = y - y.mean()
    gamma = np.linalg.lstsq(Z, yc, rcond=None)[0]
    for U in s.random_basis(20, n, k, rng):
        assert np.allclose(s.compressed_fit(Z, yc, U), U @ U.T @ gamma)        # 每一次都正好是投影


def test_jl_ratios_concentrate_with_k():
    rng = np.random.default_rng(6)
    Xp = rng.standard_normal((60, 400))
    spread = [np.std(s.jl_ratios(Xp, k, rng)) for k in [10, 40, 160]]
    assert spread[0] > spread[1] > spread[2]
    assert abs(np.mean(s.jl_ratios(Xp, 100, rng)) - 1) < 0.05                    # 乘 sqrt(n/k) 后平均不缩


def test_extensions():
    rng = np.random.default_rng(5)
    g = rng.standard_normal((100_000, 5)); u = g / np.linalg.norm(g, axis=1, keepdims=True)
    M = (u[:, :, None] * u[:, None, :]).mean(0)
    assert np.abs(M - np.eye(5) / 5).max() < 0.005                       # k = 1：单位化的正态向量就是均匀方向
    x = s.random_basis(2000, 5, 1, rng, sign_fix=False)[:, 0, 0]
    assert abs(x.mean() + 0.375) < 4 * 0.2 / np.sqrt(2000) + 0.01 and (x < 0).all()   # 不修正时 U₁₁ 永远为负，平均负 3/8


def test_unbiased_reconstruction_has_larger_mse():
    rng = np.random.default_rng(10)
    v = np.array([3.0, -1.0, 2.0, 0.5, 1.0]); n, k = 5, 2
    vh = s.project(s.random_basis(100_000, n, k, rng), v)
    assert abs(((n / k * vh - v) ** 2).sum(1).mean() / (v @ v) - (n / k - 1)) < 0.03
    assert abs(((vh - v) ** 2).sum(1).mean() / (v @ v) - (1 - k / n)) < 0.01
