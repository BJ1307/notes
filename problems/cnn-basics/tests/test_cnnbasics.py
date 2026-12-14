import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import cnnbasics as C  # noqa: E402
import conv_exam as E  # noqa: E402


def test_conv_and_pool():
    assert C.check_against_scipy() and C.equivariance()
    assert np.array_equal(E.maxpool(np.arange(16.).reshape(4, 4)), [[5, 7], [13, 15]])
    assert E.conv2d(np.ones((5, 5)), np.ones((3, 3)), stride=2, pad=1).shape == (3, 3)


def test_sizes_params_rf():
    assert C.out_size(224, 3, 1, 1) == 224 and C.out_size(224, 7, 2, 3) == 112
    assert C.params_conv(3, 64, 3) == 1792
    assert C.receptive_field([(3, 1)] * 5)[-1] == (11, 1)


def test_backprop_formulas():
    gw, gx = C.grad_check()
    assert gw < 1e-7 and gx < 1e-7
