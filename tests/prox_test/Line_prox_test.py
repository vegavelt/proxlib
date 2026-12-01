import numpy as np
from numpy.testing import assert_allclose
from proxlib.prox import proxLine



def test_proxLine(tol : float = 1e-2):
    v = np.array([3.0, 1.0])
    a = np.array([1.0, 1.0])
    beta = 1.0
    # direct test
    assert_allclose(proxLine(v, a, beta), np.array([1.5, -0.5]), atol = tol)
    rng = np.random.default_rng(0)
    v, a, beta = rng.standard_normal(3), rng.standard_normal(3), rng.standard_normal()
    # point on the line
    assert abs(a @ proxLine(v, a, beta) - beta) <= tol, "P(v) is not on the line"

    # A double projection doesn’t change anything
    assert_allclose(proxLine(v, a, beta),proxLine(proxLine(v, a, beta), a, beta), atol = tol)



