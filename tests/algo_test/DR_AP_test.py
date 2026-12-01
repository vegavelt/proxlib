import numpy as np
from numpy.testing import assert_allclose
from proxlib.prox import proxL1, proxBall, proxLine
from proxlib.algorithms import douglas_rachford, alternating_projections

def make_sets(beta : float):
    '''
    Unit disc C1 = {||x|| <= 1} and vertical line C2 = {x_1 = beta} in R^2.
    beta < 1 : secant, beta = 1 : tangent, beta > 1 : disjoint (gap = beta - 1)

    Returns:
        P1, P2 (callable): P(v) -> ndarray, projections onto C1, C2 (for alternating_projections)
        prox1, prox2 (callable): prox(v, gamma) -> ndarray, same projections with the step argument (for douglas_rachford)
    '''
    c = np.zeros(2)
    a = np.array([1.0, 0.0])

    def P1(v):
        return proxBall(v, c, 1.0, 1)

    def P2(v):
        return proxLine(v, a, beta)

    return P1, P2, (lambda v, gamma: P1(v)), (lambda v, gamma: P2(v))


def test_DR_separable(tol : float = 1e-8):
    '''
    f = 0.5 ||x - b||^2, g = lambd ||x||_1: the minimiser is explicit, x* = prox_{lambd ||.||_1}(b).
    prox_f(v, gamma) = (v + gamma b) / (1 + gamma), prox_g(v, gamma) = proxL1(v, gamma * lambd).
    Checked for several gamma: DR converges for every gamma > 0.

    Parameters:
        tol (float): absolute tolerance between the shadow and the explicit solution
    '''
    rng = np.random.default_rng(0)
    n = 10
    b = rng.standard_normal(n)
    lambd = 0.5
    x_explicit = proxL1(b, lambd)

    prox_f = lambda v, gamma: (v + gamma * b) / (1 + gamma)
    prox_g = lambda v, gamma: proxL1(v, gamma * lambd)

    for gamma in (0.1, 1.0, 10.0):
        x, _, _, _, _ = douglas_rachford(prox_f, prox_g, gamma, np.zeros(n), max_iter=10000, tol=1e-12)
        assert_allclose(x, x_explicit, atol=tol, err_msg=f"gamma = {gamma}")


def test_DR_secant(tol : float = 1e-8):
    '''
    Disc and line intersect (beta = 0.5): the shadow x_K lies in C1 and in C2,
    and z_K is a fixed point of T (last residual <= tol).

    Parameters:
        tol (float): tolerance on the distance to each set
    '''
    beta = 0.5
    _, _, prox1, prox2 = make_sets(beta)

    x, _, _, _, residuals = douglas_rachford(prox1, prox2, 1.0, np.array([3.0, 3.0]), max_iter=1000, tol=1e-12)

    assert residuals[-1] <= tol, "DR did not reach a fixed point"
    assert np.linalg.norm(x) <= 1 + tol, "shadow is not in the disc"
    assert abs(x[0] - beta) <= tol, "shadow is not on the line"


def test_AP_secant(tol : float = 1e-8):
    '''
    Disc and line intersect (beta = 0.5): the last iterate of alternating projections lies in C1 and in C2.

    Parameters:
        tol (float): tolerance on the distance to each set
    '''
    beta = 0.5
    P1, P2, _, _ = make_sets(beta)

    x, _, _, _ = alternating_projections(P1, P2, np.array([3.0, 3.0]), max_iter=1000, tol=1e-12)

    assert np.linalg.norm(x) <= 1 + tol, "AP iterate is not in the disc"
    assert abs(x[0] - beta) <= tol, "AP iterate is not on the line"


def test_inconsistent(tol : float = 1e-6):
    '''
    Disc and line do not intersect (beta = 2), best approximation pair x* = (1, 0) in C1, y* = (2, 0) in C2.
        AP: x_K -> x*, y_K -> y*.
        DR: shadows x_K -> x*, y_K -> y*, z_{k+1} - z_k -> y* - x*, ||z_K|| / K -> ||y* - x*|| = 1,
            DR never stops on tol (len(residuals) == max_iter).

    Parameters:
        tol (float): absolute tolerance on the limits
    '''
    P1, P2, prox1, prox2 = make_sets(beta=2.0)
    x_star = np.array([1.0, 0.0])
    y_star = np.array([2.0, 0.0])
    z0 = np.array([3.0, 3.0])
    max_iter = 5000

    x, _, Y, _ = alternating_projections(P1, P2, z0, max_iter=max_iter, tol=1e-12)
    assert_allclose(x, x_star, atol=tol, err_msg="AP: x_K")
    assert_allclose(Y[-1], y_star, atol=tol, err_msg="AP: y_K")

    x, Z, _, Y, residuals = douglas_rachford(prox1, prox2, 1.0, z0, max_iter=max_iter, tol=1e-12)
    assert_allclose(x, x_star, atol=tol, err_msg="DR: shadow x_K")
    assert_allclose(Y[-1], y_star, atol=tol, err_msg="DR: shadow y_K")
    assert_allclose(Z[-1] - Z[-2], y_star - x_star, atol=tol, err_msg="DR: z_{k+1} - z_k")
    assert len(residuals) == max_iter, "DR must not stop when the sets are disjoint"

    K = len(residuals)
    assert abs(np.linalg.norm(Z[-1]) / K - np.linalg.norm(y_star - x_star)) <= 1e-2, "DR: ||z_K|| / K"