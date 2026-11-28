import numpy as np
from numpy.testing import assert_allclose
from proxlib.prox import proxL1
from proxlib.problems import sample_generation, Lasso
from proxlib.algorithms import ISTA, FISTA



def make_problem(m : int = 30, n : int = 60, s : int = 5, seed : int = 0, ratio : float = 0.1) -> Lasso:
    '''
    Lasso problem for the tests, with lambd = ratio * lambda_max

    Parameters:
        m (int): number of measurements
        n (int): dimension of the unknown
        s (int): sparsity of x_true
        seed (int): seed of the random number generator
        ratio (float): lambd / lambda_max, must be in (0, 1)

    Returns:
        problem (Lasso): Lasso instance
    '''
    gen = sample_generation(m=m, n=n, s=s, seed=seed)
    problem = Lasso(gen["A"], gen["b"], 0.0)
    problem.lambd = ratio * problem.lambda_max
    return problem

def test_ISTA_FISTA_same_solution(tol : float = 1e-6):
    '''
    ISTA and FISTA must converge to the same minimiser of the Lasso (unique for a Gaussian A in general position).
    Detects errors typical of FISTA – the extrapolation stage, premature termination.

    Parameters:
        tol (float): absolute tolerance between the two solutions
    '''
    problem = make_problem()
    x0 = np.zeros(problem.n)
    gamma = 1 / problem.L

    x_ista, _, _ = ISTA(problem.grad_f, problem.prox_g, gamma, x0, F=problem.F, max_iter=20000, tol=1e-10)
    x_fista, _, _ = FISTA(problem.grad_f, problem.prox_g, gamma, x0, F=problem.F, max_iter=20000, tol=1e-10)

    assert_allclose(x_ista, x_fista, atol=tol)



def test_fixed_point(tol : float = 1e-6):
    '''
    Fixed-point characterisation: x* minimises f + g iff
        x* = prox_{gamma g}(x* - gamma grad_f(x*))   for every gamma > 0.
    x* is computed with gamma = 1/L and the identity is checked with another step gamma' = 0.5/L, so that the test does not reduce to the stopping criterion.

    Parameters:
        tol (float): tolerance on ||x* - prox_{gamma' g}(x* - gamma' grad_f(x*))||
    '''
    problem = make_problem()
    x0 = np.zeros(problem.n)

    for method in (ISTA, FISTA):
        x_star, _, _ = method(problem.grad_f, problem.prox_g, 1 / problem.L, x0, F=problem.F, max_iter=20000, tol=1e-10)

        gamma_test = 0.5 / problem.L
        T_x_star = problem.prox_g(x_star - gamma_test * problem.grad_f(x_star), gamma_test)

        assert np.linalg.norm(x_star - T_x_star) <= tol, f"{method.__name__}: x* is not a fixed point"


def test_lambda_max():
    '''
    For lambd >= lambda_max = ||A^T b||_inf the solution is exactly x* = 0;
    starting from x0 = 0, soft-thresholding kills every coordinate exactly.
    Conversely, for lambd < lambda_max the solution is nonzero.
    Detects a wrong threshold in prox_g (missing gamma, lambd counted twice) or a wrong lambda_max.
    '''
    problem = make_problem()
    x0 = np.zeros(problem.n)
    gamma = 1 / problem.L

    problem.lambd = 1.01 * problem.lambda_max
    for method in (ISTA, FISTA):
        x, _, _ = method(problem.grad_f, problem.prox_g, gamma, x0, F=problem.F, max_iter=1000)
        assert np.all(x == 0), f"{method.__name__}: x* should be exactly 0 for lambd > lambda_max"

    problem.lambd = 0.99 * problem.lambda_max
    for method in (ISTA, FISTA):
        x, _, _ = method(problem.grad_f, problem.prox_g, gamma, x0, F=problem.F, max_iter=1000)
        assert np.any(x != 0), f"{method.__name__}: x* should be nonzero for lambd < lambda_max"


def test_identity(tol : float = 1e-10):
    '''
    For A = I the Lasso is separable and its solution is explicit:
        x* = prox_{lambd ||.||_1}(b)   (soft-thresholding of b at level lambd).
    The only test whose reference does not come from the algorithms themselves.
    With L = 1 and gamma = 1, ISTA reaches x* in one iteration.

    Parameters:
        tol (float): absolute tolerance between the computed and the explicit solution
    '''
    n = 20
    rng = np.random.default_rng(0)
    b = rng.standard_normal(n)
    lambd = 0.3
    problem = Lasso(np.eye(n), b, lambd)
    x0 = np.zeros(n)
    x_explicit = proxL1(b, lambd)

    x_ista, F_ista, _ = ISTA(problem.grad_f, problem.prox_g, 1.0, x0, F=problem.F, max_iter=100, tol=1e-12)
    assert_allclose(x_ista, x_explicit, atol=tol)
    assert len(F_ista) - 1 <= 2, f"ISTA with gamma = 1/L = 1 should stop after 2 iterations, made {len(F_ista) - 1}"

    x_fista, _, _ = FISTA(problem.grad_f, problem.prox_g, 1.0, x0, F=problem.F, max_iter=100, tol=1e-12)
    assert_allclose(x_fista, x_explicit, atol=tol)


def test_ISTA_monotone(tol : float = 1e-12):
    '''
    For 0 < gamma <= 1/L the values F(x_k) of ISTA are nonincreasing.
    Detects a wrong sign of the gradient step or an underestimated L.

    Parameters:
        tol (float): allowed increase between consecutive values (round-off errors)
    '''
    problem = make_problem()
    x0 = np.zeros(problem.n)

    for gamma in (0.5 / problem.L, 1 / problem.L):
        _, F_values, _ = ISTA(problem.grad_f, problem.prox_g, gamma, x0, F=problem.F, max_iter=2000, tol=0)
        assert np.all(np.diff(F_values) <= tol), f"F(x_k) increases for gamma = {gamma * problem.L:.1f}/L"
