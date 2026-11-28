import numpy as np
from .prox import proxL1

def sample_generation(m=100, n = 500, s = 10, sigma = 0.01, seed = 0):
    '''
    Data generation function for a sparse data regression problem: b = A x_true + eps.
    A: an m*n matrix whose elements are i.i.d according to N(0, 1/m) 
    x_true: an s-sparse vector; its support is chosen uniformly at random, the non-zero elements account for  +-(1 + |N(0,1)|), so |x_true_i| ≥ 1.
    eps: Gaussian noise N(0, σ² I_m).
    Parameters:
        m (int): number of measurements
        n (int): dimension of the unknown 
        s (int): sparsity level of x_true; s <= n must hold
        sigma (float): standard deviation of the noise
        seed (int): seed of the random number generator 

    Returns:
        a dictionary with the following keys
            A (ndarray, (m, n)): matrix of measurements
            b (ndarray, (m,)): observations
            x_true (ndarray, (n,)): true value
            eps (ndarray, (m,)): noise realisation
            idxs (ndarray, (s,)): sorted support of x_true
    
    '''

    rng = np.random.default_rng(seed)  
    A = rng.standard_normal((m,n))/np.sqrt(m)
    x_true = np.zeros(n)
    idxs = rng.choice(n, size = s, replace=False)
    for i in idxs:
        x_true[i] = rng.choice([-1.0,1.0]) * (1 + np.abs(rng.standard_normal()))
    eps = rng.normal(0.0,sigma,m)
    b = A @ x_true + eps
    return {"A": A, "b": b, "x_true": x_true, "eps": eps, 'idxs': np.sort(idxs)}


class Lasso:
    '''
    class for Lasso problem:
        min_x F(x) = f(x) + g(x), f(x) = 1/2 ||Ax - b||^2,   g(x) = lambd ||x||_1.

    f is convex and differentiable with L-Lipschitz gradient, L = ||A||_2^2;
    g is proper, convex, lsc and proximable (soft-thresholding).

    Attributes:
        A (ndarray, (m,n)): measurement matrix
        b (ndarray, (m,)): observations
        lambd (float): regularisation parameter (may be changed after creation)
        n (int): dimension of the unknown
        L (float): Lipschitz constant of grad f, ||A||_2^2
        lambda_max (float): ||A^T b||_inf; for lambd >= lambda_max the solution is x* = 0
    ''' 

    def __init__(self, A: np.ndarray, b: np.ndarray, lambd: float):
        self.A = A
        self.b = b
        self.lambd = lambd
        self.n = A.shape[1]
        self.L = np.linalg.norm(A, 2) ** 2
        self.lambda_max = np.linalg.norm(A.T @ b, np.inf)

    def f(self, x: np.ndarray) -> float:
        '''1/2 ||Ax-b||^2'''
        diff = self.A @ x - self.b
        return 0.5 * diff @ diff

    def grad_f(self, x: np.ndarray) -> np.ndarray:
        '''gradient of f'''
        return self.A.T @ (self.A @ x - self.b)

    def g(self, x: np.ndarray) -> float:
        ''' lambd ||x||_1.'''
        return self.lambd * np.linalg.norm(x, 1)

    def prox_g(self, t: np.ndarray, gamma: float) -> np.ndarray:
        '''
        proximal operator of gamma * g

        parameters:
            t (ndarray): point,
            gamma (float): step size
        '''
        return proxL1(t, self.lambd * gamma)
    
    def F(self, x: np.ndarray) -> float:
        '''Full objective f(x) + g(x).'''
        return self.f(x) + self.g(x)
