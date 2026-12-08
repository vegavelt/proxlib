import numpy as np
from numpy.testing import assert_allclose
from proxlib.operators import d_grad_neumann, div_adjoint

#=====================================================================#

def test_grad_explicit(tol : float = 1e-12):
    '''
    Gradient of a small image computed by hand:
        x = [[1, 2, 4], [3, 5, 9], [6, 6, 6]]
        g[0] = [[2, 3, 5], [3, 1, -3], [0, 0, 0]],   g[1] = [[1, 2, 0], [2, 4, 0], [0, 0, 0]].

    Parameters:
        tol (float): absolute tolerance between the computed and the explicit gradient
    '''

    x = np.array([[1,2,4],[3,5,9],[6,6,6]])
    g = d_grad_neumann(x)
    g0 = np.array([[2, 3, 5], [3, 1, -3], [0, 0, 0]])
    g1 = np.array([[1, 2, 0], [2, 4, 0], [0, 0, 0]])
    assert_allclose(g[0], g0, atol=tol, err_msg="g[0]: differences along the rows")
    assert_allclose(g[1], g1, atol=tol, err_msg="g[1]: differences along the columns")

#=====================================================================#

def test_grad_neumann():
    '''
    Neumann boundary conditions: the last row of g[0] and the last column of g[1] are exactly 0.
    '''
    n1 = 4
    n2 = 3
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n1, n2))
    g = d_grad_neumann(x)

    assert np.all(g[0, -1, :] == 0), "g[0]: last row is not zero"
    assert np.all(g[1, :, -1] == 0), "g[1]: last column is not zero"

#=====================================================================#

def test_grad_constant():
    '''
    The gradient of a constant image is exactly 0.
    '''
    x = np.full((4, 3), 1)
    g = d_grad_neumann(x)
    assert np.all(g[:,:,:]==0), "g is not zero"

#=====================================================================#

def test_adjointness(tol : float = 1e-10):
    '''
    div = -grad^*:   <grad x, y> = -<x, div y>   for random x of shape (n1, n2) and y of shape (2, n1, n2).
    Checked on non-square images (n1 != n2, both orders) to detect swapped axes.

    Parameters:
        tol (float): tolerance on |<grad x, y> + <x, div y>|
    '''

    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 3))
    y = rng.standard_normal((2, 4, 3))
    g = d_grad_neumann(x)
    div = div_adjoint(y)
    l = np.sum(g * y)     
    r = np.sum(x * div)    
    assert abs(l + r) <= tol, f"<grad x, y> + <x, div y> = {l + r:.2e}, shape 4x3"

    x = rng.standard_normal((3, 4))
    y = rng.standard_normal((2, 3, 4))
    g = d_grad_neumann(x)
    div = div_adjoint(y)
    l = np.sum(g * y)     
    r = np.sum(x * div)    
    assert abs(l + r) <= tol, f"<grad x, y> + <x, div y> = {l + r:.2e}, shape 3x4"

    

#=====================================================================#

def test_div_sum_zero(tol : float = 1e-10):
    '''
    sum_{ij} (div y)_{ij} = 0 for every y.


    Parameters:
        tol (float): tolerance on |sum div y|
    '''
    rng = np.random.default_rng(0)
    y = rng.standard_normal((2, 4, 3))
    div = div_adjoint(y)

    assert abs(np.sum(div)) <= tol, f"sum of div y = {np.sum(div):.2e}"
    

