import numpy as np

# ---
# discrete gradient, forward differences, Neumann boundary conditions


def d_grad_neumann(x):
    '''
    Discrete gradient of an image: forward differences, Neumann boundary conditions, unit grid step.

    Definition (i - row, j - column):
        (grad x)^1_{ij} = x_{i+1,j} - x_{ij} for i < n1,   0 for i = n1,
        (grad x)^2_{ij} = x_{i,j+1} - x_{ij} for j < n2,   0 for j = n2.

    Parameters:
        x (ndarray): image, shape (n1, n2); integer images are converted to float

    Returns:
        g (ndarray): gradient field, shape (2, n1, n2); g[0] - differences along the rows (axis 0),
            g[1] - differences along the columns (axis 1), g[:, i, j] - gradient at pixel (i, j)
    '''
    x = np.asarray(x, dtype=float)
    g = np.zeros((2,) + x.shape, dtype=float)
    g[0, :-1, :] = x[1:, :] - x[:-1, :]
    g[1, :, :-1] = x[:, 1:] - x[:, :-1]

    return g

# divergence -grad adjoint

def div_adjoint(x):
    '''
    Discrete divergence of a vector field: backward differences, div = -grad^* (Chambolle 2004, Section 2).

    Definition (i - row, j - column), for each component:
        (div y)_{ij} = (y^1_{ij} - y^1_{i-1,j}  for 1 < i < n1,   y^1_{1j} for i = 1,   -y^1_{n1-1,j} for i = n1)
                     + (y^2_{ij} - y^2_{i,j-1}  for 1 < j < n2,   y^2_{i1} for j = 1,   -y^2_{i,n2-1} for j = n2).

    Parameters:
        x (ndarray): vector field y, shape (2, n1, n2), n1, n2 >= 2; same layout as the output of d_grad_neumann

    Returns:
        g (ndarray): divergence, shape (n1, n2)
    '''
    x = np.asarray(x, dtype=float)
    g = np.zeros(x.shape[1:], dtype=float)
    g[1:-1,:] += x[0,1:-1,:] - x[0, :-2, :]
    g[0, :] += x[0, 0, :]
    g[-1, :] += -x[0, -2, :]
    g[:, 1:-1] += x[1,:,1:-1] - x[1, :, :-2]
    g[:, 0] += x[1, :, 0]
    g[:, -1] += -x[1, :, -2]

    return g

# TV(x) = ||x||_{2,1}

def TV(x):
    '''
    Isotropic discrete total variation of an image.

    Definition:
        TV(x) = ||grad x||_{2,1} = sum_{i,j} sqrt( (grad x)^1_{ij}^2 + (grad x)^2_{ij}^2 ),

    Parameters:
        x (ndarray): image, shape (n1, n2); integer images are converted to float

    Returns:
        tv (float): total variation of x
    '''
    g = d_grad_neumann(x)
    norm_arr = np.linalg.norm(g, axis = 0)
    return np.sum(norm_arr)

# ---