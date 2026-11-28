import numpy as np

def ISTA(grad_f, prox, gamma, x0, F, max_iter = 1000, tol = 1e-8):
    '''
    proximal gradient method for min_x F(x) = f(x) + g(x), f - convex, differentiable with L-Lipschitz gradient; g - proper, convex

    Iteration:
        x_{k+1} = prox_{gamma g}( x_k - gamma * grad_f(x_k) ).

    Convergence: 
        for 0 < gamma <= 1/L, F(x_k) - F* = O(1/k);
        for 0 < gamma < 2/L the iterates converge to a minimiser.
        
    Parameters:
        grad_f(callable): grad_f(x) -> ndarray, gradient of the smooth part f
        prox(callable): prox(v, gamma) -> ndarray, proximal operator of gamma * g, takes the step size, not the threshold
        gamma(float): step size
        x0 (ndarray): starting point (not modified)
        F (callable): F(x) -> float, full objective; used to record the history
        max_iter (int): maximal number of iterations
        tol (float): stopping tolerance on the fixed-point residual ||x_{k+1} - x_k|| / gamma
    
    Returns:
        x (ndarray): last iterate
        F_values (ndarray): F(x_0), ..., F(x_K), length K + 1
        residuals (ndarray): fixed-point residuals, length K + 1; residuals[0] = nan, residuals[k] = ||x_k - x_{k-1}|| / gamma     
    '''
    x = x0
    F_values = []
    residuals_values = [np.nan]
    F_values.append(F(x0))

    for i in range(max_iter):
        g = grad_f(x)
        x_new = prox(x - g*gamma, gamma)
        diff = x_new - x
        x = x_new
        F_values.append(F(x))
        residual = np.linalg.norm(diff)/gamma
        residuals_values.append(residual)
        if  residual<=tol:
            break

    return x, np.array(F_values), np.array(residuals_values)
    
def FISTA(grad_f, prox, gamma, x0, F, max_iter = 1000, tol = 1e-8):
    '''
    Accelerated proximal gradient method for min_x  F(x) = f(x) + g(x), with the same assumptions as ISTA.

    Iteration (y_0 = x_0, t_0 = 1):
        x_{k+1} = prox_{gamma g}( y_k - gamma * grad_f(y_k) ),
        t_{k+1} = (1 + sqrt(1 + 4 t_k^2)) / 2,
        y_{k+1} = x_{k+1} + (t_k - 1) / t_{k+1} * (x_{k+1} - x_k).

    Convergence: 
        for 0 < gamma <= 1/L, F(x_k) - F* = O(1/k^2). F(x_k) is not monotone. 
        For gamma > 1/L the method may diverge.

    Parameters:
        grad_f (callable): grad_f(x) -> ndarray, gradient of the smooth part f
        prox (callable) : prox(v, gamma) -> ndarray, proximal operator of gamma * g
        gamma (float): step size
        x0 (ndarray): starting point (not modified)
        F (callable): F(x) -> float, full objective; used to record the history
        max_iter (int): maximal number of iterations
        tol (float): stopping tolerance on the residual ||x_{k+1} - y_k|| / gamma (gradient mapping at the extrapolated point y_k)
   
    Returns:
        x (ndarray): last iterate x_K
        F_values (ndarray): F(x_0), ..., F(x_K), length K + 1
        residuals (ndarray): residuals, length K + 1; residuals[0] = nan, residuals[k] = ||x_k - y_{k-1}|| / gamma

    '''
    x = x0
    x_prev = x0
    y = x0
    t = 1
    F_values = []
    residuals_values = [np.nan]
    F_values.append(F(x))

    for i in range(max_iter):
        g = grad_f(y)
        x = prox(y-g*gamma,gamma)
        diff = x-y
        t_n = (1 + np.sqrt(1+4*t**2))/2
        y = x + (t-1)/t_n * (x - x_prev)
        t = t_n
        F_values.append(F(x))
        residual = np.linalg.norm(diff)/gamma
        residuals_values.append(residual)
        if  residual<=tol:
            break
        x_prev = x
    return x, np.array(F_values), np.array(residuals_values)

def metrics(x_hat, x_true, tol = 1e-8):
    '''
    Support recovery statistics of an estimate x_hat with respect to x_true.

    Parameters:
        x_hat (ndarray): estimated vector
        x_true (ndarray): ground truth, same shape
        tol (float): threshold below which a coordinate is considered zero

    Returns:
        TP (int) : true positives,  i in supp(x_hat) and i in supp(x_true)
        FP (int) : false positives, i in supp(x_hat) but not in supp(x_true)
        FN (int) : false negatives, i in supp(x_true) but not in supp(x_hat)
    '''
    idx_hat = np.flatnonzero(np.abs(x_hat) > tol )
    idx_true = np.flatnonzero(np.abs(x_true) > tol)
    TP = len(set(idx_hat) & set(idx_true) )
    FP = len(set(idx_hat) - set(idx_true))
    FN = len(set(idx_true) - set(idx_hat))
    return TP, FP, FN