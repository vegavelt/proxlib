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

def douglas_rachford(prox_f, prox_g, gamma, z0, max_iter=1000, tol=1e-8):
    '''
    Douglas-Rachford splitting for min_x F(x) = f(x) + g(x), f, g - proper, convex, lsc 

    Iteration (fixed-point iteration z_{k+1} = T z_k, T = (I + R_{gamma g} R_{gamma f}) / 2, R = 2 prox - I):
        x_k = prox_{gamma f}( z_k ),
        y_k = prox_{gamma g}( 2 x_k - z_k ),
        z_{k+1} = z_k + y_k - x_k.

    Convergence:
        T is firmly nonexpansive; if a minimiser exists, for every gamma > 0 z_k -> z* in Fix T (Krasnoselskii-Mann)
        and the shadow x_k -> x* = prox_{gamma f}(z*), a minimiser of F.
        For f = I_{C1}, g = I_{C2} with C1 and C2 disjoint (Fix T empty): ||z_k|| -> inf, z_k - z_{k+1} -> gap vector,
        the shadows stay bounded (Bauschke, Combettes, Luke, 2004).

    Parameters:
        prox_f (callable): prox_f(v, gamma) -> ndarray, proximal operator of gamma * f
        prox_g (callable): prox_g(v, gamma) -> ndarray, proximal operator of gamma * g
        gamma (float): step size, gamma > 0
        z0 (ndarray): starting point (not modified)
        max_iter (int): maximal number of iterations
        tol (float): stopping tolerance on the fixed-point residual ||z_{k+1} - z_k|| = ||y_k - x_k||

    Returns:
        x (ndarray): shadow of the last iterate, x = prox_{gamma f}(z_K)
        Z (ndarray): z_0, ..., z_K, shape (K + 1, n)
        X (ndarray): x_0, ..., x_{K-1}, shape (K, n)
        Y (ndarray): y_0, ..., y_{K-1}, shape (K, n)
        residuals (ndarray): residuals[k] = ||z_{k+1} - z_k||, length K
    '''
    z = z0
    x = prox_f(z, gamma)
    z_arr = [z0]
    x_arr = []
    y_arr = []
    residuals_values = []

    for i in range(max_iter):
        x = prox_f(z, gamma)
        y = prox_g(2 * x - z, gamma)
        z_new = z + y - x 
        residual = np.linalg.norm(z_new - z)
        z_arr.append(z_new)
        z = z_new
        x_arr.append(x)
        y_arr.append(y)
        residuals_values.append(residual)

        if residual <= tol:
            break   

    x = prox_f(z, gamma)
    return x, np.array(z_arr), np.array(x_arr), np.array(y_arr), np.array(residuals_values)     


def alternating_projections(P1, P2, x0, max_iter=1000, tol=1e-8):
    '''
    Alternating projections for the feasibility problem: find x in (C1 intersect C2); C1, C2 - nonempty, closed, convex

    Iteration:
        y_k = P_{C2}( x_k ),
        x_{k+1} = P_{C1}( y_k ).
    The last projection is onto C1, so x_k lies in C1 for k >= 1 .

    Convergence:
        if C1 and C2 intersect, x_k -> x* in (C1 intersect C2);
        If C1 and C2 are disjoint, (x_k, y_k) -> (x*, y*), a best approximation pair: x* in C1, y* in C2, y* - x* = v, the gap vector, ||v|| = dist(C1, C2) 

    Parameters:
        P1 (callable): P1(v) -> ndarray, projection onto C1
        P2 (callable): P2(v) -> ndarray, projection onto C2
        x0 (ndarray): starting point (not modified)
        max_iter (int): maximal number of iterations
        tol (float): stopping tolerance on the residual ||x_{k+1} - x_k||

    Returns:
        x (ndarray): last iterate x_K
        X (ndarray): x_0, ..., x_K, shape (K + 1, n)
        Y (ndarray): y_0, ..., y_{K-1}, shape (K, n)
        residuals (ndarray): residuals[k] = ||x_{k+1} - x_k||, length K
    '''
    x = x0
    x_arr = [x0]
    y_arr = []
    residuals_values = []

    for i in range(max_iter):
        y = P2(x)
        x_new = P1(y)
        residual = np.linalg.norm(x_new - x)
        x_arr.append(x_new)
        y_arr.append(y)
        x = x_new
        residuals_values.append(residual)
        if residual <= tol:
            break

    return x, np.array(x_arr), np.array(y_arr), np.array(residuals_values)

def chambolle_pock(prox_f, prox_g, K, K_conj, tau, sigma, x0, y0, max_iter=1000, tol=1e-8, only_return_solution = False):
    '''
    Chambolle-Pock (primal-dual) algorithm for min_x F(x) = f(x) + g(x), f, g - proper, convex, lsc
    (K = Id; this is the saddle-point problem min_x max_y <x, y> + f(x) - g*(y))


    Iteration (y is the dual variable, g* is the Fenchel conjugate of g):
        x_{k+1} = prox_{tau f}( x_k - tau y_k ),
        y_{k+1} = prox_{sigma g*}( y_k + sigma (2 x_{k+1} - x_k) ),

    Convergence:
        If a saddle point exists and tau * sigma * ||K||^2 = tau * sigma <= 1,
        then (x_k, y_k) -> (x*, y*), a saddle point, and x* is a minimiser of F.

    Parameters:
        prox_f (callable): prox_f(v, gamma) -> ndarray, proximal operator of gamma * f
        prox_g (callable): prox_g(v, gamma) -> ndarray, proximal operator of gamma * g
        K (ndarray or callable): linear operator  of dimension (m,n) (m : primal dimension, n : dual dimension)
        K_conj (ndarray or callable): linear operator (array or callable) conjugate of K
        tau (float): primal step size, tau > 0
        sigma (float): dual step size, sigma > 0
        x0 (ndarray): starting primal point (not modified)
        y0 (ndarray): starting dual point (not modified)
        max_iter (int): maximal number of iterations
        tol (float): stopping tolerance on the residual ||x_{k+1} - x_k|| + ||y_{k+1} - y_k||
        only_return_solution (bool): If True will only return x,y (Memory optimization for image processing)

    Returns:
        x (ndarray): last primal iterate x_K, approximate minimiser of F
        y (ndarray): last dual iterate y_K
        X (ndarray): x_0, ..., x_K, shape (K + 1, n)
        Y (ndarray): y_0, ..., y_K, shape (K + 1, n)
        residual_x (ndarray): residuals[k] = ||x_{k+1} - x_k||, length K
        residual_y (ndarray): residuals[k] = ||x_{k+1} - x_k||, length K
    '''
    x = x0
    y = y0
    if not(only_return_solution):
        x_arr = [x0]
        y_arr = [y0]
        residuals_x = []
        residuals_y= []

    for _ in range(max_iter):

        if callable(K):
            x_new = prox_f(x - tau * K_conj(y), tau)
            y_new = prox_g(y + sigma* K(2*x_new - x), sigma, conjugate = True)

        else:
            x_new = prox_f(x - tau * (K_conj@y), tau)
            y_new = prox_g(y + sigma* K@(2*x_new - x), sigma, conjugate = True)

        current_residual_x = np.linalg.norm(x_new - x)
        current_residual_y = np.linalg.norm(y_new - y)

        if not(only_return_solution):

            residuals_x.append(current_residual_x)
            residuals_y.append(current_residual_y)

            x_arr.append(x_new)
            y_arr.append(y_new)
    
        x = x_new
        y = y_new

        if current_residual_x + current_residual_y <= tol:
            break   

    if (only_return_solution):
        return x, y

    else:
        return x, y, np.array(x_arr), np.array(y_arr), np.array(residuals_x), np.array(residuals_y)  

def chambolle_pock_accelerated(prox_f, prox_g, K, K_conj, tau, sigma, mu, x0, y0, max_iter=1000, tol=1e-8, only_return_solution = False):
    '''
    Accelerated Chambolle-Pock algorithm (Algorithm 2 of Chambolle-Pock 2011) for min_x f(x) + g(Kx),
    f - mu-strongly convex, f, g - proper, convex, lsc
    (saddle-point problem min_x max_y <Kx, y> + f(x) - g*(y))

    Iteration (y is the dual variable, g* is the Fenchel conjugate of g, dual step first):
        y_{k+1} = prox_{sigma_k g*}( y_k + sigma_k K xbar_k ),
        x_{k+1} = prox_{tau_k f}( x_k - tau_k K* y_{k+1} ),
        theta_k = 1 / sqrt(1 + 2 mu tau_k),  tau_{k+1} = theta_k tau_k,  sigma_{k+1} = sigma_k / theta_k,
        x^{bar}_{k+1} = x_{k+1} + theta_k (x_{k+1} - x_k),   x^{bar}_0 = x_0

    Convergence:
        If a saddle point exists, f is mu-strongly convex and tau_0 * sigma_0 * ||K||^2 <= 1,
        then ||x_k - x*||^2 = O(1/k^2), x* is the minimiser of F.
        For mu = 0: theta_k = 1, constant steps, standard Chambolle-Pock (dual step first).

     Parameters:
        Same as chambolle_pock, except:
        tau (float): initial primal step size tau_0, tau > 0
        sigma (float): initial dual step size sigma_0, sigma > 0
        mu (float): strong convexity parameter of f, mu >= 0

    Returns:
        Same as chambolle_pock, plus:
        taus (ndarray): tau_0, ..., tau_K, length K + 1
    '''
    x = x0
    y = y0
    x_bar = x0
    if not(only_return_solution):
        x_arr = [x0]
        y_arr = [y0]
        residuals_x = []
        residuals_y= []
        taus = [tau]

    for _ in range(max_iter):

        if callable(K):
            y_new = prox_g(y + sigma * K(x_bar), sigma, conjugate = True)
            x_new = prox_f(x - tau * K_conj(y_new), tau)

        else:
            y_new = prox_g(y + sigma * (K@x_bar), sigma, conjugate = True)
            x_new = prox_f(x - tau * (K_conj@y_new), tau)

        theta = 1 / np.sqrt(1 + 2 * mu * tau)
        x_bar = x_new + theta * (x_new - x)
        tau = theta * tau
        sigma = sigma / theta

        current_residual_x = np.linalg.norm(x_new - x)
        current_residual_y = np.linalg.norm(y_new - y)

        if not(only_return_solution):

            residuals_x.append(current_residual_x)
            residuals_y.append(current_residual_y)

            x_arr.append(x_new)
            y_arr.append(y_new)
            taus.append(tau)

        x = x_new
        y = y_new

        if current_residual_x + current_residual_y <= tol:
            break

    if (only_return_solution):
        return x, y

    else:
        return x, y, np.array(x_arr), np.array(y_arr), np.array(residuals_x), np.array(residuals_y), np.array(taus)

def power_method(K, max_iter=1000, tol=1e-12):
    '''
    return biggest singular value of K.
    '''

    M = K.T @ K

    b_k = np.random.normal(0,1,M.shape[1])
    b_k /= np.linalg.norm(b_k)
    sv_k = np.linalg.norm(M @ b_k)

    for _ in range(max_iter):
        b_kp1 = M @ b_k
        b_kp1 /= np.linalg.norm(b_kp1)

        sv_kp1 = np.linalg.norm(M @  b_kp1)

        if abs(sv_kp1 - sv_k) <= tol * sv_kp1:
            return np.sqrt(sv_kp1)

        b_k = b_kp1 
        sv_k = sv_kp1

    return np.sqrt(sv_k)
