#%%
import numpy as np
import pandas as pd
import math
from scipy.stats import norm
import matplotlib.pyplot as plt

#%% Newton's class
class Newtons:
    """Single-variable Newton's method for finding a root of f(x)

     Attributes:
        f: function whose root we want to find
        grad: function that calculates the derivative of f
        max_iter: maximum number of iterations to perform
        epsilon: precision used in the stopping condition
        iterations: number of iterations used by the last call to minimize """

    def __init__(self, f, grad, max_iter=100, epsilon=0.0001):
        self.f = f
        self.grad = grad
        self.max_iter = max_iter
        self.epsilon = epsilon
        self.iterations = 0

    def minimize(self, initial_guess=0.0):
        """Perform Newton's method starting from initial_guess.

            Each iteration takes the step  x_n+1 = x_n - f(x_n) / f'(x_n)  and
            stops when f(x_n+1) is close to 0 or x stops changing.

            Args:
            initial_guess: starting value for x_n (default 0.0).

            Returns:
             x_n if the algorithm converges, NaN otherwise.
               """
        x = np.full(self.max_iter + 1, np.nan)
        fx = np.full(self.max_iter + 1, np.nan)
        fpx = np.full(self.max_iter + 1, np.nan)
        step = np.full(self.max_iter + 1, np.nan)
        x[0] = initial_guess

        for i in range(0, len(x) - 1):
            xn = x[i]
            fx[i] = self.f(xn)
            fpx[i] = self.grad(xn)
            step[i] = - fx[i] / fpx[i]
            x[i + 1] = xn + step[i]

            if math.isclose(self.f(x[i + 1]), 0, abs_tol=self.epsilon) or \
                math.isclose(x[i + 1] - xn, 0, abs_tol=self.epsilon):
                self.iterations = i + 1
                xn = x[i + 1]
                return xn

        return math.nan

#%% EOQ data, derivatives and differences

D = 500
A = 500
v = 129.95
r = 0.35

Qstar = math.sqrt(2 * D * A / (v * r))

def f(Q):
    return Q * v * r / 2 + D * A / Q


def grad(Q):
    return v * r / 2 - D * A / Q ** 2


def grad2(Q):
    return 2 * D * A / Q ** 3


def diff(Q, dQ=1):
    return f(Q + dQ) - f(Q)


def diff2(Q, dQ=1):
    return f(Q + 2 * dQ) - 2 * f(Q + dQ) + f(Q)

#%% EOQ Newton with derivatives vs differences

initial_guess = D / 12  # can't start at 0 because f(Q) divides by Q

print("Newton's Method")
print("Theoretical Q* =", Qstar, " TRC(Q*) =", f(Qstar))

newton = Newtons(grad, grad2)
q = newton.minimize(initial_guess)
print("Derivatives: Q* =", q, " TRC =", f(q), " iterations =", newton.iterations)
print("   |Q - Q*| =", abs(q - Qstar), " |TRC - TRC*| =", abs(f(q) - f(Qstar)))

newton = Newtons(diff, diff2)
q = newton.minimize(initial_guess)
print("Differences: Q* =", q, " TRC =", f(q), " iterations =", newton.iterations)
print("   |Q - Q*| =", abs(q - Qstar), " |TRC - TRC*| =", abs(f(q) - f(Qstar)))
print()

#%% Gradient Descent class
class GradientDescent:
    """Multi-variable numerical optimizer. The search loop lives here
        The optimizer object decides the size of
        each step, so the same loop works for plain gradient descent and ADAM """
    def __init__(self, f, grad, optimizer, max_iter=10000, epsilon=0.00000001):
        self.f = f
        self.grad = grad
        self.optimizer = optimizer
        self.max_iter = max_iter
        self.epsilon = epsilon

    def minimize(self, xn, **kwargs):
        # kwargs (e.g., D, A, v, r) are passed to the objective, the gradient
        # and the optimizer's step method
        # one row of x per iteration (each row holds all decision variables)
        x = np.full((self.max_iter + 1, len(xn)), np.nan)
        fx = np.full(self.max_iter + 1, np.nan)
        x[0] = xn
        fx[0] = self.f(x[0], **kwargs)

        for i in range(0, len(x) - 1):
            xn = x[i]
            grad = self.grad(xn, **kwargs)
            x[i + 1] = self.optimizer.step(xn, grad, **kwargs)
            fx[i + 1] = self.f(x[i + 1], **kwargs)

            if math.isclose(fx[i + 1] - fx[i], 0, abs_tol=self.epsilon) or \
                math.isclose(np.linalg.norm(x[i + 1] - x[i]), 0, abs_tol=self.epsilon):
                xn = x[i + 1]
                return (xn, i + 1, fx[i + 1])
        xn = x[-1]
        return ('failed to converge', xn, self.max_iter, fx[-1])

#%% Gradient descent optimizer class
class GradientDescentOptimizer:

    def __init__(self, alpha=0.01, epsilon=0.0001):
        self.alpha = alpha
        self.epsilon = epsilon

    def step(self, xn, grad, **kwargs):
        return xn - self.alpha * grad

#%% ADAM optimizer class
class ADAMOptimizer:

    def __init__(self, alpha=0.01, beta1=0.9, beta2=0.999, epsilon=0.0001):
        self.alpha = alpha
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = 0
        self.v = 0
        self.n = 0

    def step(self, xn, grad, **kwargs):
        self.n = self.n + 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad ** 2
        m_hat = self.m / (1 - self.beta1 ** self.n)
        v_hat = self.v / (1 - self.beta2 ** self.n)
        return xn - self.alpha * m_hat / (np.sqrt(v_hat) + self.epsilon)

#%% EOQ policy functions for both optimizers
def f_eoq(x, D, A, v, r, **kwargs):
    Q = x[0]
    return Q * v * r / 2 + D * A / Q


def grad_eoq(x, D, A, v, r, **kwargs):
    Q = x[0]
    return np.array([v * r / 2 - D * A / Q ** 2])


eoq_params = {'D': D, 'A': A, 'v': v, 'r': r}
x0 = np.array([D / 12])
TRCstar = math.sqrt(2 * D * A * v * r)


def show_eoq(label, result):
    print(label, result)
    if not isinstance(result[0], str):
        print("   |Q - Q*| =", abs(result[0][0] - Qstar),
              " |TRC - TRC*| =", abs(result[2] - TRCstar))


# %% EOQ policy - Gradient Descent and ADAM
x0 = np.array([D / 12])  # one-month supply

print("EOQ - Gradient Descent and ADAM")
print("Theoretical Q* =", Qstar, " TRC(Q*) =", TRCstar)

gd = GradientDescent(f_eoq, grad_eoq, GradientDescentOptimizer(alpha=1.0))
show_eoq("Gradient descent (alpha=1.0):", gd.minimize(x0, **eoq_params))

adam = GradientDescent(f_eoq, grad_eoq, ADAMOptimizer(alpha=1.0))
show_eoq("ADAM (alpha=1.0):", adam.minimize(x0, **eoq_params))
print()
#%% EOQ policy tuning the learning rate
x0 = np.array([D / 12])

print("\nTuning the learning rate:")
for alpha in [0.1, 1.0, 3.0, 5.0]:
    gd = GradientDescent(f_eoq, grad_eoq, GradientDescentOptimizer(alpha), max_iter=100000)
    result = gd.minimize(x0, **eoq_params)
    print("  GD   alpha =", alpha, " iterations =", result[-2], " Q =", result[-3])
for alpha in [0.1, 1.0, 5.0, 20.0]:
    adam = GradientDescent(f_eoq, grad_eoq, ADAMOptimizer(alpha), max_iter=100000)
    result = adam.minimize(x0, **eoq_params)
    print("  ADAM alpha =", alpha, " iterations =", result[-2], " Q =", result[-3])
print()


#%% (k, Q) policy with both optimizers
def G_u(k):
    return norm.pdf(k) - k * (1 - norm.cdf(k))


def f_kq(x, D, A, v, r, sigma_l, p, **kwargs):
    k, Q = x
    return (Q / 2 + k * sigma_l) * v * r + D / Q * (A + (p - v) * G_u(k) * sigma_l)


def grad_kq(x, D, A, v, r, sigma_l, p, **kwargs):
    k, Q = x
    dk = sigma_l * v * r - D / Q * (p - v) * (1 - norm.cdf(k)) * sigma_l
    dQ = v * r / 2 - D / Q ** 2 * (A + (p - v) * G_u(k) * sigma_l)
    return np.array([dk, dQ])


def diff_kq(x, dx=1, **kwargs):
    k, Q = x
    dk = f_kq([k + dx, Q], **kwargs) - f_kq([k, Q], **kwargs)
    dQ = f_kq([k, Q + dx], **kwargs) - f_kq([k, Q], **kwargs)
    return np.array([dk, dQ])


kq_params = {'D': D, 'A': A, 'v': v, 'r': r, 'sigma_l': 25, 'p': 199.95}

# %% (k, Q) policy 3D surface plot of TRC(k, Q)

# grid of k and Q values to evaluate TRC on
k_values = np.linspace(0, 3, 60)
Q_values = np.linspace(40, 250, 60)
K, Q_grid = np.meshgrid(k_values, Q_values)
TRC_grid = f_kq([K, Q_grid], **kq_params)  # vector calculation over the whole grid

# lowest point on the grid, to see where the optimum is
low = np.unravel_index(np.argmin(TRC_grid), TRC_grid.shape)

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(projection='3d')
ax.plot_surface(K, Q_grid, TRC_grid, cmap='Blues_r', alpha=0.85)
ax.scatter(K[low], Q_grid[low], TRC_grid[low], color='red', s=60,
           label=f'Lowest TRC on grid: k={K[low]:.2f}, Q={Q_grid[low]:.0f}')
ax.set_xlabel('k (safety factor)')
ax.set_ylabel('Q (order quantity)')
ax.set_zlabel('TRC(k, Q) ($)')
ax.set_title('Total relevant cost surface for the (k, Q) policy')
ax.legend()
plt.tight_layout()
plt.savefig('trc_surface.png', dpi=120)
plt.show()

#%% (k, Q) policy every combination of optimizer and derivatives/differences
x0 = np.array([1.0, D / 12])

print("(k, Q) policy")

gd = GradientDescent(f_kq, grad_kq, GradientDescentOptimizer(alpha=0.0005), max_iter=200000)
print("Gradient descent + derivatives:", gd.minimize(x0, **kq_params))

gd = GradientDescent(f_kq, diff_kq, GradientDescentOptimizer(alpha=0.0005), max_iter=200000)
print("Gradient descent + differences:", gd.minimize(x0, **kq_params))

adam = GradientDescent(f_kq, grad_kq, ADAMOptimizer(alpha=0.5), max_iter=200000)
print("ADAM + derivatives:            ", adam.minimize(x0, **kq_params))

adam = GradientDescent(f_kq, diff_kq, ADAMOptimizer(alpha=0.5), max_iter=200000)
print("ADAM + differences:            ", adam.minimize(x0, **kq_params))

#%% (K,Q policy)
x0 = np.array([1.0, D / 12])

print("\nTuning the learning rate (derivatives):")
for alpha in [0.0001, 0.001, 0.002]:
    gd = GradientDescent(f_kq, grad_kq, GradientDescentOptimizer(alpha), max_iter=200000)
    result = gd.minimize(x0, **kq_params)
    print("  GD   alpha =", alpha, " iterations =", result[-2], " (k, Q) =", result[-3])
for alpha in [0.05, 0.5, 2.0]:
    adam = GradientDescent(f_kq, grad_kq, ADAMOptimizer(alpha), max_iter=200000)
    result = adam.minimize(x0, **kq_params)
    print("  ADAM alpha =", alpha, " iterations =", result[-2], " (k, Q) =", result[-3])
