# Authors: Pierre Ablin <pierre.ablin@inria.fr>
#          Alexandre Gramfort <alexandre.gramfort@inria.fr>
#          Jean-Francois Cardoso <cardoso@iap.fr>
#
# License: BSD (3-clause)

import numpy as np
import numexpr as ne

from scipy.optimize import check_grad
from numpy.testing import assert_allclose


def check_density(density, tol=1e-06, n_test=10, rng=None):
    """TODO: Implement this function"""
    if rng is None:
        rng = np.random.RandomState(0)
    
    # Generate random test points
    Y_test = rng.randn(n_test)
    
    for i in range(n_test):
        y = Y_test[i]
        
        # Define functions for check_grad
        def func(x):
            return np.sum(density.log_lik(np.array([x])))
        
        def grad(x):
            score, _ = density.score_and_der(np.array([x]))
            return score[0]
        
        # Check if analytical gradient matches numerical gradient
        err = check_grad(func, grad, y)
        assert_allclose(err, 0, atol=tol)


class Tanh(object):
    def __init__(self, params=None):
        self.alpha = 1.
        if params is not None:
            if 'alpha' in params:
                self.alpha = params['alpha']

    def log_lik(self, Y):
        alpha = self.alpha  # noqa
        return ne.evaluate('abs(Y) + log1p(exp(-2. * alpha * abs(Y))) / alpha')

    def score_and_der(self, Y):
        alpha = self.alpha
        score = ne.evaluate('tanh(alpha * Y)')
        return score, alpha - alpha * score ** 2


class Exp(object):
    def __init__(self, params=None):
        self.alpha = 1.
        if params is not None:
            if 'alpha' in params:
                self.alpha = params['alpha']

    def log_lik(self, Y):
        a = self.alpha  # noqa
        return ne.evaluate('-exp(- a * Y ** 2 / 2.) / a')

    def score_and_der(self, Y):
        a = self.alpha  # noqa
        Y_sq = ne.evaluate('Y ** 2')  # noqa
        K = ne.evaluate('exp(- a / 2. * Y_sq)')  # noqa
        return ne.evaluate('Y * K'), ne.evaluate('(1- a * Y_sq) * K')


class Cube(object):
    def log_lik(self, Y):
        return ne.evaluate('Y ** 4 / 4')

    def score_and_der(self, Y):
        return ne.evaluate('Y ** 3'), ne.evaluate('3 * Y ** 2')
