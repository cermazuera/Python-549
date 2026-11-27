import math
from numbers import Number

from BaseQueue import BaseQueue


class MG1Queue(BaseQueue):
    """
    M/G/1 queue: Poisson arrivals, a general service time
    distribution, and a single server.

    Adds sigma, the standard deviation of the service time, to the
    state inherited from BaseQueue. M/D/1 (sigma = 0) and M/M/1
    (sigma = 1 / mu) are special cases of this queue.
    """

    def __init__(self, lamda: float, mu: float, sigma: float = 0.0):
        """
        Create an M/G/1 queue and calculate its initial state.

        Args:
            lamda: The arrival rate, or a tuple of class arrival rates
            (stored as their sum). Must be > 0.
            mu: The service rate. Must be > 0.
            sigma: The standard deviation of the service time must be numeric
        """

        super().__init__(lamda, mu)
        self.sigma = sigma


    # Properties


    @property
    def sigma(self) -> float:
        """float: Service time standard deviation, or math.nan if invalid."""
        return self._sigma

    @sigma.setter
    def sigma(self, sigma: float) -> None:
        """
        Set the service time standard deviation and flag Lq and p0 for
        recalculation.

        Args:
        sigma: The service time standard deviation. Stored as
        math.nan if not numeric.
        """
        # a standard deviation can be any Number, but can't be negative
        if isinstance(sigma, Number) and sigma >= 0:
            self._sigma = sigma
        else:
            self._sigma = math.nan
        self._recalc_needed = True

    # Methods


    def __str__(self) -> str:
        """
        Returns:
        str: BaseQueue's description with the service time standard
        deviation added on the last line.
        """
        return f"{super().__str__()}\nsigma_s: {self.sigma}"

    def is_valid(self) -> bool:
        """
        Returns:
        bool: True if lamda > 0, mu > 0 (checked by BaseQueue) and
        sigma is numeric (all arguments must be numeric). A
        non-numeric sigma is stored as math.nan.
        """
        return super().is_valid() and self.sigma >= 0

    def _calc_metrics(self) -> None:
        """
        Calculate and store Lq and p0 for an M/G/1 queue:
        p0 = 1 - ro
        Lq = (ro^2 + lamda^2 * sigma^2) / (2 * (1 - ro))

        Both are math.nan for an invalid queue and math.inf for a
        valid but infeasible one (ro >= 1).
        """
        if not self.is_valid():
            self._lq = math.nan
            self._p0 = math.nan
        elif not self.is_feasible():
            self._lq = math.inf
            self._p0 = math.inf
        else:
            self._p0 = 1 - self.ro
            self._lq = (self.ro ** 2 + self.lamda ** 2 * self.sigma ** 2) / (2 * (1 - self.ro))

        self._recalc_needed = False