import math

from BaseQueue import BaseQueue


class MD1Queue(BaseQueue):
    """
    M/D/1 queue: Poisson arrivals, determined service
    times, and a single server.

    Everything except the Lq and p0 calculation is inherited from
    BaseQueue (constructor, properties, validity, feasibility, __str__).
    """

    def _calc_metrics(self) -> None:
        """
        Calculate and store Lq and p0 for an M/D/1 queue:
        p0 = 1 - ro
        Lq = lamda^2 / (2 * mu * (mu - lamda))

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
            self._lq = self.lamda ** 2 / (2 * self.mu * (self.mu - self.lamda))

        self._recalc_needed = False