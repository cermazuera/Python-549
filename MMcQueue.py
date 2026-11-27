import math
from numbers import Number

from BaseQueue import BaseQueue

class MMcQueue(BaseQueue):
    """
    M/M/c queue: Poisson arrivals, exponential service times, and c

    Adds the number of servers, c, to the state inherited from
    BaseQueue, and redefines ro, validity, Lq, and p0 to account
    for it.
    """

    def __init__(self, lamda: float, mu: float, c: int = 1):
        """
        Create an M/M/c queue and calculate its initial state.

        Args:
            lamda: The arrival rate, or a tuple of class arrival rates
            (stored as their sum). Must be > 0.
            mu: The service rate. Must be > 0.
            c: The number of servers. Must be a whole number >= 1.
        """

        # BaseQueue stores and validates lamda and mu first
        super().__init__(lamda, mu)

        # then the number of servers
        self.c = c


    # Properties


    @property
    def c(self) -> int:
        """int: The number of servers, or math.nan if invalid."""
        return self._c

    @c.setter
    def c(self, c: int) -> None:
        """
        Set the number of servers and flag Lq and p0 for recalculation.

        Args:
            c: The number of servers. Stored as math.nan if not a
            hole number >= 1.
        """

        if isinstance(c, Number) and 0 < c < math.inf and int(c) == c:
            self._c = int(c)
        else:
            self._c = math.nan
        self._recalc_needed = True

    @property
    def ro(self) -> float:
        """
        float: Server utilization, lamda / (c * mu).

        Reuses BaseQueue's single-server ro (lamda / mu) and adjusts
        it for c servers
        """
        return super().ro / self.c

    
    # Methods


    def __str__(self) -> str:
        """
        Returns:
            str: BaseQueue's description with the number of servers
            added on the last line.
        """
        return f"{super().__str__()}\nc: {self.c}"

    def is_valid(self) -> bool:
        """
        Returns:
            bool: True if lamda > 0, mu > 0 (checked by BaseQueue) and
            c >= 1. An invalid c is stored as math.nan, which fails
            the comparison.
        """
        return super().is_valid() and self.c >= 1

    def is_feasible(self) -> bool:
        """
        Returns:
            bool: True if the queue is valid and ro < 1, using the
            M/M/c definition of ro. BaseQueue's version already does
            this through the overridden is_valid() and ro, so this
            simply defers to it.
        """
        return super().is_feasible()

    def _calc_metrics(self) -> None:
        """
        Calculate and store Lq and p0 for an M/M/c queue:
            p0 = [ sum_{k=0}^{c-1} r^k / k!  +  r^c / (c! * (1 - ro)) ]^-1
            Lq = p0 * r^c * ro / (c! * (1 - ro)^2)

        With c = 1 these reduce exactly to the M/M/1 formulas, so no
        special case is needed. Both are math.nan for an invalid queue
        and math.inf for a valid but infeasible one.
        """
        if not self.is_valid():
            self._lq = math.nan
            self._p0 = math.nan
        elif not self.is_feasible():
            self._lq = math.inf
            self._p0 = math.inf
        else:
            term1 = 0
            for k in range(self.c):
                term1 = term1 + (self.r ** k) / math.factorial(k)

            term2 = self.r ** self.c / (math.factorial(self.c) * (1 - self.ro))


            self._p0 = 1 / (term1 + term2)
            self._lq = (self._p0 * self.r ** self.c * self.ro
                        / (math.factorial(self.c) * (1 - self.ro) ** 2))

        self._recalc_needed = False
