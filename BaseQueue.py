import math
from collections.abc import Iterable
from numbers import Number

class BaseQueue:
    """
    Abstract base class for all queue types.

    A queue instance stores its own arrival rate (lamda) and service
    rate (mu), Lq and p0.

    Lq and p0 are only recalculated when a parameter they depend on
    changes. Any setter that changes such a parameter sets
    _recalc_needed to True, and the lq / p0 getters call
    _calc_metrics() before returning a value if a recalculation is due.

    Invalid arguments are stored as math.nan, so any value calculated
    from them is also math.nan.
    """

    def __init__(self, lamda: float, mu: float):
        """
        Create a queue and calculate its initial state.

        Args:
            lamda: The arrival rate, or a tuple of class arrival rates
            (stored as their sum). Must be > 0.
            mu: The service rate. Must be > 0.
        """
        # Lq and p0 start out unknown; _recalc_needed forces the first
        # call to lq or p0 to calculate them
        self._lq = math.nan
        self._p0 = math.nan
        self._recalc_needed = True

        # use the setters so the validation logic lives in one place
        self.lamda = lamda
        self.mu = mu

    @property
    def lamda(self) -> float:
        """float: The (aggregate) arrival rate, or math.nan if invalid."""
        return self._lamda

    @lamda.setter
    def lamda(self, lamda: float) -> None:
        """
        Set the arrival rate and flag Lq and p0 for recalculation.

        Args:
            lamda: The arrival rate, or a tuple of class arrival rates
            (stored as their sum). Stored as math.nan if invalid.
        """

        # _simplify_lamda validates lamda and returns the aggregate
        # rate, or math.nan if any rate is invalid

        self._lamda = self._simplify_lamda(lamda)
        self._recalc_needed = True


    @property
    def mu(self) -> float:
        """float: The service rate, or math.nan if invalid."""
        return self._mu

    @mu.setter
    def mu(self, mu: float) -> None:
        """
        Set the service rate and flag Lq and p0 for recalculation.

        Args:
        mu: The service rate. Stored as math.nan if not a
        positive number.
        """
        if isinstance(mu, Number) and mu > 0:
            self._mu = mu
        else:
            self._mu = math.nan
        self._recalc_needed = True


    @property
    def lq(self) -> float:
        """float: Average number of customers waiting in the queue."""
        if self._recalc_needed:
            self._calc_metrics()
        return self._lq

    @property
    def p0(self) -> float:
        """float: Probability that the system is empty."""
        if self._recalc_needed:
            self._calc_metrics()
        return self._p0


    # Derived-attribute


    @property
    def r(self) -> float:
        """float: Average number of customers in service, lamda / mu."""
        return self.lamda / self.mu

    @property
    def ro(self) -> float:
        """float: Server utilization. Single server here, so lamda / mu."""
        return self.lamda / self.mu

    @property
    def utilization(self) -> float:
        """float: Server utilization (same value as ro)."""
        return self.ro

    @property
    def wq(self) -> float:
        """float: Average waiting time in the queue, Wq = Lq / lamda."""
        return self.lq / self.lamda

    @property
    def w(self) -> float:
        """float: Average time in the system, W = Wq + 1 / mu."""
        return self.wq + 1 / self.mu

    @property
    def l(self) -> float:
        """float: Average number in the system, L = lamda * W."""
        return self.lamda * self.w


    # Methods


    def __str__(self) -> str:
        """
        Returns:
        str: The queue's type, identity, and current metrics,
        one per line.
        """
        return (f"{type(self).__name__} instance at {id(self)}\n"
                f"lamda: {self.lamda}\n"
                f"mu: {self.mu}\n"
                f"P0: {self.p0}\n"
                f"Lq: {self.lq}\n"
                f"L: {self.l}\n"
                f"Wq: {self.wq}\n"
                f"W: {self.w}")

    def _calc_metrics(self) -> None:
        """
        Calculate and store Lq and p0.

        BaseQueue has no queuing model, so Lq and p0
        are math.nan. Each derived class overrides this with its own
        calculation. Because the constructor calls self._calc_metrics(),
        the derived class's version runs on it.
        """
        self._lq = math.nan
        self._p0 = math.nan
        self._recalc_needed = False

    def is_valid(self) -> bool:
        """
        Returns:
        bool: True if lamda > 0 and mu > 0, False otherwise.
        Invalid arguments are stored as math.nan, and any
        comparison with math.nan is False, so this also catches
        invalid values.
        """
        return self.lamda > 0 and self.mu > 0

    def is_feasible(self) -> bool:
        """
        Returns:
        bool: True if the queue is valid and ro < 1.
        """
        return self.ro < 1

    def _simplify_lamda(self, lamda: float | tuple) -> float:
        """
        Helper: collapse a tuple of class arrival rates to one value.

        Args:
            lamda: A single arrival rate, or a tuple of rates.

        Returns:
            float: The sum of lamda if it is a tuple, otherwise lamda
            unchanged.
        """
        if not isinstance(lamda, Iterable):
            lamda = (lamda,)

        # every rate must be a number > 0
        if all([isinstance(l, Number) and l > 0 for l in lamda]):
            return sum(lamda)
        else:
            return math.nan