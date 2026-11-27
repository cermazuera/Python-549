import math

from MMcQueue import MMcQueue


class MMcPriorityQueue(MMcQueue):
    """
    M/M/c non-preemptive priority queue: Poisson arrivals, exponential
    service times, c identical servers, and customers divided into
    priority classes

    The tuple of class arrival rates is stored as lamda_k. The
    aggregate (summed) arrival rate is stored as lamda, exactly as for
    any other queue, so every aggregate metric (Lq, p0, L, W, Wq, ro)
    is inherited from MMcQueue.
    """

    def __init__(self, lamda: tuple, mu: float, c: int = 1):
        """
        Create an M/M/c priority queue and calculate its initial state.

        Args:
        lamda: A tuple of class arrival rates, highest priority
        first. Each rate must be > 0.
        mu: The service rate. Must be > 0.
        c: The number of servers. Must be a whole number >= 1.
        """
        # MMcQueue stores lamda, mu, and c
        super().__init__(lamda, mu, c)
        self.lamda_k = lamda

    @property
    def lamda_k(self) -> tuple:
        """tuple: The class arrival rates, or math.nan if invalid"""
        return self._lamda_k

    @lamda_k.setter
    def lamda_k(self, lamda_k: tuple) -> None:
        """
        Set the class arrival rates. Also sets lamda to their sum, which
        flags Lq and p0 for recalculation.

        Args:
        lamda_k: A tuple of class arrival rates, each > 0. Stored
        as math.nan if invalid.
        """

        if isinstance(lamda_k, tuple):
            self.lamda = lamda_k
        else:
            self.lamda = math.nan

        if math.isnan(self.lamda):
            self._lamda_k = math.nan
        else:
            self._lamda_k = lamda_k

    def __str__(self) -> str:
        """
        Returns:
        str: MMcQueue's description followed by one line of
        metrics (wq, w, lq, l) for each priority class.
        """
        text = super().__str__()
        if self.is_valid():
            for k in range(1, len(self.lamda_k) + 1):
                text = text + (f"\nwq_{k}: {self.get_wq_k(k):.4f}, "
                               f"w_{k}: {self.get_w_k(k):.4f}, "
                               f"lq_{k}: {self.get_lq_k(k):.4f}, "
                               f"l_{k}: {self.get_l_k(k):.4f}")
        return text

    def get_lamda_k(self, k: int = None) -> float | tuple:
        """
        Get the arrival rate for one priority class.

        Args:
        k: The priority class, 1 = highest priority. If omitted,
        the rates for all classes are returned.

        Returns:
        tuple: All class arrival rates, if k is omitted.
        float: The arrival rate for class k.
        math.nan: If the queue is invalid or k is not a class
        number (1 through the number of classes).
        """
        if k is None:
            return self.lamda_k
        if not isinstance(self.lamda_k, tuple):
            return math.nan
        if not (isinstance(k, int) and 1 <= k <= len(self.lamda_k)):
            return math.nan
        return self.lamda_k[k - 1]

    def get_b_k(self, k: int) -> float:
        """
        Calculate B_k, the remaining n of service capacity left over for
        classes lower in priority than class k:
            B_k = 1 - sum_{j=1}^{k} lamda_j / (c * mu),   B_0 = 1

        Args:
            k: The number of highest-priority classes to include,
            0 through the number of classes.

        Returns:
            float: B_k.
            math.nan: If the queue is invalid or k is out of range.
        """
        if not self.is_valid():
            return math.nan
        if not self.is_feasible():
            return math.inf
        if not (isinstance(k, int) and 0 <= k <= len(self.lamda_k)):
            return math.nan

        # list comprehension for the terms, then the  sum
        terms = [self.get_lamda_k(j) / (self.c * self.mu) for j in range(1, k + 1)]
        return 1 - sum(terms)

    def get_ro_k(self, k: int) -> float:
        """
        Calculate the utilization from priority class k and all higher
        priority classes:
            ro_k = sum_{j=1}^{k} lamda_j / (c * mu) = 1 - B_k

        Args:
            k: The priority class, 0 through the number of classes.

        Returns:
            float: ro_k.
            math.nan: If the queue is invalid or k is out of range.
            math.inf: If the queue is valid but infeasible.
        """
        b_k = self.get_b_k(k)

        if math.isinf(b_k):
            return math.inf
        return 1 - b_k

    def get_wq_k(self, k: int) -> float:
        """
        Calculate Wq,k, the average waiting time for a priority class k
        customer:
            Wq,k = (1 - ro) * Wq / (B_(k-1) * B_k)

        Args:
            k: The priority class, 1 = highest priority.

        Returns:
            float: Wq,k.
            math.nan: If the queue is invalid or k is not a class
            number.
            math.inf: If the queue is valid but infeasible.
        """
        if not self.is_valid():
            return math.nan
        if not self.is_feasible():
            return math.inf
        if not (isinstance(k, int) and 1 <= k <= len(self.lamda_k)):
            return math.nan

        # self.wq uses the lq property
        return (1 - self.ro) * self.wq / (self.get_b_k(k - 1) * self.get_b_k(k))

    def get_w_k(self, k: int) -> float:
        """
        Calculate W_k, the average time in the system for a priority
        class k customer:
            W_k = Wq,k + 1 / mu

        Args:
            k: The priority class, 1 = highest priority.

        Returns:
            float: W_k (math.nan or math.inf in the same cases as
            get_wq_k).
        """
        return self.get_wq_k(k) + 1 / self.mu

    def get_lq_k(self, k: int) -> float:
        """
        Calculate Lq,k, the average number of priority class k customers
        waiting: Lq,k = lamda_k * Wq,k

        Args:
            k: The priority class, 1 = highest priority.

        Returns:
            float: Lq,k (math.nan or math.inf in the same cases as
            get_wq_k).
        """
        return self.get_lamda_k(k) * self.get_wq_k(k)

    def get_l_k(self, k: int) -> float:
        """
        Calculate L_k, the average number of priority class k customers
        in the system (Little's Law):
            L_k = lamda_k * W_k

        Args:
            k: The priority class, 1 = highest priority.

        Returns:
            float: L_k (math.nan or math.inf in the same cases as
            get_wq_k).
        """
        return self.get_lamda_k(k) * self.get_w_k(k)