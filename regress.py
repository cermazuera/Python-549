from numbers import Number
from toolz import isiterable

def regress(y, x):
    """
    Calculate least squares regression coefficients (beta0, beta1)
    for y = beta0 + beta1 * x + epsilon, using only explicit loops, 
    no built-in aggregation functions (sum, etc.) and no comprehensions.

    Args:
    y (iterable of numbers): Dependent variable observations.
    x (iterable of numbers): Independent variable observations.
    Must be the same length as y.

    Returns:
    tuple (beta0, beta1): The intercept and slope, if x and y are
    valid, same-length, numeric iterables.
    -1: if x and y have different lengths.
    -2: if x is not an iterable.
    -3: if y is not an iterable.
    -4: if x or y contain any non-numeric values.
    """

    # Check if variables are iterable

    if not isiterable(x):
        return -2
    if not isiterable(y):
        return -3
    # Materialized into lists so we can measure their lengths

    x_list = list(x)
    y_list = list(y)

    if len(x_list) != len(y_list):
        return -1

    # Check that values on both lists are numeric

    for value in x_list:
        if not isinstance(value, Number):
            return -4

    for value in y_list:
        if not isinstance(value, Number):
            return -4

    n = len(x_list)

    # Compute the means of x and y
    x_sum = 0
    for value in x_list:
        x_sum += value
    x_bar = x_sum / n

    y_sum = 0
    for value in y_list:
        y_sum += value
    y_bar = y_sum / n

    # Compute numerator: sum((x_i - x_bar) * (y_i - y_bar))
    numerator = 0
    for i in range(n):
        numerator = numerator + (x_list[i] - x_bar) * (y_list[i] - y_bar)

    # Compute denominator: sum((x_i - x_bar)^2)
    denominator = 0
    for i in range(n):
        denominator = denominator + (x_list[i] - x_bar) ** 2

    #Avoid division by 0
    if denominator == 0:
        return -4

    beta1 = numerator / denominator
    beta0 = y_bar - beta1 * x_bar

    return(beta0, beta1)


def regress_comp(y, x):
    """
    Calculate simple least squares regression coefficients (beta0, beta1)
    for y = beta0 + beta1 * x + epsilon, using list comprehensions and
    built-in aggregation functions (sum, len) instead of explicit loops.

    Args:
    y (iterable of numbers): Dependent variable observations.
    x (iterable of numbers): Independent variable observations.
     Must be the same length as y.

     Returns:
    tuple (beta0, beta1): The intercept and slope, if x and y are
    valid, same-length, numeric iterables.
    -1: if x and y have different lengths.
    -2: if x is not an iterable.
    -3: if y is not an iterable.
    -4: if x or y contain any non-numeric values.
    """

    # Check if variables are iterable

    if not isiterable(x):
        return -2
    if not isiterable(y):
        return -3

    # Materialized into lists so we can measure their lengths

    x_list = list(x)
    y_list = list(y)

    if len(x_list) != len(y_list):
        return -1

    # Check that variables are numeric using comprehension

    if not all(isinstance(v, Number) for v in x_list) or not all(isinstance(v, Number) for v in y_list):
        return -4

    n = len(x_list)

    # Compute the mean using sum() instead of loops
    x_bar = sum(x_list) / n
    y_bar = sum(y_list) / n

    # Compute numerator with comprehension that zips x and y together
    numerator = sum((xi - x_bar) * (yi - y_bar) for xi, yi in zip(x_list, y_list))

    # Compute denominator using the sum of squared errors of x from its mean
    denominator = sum((xi - x_bar) ** 2 for xi in x_list)

    if denominator == 0:
        return -4

    beta1 = numerator / denominator
    beta0 = y_bar - beta1 * x_bar

    return (beta0, beta1)



