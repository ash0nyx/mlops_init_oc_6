"""Business cost metric for the credit scoring model.

A false negative (a defaulter accepted, so lost capital) is far costlier than a false
positive (a good client refused, so lost margin). We weight a false negative ten times a
false positive and minimize the total cost to choose the model and the decision threshold.
"""

import numpy as np


def business_cost(y_true, y_pred, cost_fn=10, cost_fp=1):
    """Total business cost of a set of predictions.

    Args:
        y_true: true labels (1 = default, 0 = repaid).
        y_pred: predicted labels (1 = refuse the loan, 0 = accept).
        cost_fn: cost weight of a false negative (default 10).
        cost_fp: cost weight of a false positive (default 1).

    Returns:
        int: cost_fn * false_negatives + cost_fp * false_positives.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    fn = ((y_true == 1) & (y_pred == 0)).sum()   # missed defaulters (costly)
    fp = ((y_true == 0) & (y_pred == 1)).sum()   # rejected good clients (cheaper)
    return int(cost_fn * fn + cost_fp * fp)
