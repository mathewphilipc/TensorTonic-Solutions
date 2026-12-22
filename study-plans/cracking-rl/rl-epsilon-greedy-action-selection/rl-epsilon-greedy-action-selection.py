def epsilon_greedy_probs(Q_values: list, epsilon: float) -> list:
    """
    Returns the action-probability list. Rounding to four decimals is optional.
    """
    A = len(Q_values)
    Q_max = max(Q_values)
    greedy_index = -1
    for index, value in enumerate(Q_values):
        if value == Q_max:
            greedy_index = index
            break
    prob_values = [epsilon / A for i in range(A)]
    prob_values[greedy_index] += (1 - epsilon)
    return prob_values