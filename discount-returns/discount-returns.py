def discount_returns(rewards: list, gamma: float) -> list:
    """
    Returns the discounted return at every timestep.
    """
    L = len(rewards)
    returns = [0.0] * L
    returns[L-1] = rewards[L-1]
    for i in range(1, L):
        returns[L - i - 1] = rewards[L - i - 1] + gamma*returns[L - i]
    return returns