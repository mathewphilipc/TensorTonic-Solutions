def discounted_returns(rewards: list, gamma: float) -> list:
    """
    Returns one discounted return per reward. Rounding to four decimals is optional.
    """
    L = len(rewards)
    output = rewards.copy()
    for i in range(1, L):
        output[L - i - 1] = rewards[L - i - 1] + gamma*output[L - i]
    return output