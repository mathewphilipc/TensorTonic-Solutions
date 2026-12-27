def bellman_expectation_backup(P: list, R: list, policy: list, gamma: float, V: list) -> list:
    """
    Returns one updated state value per state. Rounding to four decimals is optional.
    """
    num_states = len(V)
    num_actions = len(policy[0]) # assume nonempty collection of states
    Vnew = [0]*num_states
    # Directly translate Bellman backup rule to a sum
    for s in range(num_states):
        for a in range(num_actions):
            pias = policy[s][a]
            for sprime in range(num_states):
                Vnew[s] += pias*P[s][a][sprime]*(R[s][a][sprime] + gamma*V[sprime])
    return Vnew