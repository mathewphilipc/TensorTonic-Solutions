def bellman_optimality_backup(P: list, R: list, gamma: float, V: list) -> list:
    """
    Returns one updated state value per state. Rounding to four decimals is optional.
    """
    num_states = len(V)
    num_actions = len(R[0]) # assume nonzero set of states
    Vnew = [0.0]*num_states
    for s in range(num_states):
        discounted_values = [0.0]*num_actions
        # Enumerate expected values of all actions a starting at s, find max
        for a in range(num_actions):
            for sprime in range(num_states):
                discounted_values[a] += P[s][a][sprime]*(R[s][a][sprime] + gamma*V[sprime])
        Vnew[s] = max(discounted_values)
    return Vnew