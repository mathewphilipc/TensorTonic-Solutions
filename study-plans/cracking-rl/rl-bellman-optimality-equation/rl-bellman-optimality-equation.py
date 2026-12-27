def bellman_optimality_backup(P: list, R: list, gamma: float, V: list) -> list:
    """
    Returns one updated state value per state. Rounding to four decimals is optional.
    """
    # Pure list solution:
    #num_states = len(V)
    #num_actions = len(R[0]) # assume nonzero set of states
    #Vnew = [0.0]*num_states
    #for s in range(num_states):
    #    discounted_values = [0.0]*num_actions
        # Enumerate expected values of all actions a starting at s, find max
    #    for a in range(num_actions):
    #        for sprime in range(num_states):
    #            discounted_values[a] += P[s][a][sprime]*(R[s][a][sprime] + gamma*V[sprime])
    #    Vnew[s] = max(discounted_values)
    # return Vnew
    # Vectorized solution:
    P = np.array(P, dtype=np.float64)
    R = np.array(R, dtype=np.float64)
    V = np.array(V, dtype=np.float64)
    # np broadcasting adds dimensions on the left, so R + gamma*V is correct
    outputs = P*(R + gamma*V)
    # now sum over sprime and maximize over a
    return outputs.sum(axis=2).max(axis=1).tolist()