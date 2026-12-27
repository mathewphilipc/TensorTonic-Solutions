def value_iteration(P: list, R: list, gamma: float, tol: float = 1e-6, max_iters: int = 1000) -> tuple:
    """
    Returns (values, policy): float values and integer actions, one per state. Rounding the values is optional.
    """
    num_states = len(R)
    num_actions = len(R[0]) # assume nonzero state set
    V = [0.0]*num_states
    policy = [0]*num_states
    for iter in range(max_iters):
        Vnew = [0.0]*num_states
        for s in range(num_states):
            # Compute all outcomes for different actions starting at s
            outcomes = [0.0]*num_actions
            for a in range(num_actions):
                for sprime in range(num_states):
                    outcomes[a] += float(P[s][a][sprime])*(float(R[s][a][sprime]) + gamma*V[sprime])
            Vnew[s] = max(outcomes)
        # Compute update size in Linfty norm
        update_size = max([abs(Vnew[i] - V[i]) for i in range(num_states)])
        # Subtlety in requirements: if Linfty norm of update is smaller than tolerance, still
        # run the update, but *then* stop iterating.
        V = Vnew
        if update_size < tol:
            break


    # Compute optimal policy only using final values
    optimal_policy = [0]*num_states
    for s in range(num_states):
        outcomes = [0.0]*num_actions
        for a in range(num_actions):
            for sprime in range(num_states):
                outcomes[a] += float(P[s][a][sprime])*(float(R[s][a][sprime]) + gamma*V[sprime])
        # enumerate gives (index, value) pairs
        optimal_policy[s] = max(enumerate(outcomes), key = lambda x: x[1])[0]
    return (V, optimal_policy)