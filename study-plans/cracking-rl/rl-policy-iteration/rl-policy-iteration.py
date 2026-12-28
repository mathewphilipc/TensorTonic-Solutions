def policy_iteration(P: list, R: list, gamma: float, eval_tol: float = 1e-8, max_iters: int = 200) -> tuple:
    """
    Returns (values, policy): float values and integer actions, one per state. Rounding the values is optional.
    """
    P = np.array(P, dtype=np.float64)
    R = np.array(R, dtype=np.float64)
    num_states = P.shape[0]
    num_actions = P.shape[1] # assume nonempty state set
    pi_optimal = np.zeros(num_states, dtype=int)
    state_list = np.arange(num_states)
    for _ in range(max_iters):
        # Perform a full loop of policy iteration until step sizes are within tolerance
        V_optimal = np.zeros(num_states)
        update_size = eval_tol + 1.0
        PR_sum = (P*R).sum(axis=2)
        while (update_size >= eval_tol):
            outcomes = PR_sum + gamma*(P*V_optimal).sum(axis=2)
            V_new = outcomes[state_list, pi_optimal]
            update_size = np.max(V_new - V_optimal)
            V_optimal = V_new

        # Compute optimal policy for latest state values
        expected_outcomes = (P*(R + gamma*V_optimal)).sum(axis=2)
        new_pi = np.argmax(expected_outcomes, axis=1)
        if np.array_equal(new_pi, pi_optimal):
            break
        pi_optimal = new_pi

    return (V_optimal, pi_optimal)
