def policy_iteration(P: list, R: list, gamma: float, eval_tol: float = 1e-8, max_iters: int = 200) -> tuple:
    """
    Returns (values, policy): float values and integer actions, one per state. Rounding the values is optional.
    """
    num_states = len(P)
    num_actions = len(P[0]) # assume nonempty state set
    pi_optimal = [0]*num_states
    for iter in range(max_iters):
        print(f"Performing iteration {iter}")
        # Perform a full loop of policy iteration until step sizes are within tolerance
        V_optimal = [0.0]*num_states
        update_size = eval_tol + 1.0
        print(f"Initial values list = {V_optimal}")
        while (update_size >= eval_tol):
            V_new = [0.0]*num_states
            for s in range(num_states):
                for sprime in range(num_states):
                    a_opt = pi_optimal[s]
                    # print(f"Transition from {s} to {sprime} via action {a} has probability {P[s][a][sprime]} and reward {R[s][a][sprime]}.")
                    V_new[s] += P[s][a_opt][sprime]*(R[s][a_opt][sprime] + gamma*V_optimal[sprime])
            update_size = max([abs(V_new[i] - V_optimal[i]) for i in range(num_states)])
            print(f"Updated from {V_optimal} to {V_new} -> update size was {update_size}.")
            V_optimal = V_new
        print(f"Final values list = {V_optimal}")

        # Compute new, slightly better policy
        pi_new = [0]*num_states
        for s in range(num_states):
            expected_outcomes = [0.0]*num_actions
            for a in range(num_actions):
                for sprime in range(num_states):
                    expected_outcomes[a] += P[s][a][sprime]*(R[s][a][sprime] + gamma*V_optimal[sprime])
            # enumerate gives (index, value) pairs
            pi_new[s] = max(enumerate(expected_outcomes), key=lambda x: x[1])[0]
        pi_optimal = pi_new

    return (V_optimal, pi_optimal)
