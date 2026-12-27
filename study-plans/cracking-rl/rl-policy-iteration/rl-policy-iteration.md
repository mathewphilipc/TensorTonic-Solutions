# <span style="font-size: 20px;">Policy Iteration</span>

**Policy iteration** alternates between estimating the return of a policy and choosing actions greedily using those estimates. The classical guarantee assumes exact evaluation. Here the evaluation tolerance determines how much error can remain when the actions are compared.

---

## The Two Steps

<span style="font-size: 14px;">**Policy evaluation** computes $V$ for the current deterministic policy $\pi$ by sweeping the Bellman expectation backup until the values settle:</span>

$$
V[s] \leftarrow \sum_{s'} P(s' \mid s, \pi(s)) \left[ R(s, \pi(s), s') + \gamma \, V[s'] \right]
$$

<span style="font-size: 14px;">This sweep repeats until $\max_s |V_{\text{new}}[s] - V[s]| < \texttt{eval\_tol}$. Because the policy is fixed, there is no max here, the equation is linear in $V$.</span>

<span style="font-size: 14px;">**Policy improvement** then greedifies the policy with respect to the freshly computed values:</span>

$$
\pi_{\text{new}}(s) \leftarrow \arg\max_{a} \sum_{s'} P(s' \mid s, a) \left[ R(s, a, s') + \gamma \, V[s'] \right]
$$

Choose the lowest action index among maximizers. Stop when no action changes or when the specified number of improvements has been completed. The output pairs the last evaluated values with the latest improved policy.

---

## <span style="font-size: 16px;">The Idea</span>

Evaluation holds the action in each state fixed and solves the Bellman expectation equation. Improvement compares all available actions using the resulting continuation values.

With $S$ states and $A$ choices per state, there are at most $A^S$ deterministic policies. To see why the exact algorithm terminates, we need to distinguish genuine improvements from changes between tied actions.

For a finite discounted problem with $0\leq\gamma<1$, repeated expectation backups approach the unique value function of the current policy. The following argument uses that limiting value $V^\pi$.

---

## <span style="font-size: 16px;">The Policy Improvement Theorem</span>

<span style="font-size: 14px;">The correctness of the whole method rests on one result. Define the action value of taking $a$ once then following $\pi$:</span>

$$
Q^\pi(s, a) = \sum_{s'} P(s' \mid s, a) \left[ R(s, a, s') + \gamma \, V^\pi(s') \right]
$$

<span style="font-size: 14px;">The **policy improvement theorem** states that if a new policy $\pi'$ satisfies $Q^\pi(s, \pi'(s)) \geq V^\pi(s)$ for every state, then $V^{\pi'}(s) \geq V^\pi(s)$ for every state. In words: if at each state the new action looks at least as good under the old values, the new policy is genuinely at least as good everywhere.</span>

The greedy policy satisfies the inequality because the current action is among the candidates. If the current action maximizes $Q^\pi$ everywhere, $V^\pi$ satisfies the Bellman optimality equation and the policy is optimal. This conclusion uses the exact $Q^\pi$.

---

## When improvement is strict

A change of action improves the value strictly at state $s$ if $Q^\pi(s,\pi'(s))>V^\pi(s)$. The first inequality below is then strict. The second follows by repeatedly applying the new policy's monotone Bellman backup.

$$
V^\pi(s) \leq Q^\pi(s, \pi'(s)) \leq Q^{\pi'}(s, \pi'(s)) = V^{\pi'}(s)
$$

If every change is a tie, the old values already solve the new policy's evaluation equation. With exact evaluation, a fixed lowest-index rule picks the same maximizers again. Otherwise some value strictly improves and none decreases, so the policy cannot recur. Finiteness now gives termination.

---

## Worked Example (2-state, 2-action)

<span style="font-size: 14px;">States $\{0, 1\}$, $\gamma = 0.9$, deterministic transitions. State $0$: $a_0$ stays in $0$ (reward $1$), $a_1$ moves to $1$ (reward $0$). State $1$: $a_0$ stays in $1$ (reward $5$), $a_1$ moves to $0$ (reward $0$). Start with the policy $\pi = [a_0, a_1]$ (stay in $0$, leave $1$).</span>

<span style="font-size: 14px;">1. **Evaluate $\pi = [a_0, a_1]$:** state $0$ stays in $0$: $V(0) = 1 + 0.9 V(0)$. State $1$ moves to $0$: $V(1) = 0 + 0.9 V(0)$. Solving: $V(0) = 1/(1-0.9) = 10$, $V(1) = 0.9 \cdot 10 = 9$. So $V = [10, 9]$</span>

<span style="font-size: 14px;">2. **Improve:** state $0$: $Q(0, a_0) = 1 + 0.9 \cdot 10 = 10$, $Q(0, a_1) = 0 + 0.9 \cdot 9 = 8.1$, so keep $a_0$. State $1$: $Q(1, a_0) = 5 + 0.9 \cdot 9 = 13.1$, $Q(1, a_1) = 0 + 0.9 \cdot 10 = 9$, so switch to $a_0$. New policy $\pi = [a_0, a_0]$ (changed)</span>

<span style="font-size: 14px;">3. **Evaluate $\pi = [a_0, a_0]$:** $V(0) = 1 + 0.9 V(0) = 10$; $V(1) = 5 + 0.9 V(1) = 50$. So $V = [10, 50]$</span>

<span style="font-size: 14px;">4. **Improve:** state $0$: $Q(0, a_0) = 1 + 0.9 \cdot 10 = 10$, $Q(0, a_1) = 0.9 \cdot 50 = 45$, so switch to $a_1$. State $1$: $Q(1, a_0) = 5 + 0.9 \cdot 50 = 50$ beats $a_1$, keep $a_0$. New policy $\pi = [a_1, a_0]$ (changed)</span>

<span style="font-size: 14px;">5. **Evaluate $\pi = [a_1, a_0]$:** $V(1) = 5 + 0.9 V(1) = 50$; $V(0) = 0.9 \cdot 50 = 45$. So $V = [45, 50]$</span>

<span style="font-size: 14px;">6. **Improve:** state $0$: $Q(0, a_1) = 0.9 \cdot 50 = 45$ beats $Q(0, a_0) = 1 + 0.9 \cdot 45 = 41.5$, keep $a_1$. State $1$: keep $a_0$. No action changed, so stop</span>

<span style="font-size: 14px;">The result is $V^* = [45, 50]$ and $\pi^* = [a_1, a_0]$, matching the value-iteration answer for the same MDP. Notice the policy converged in three improvement steps, and each evaluation was solved exactly via the linear self-loop equations.</span>

---

## <span style="font-size: 16px;">The Algorithm Step by Step</span>

1. Start with action 0 and value 0 in every state.

<span style="font-size: 14px;">2. **Policy evaluation:** repeatedly sweep $V[s] \leftarrow \sum_{s'} P(s' \mid s, \pi(s))[R(s, \pi(s), s') + \gamma V[s']]$ over all states until $\max_s |V_{\text{new}}[s] - V[s]| < \texttt{eval\_tol}$</span>

<span style="font-size: 14px;">3. **Policy improvement:** for each state compute $Q(s, a)$ for every action and set $\pi_{\text{new}}(s) = \arg\max_a Q(s, a)$, breaking ties toward the lowest index</span>

4. Stop if the policy is unchanged or the improvement limit is reached. Otherwise evaluate the new policy starting from the latest values.

At the iteration limit the latest policy may have just changed. The returned values still describe the preceding evaluation, with no additional sweep.

---

## <span style="font-size: 16px;">Stochastic Transition Example</span>

<span style="font-size: 14px;">Improvement compares expected action values, so stochastic outcomes are handled inside the $Q$ computation. Suppose during an improvement step a state $s$ has values-so-far $V = [V(1), V(2)] = [20, 4]$, $\gamma = 0.9$, and two actions:</span>

* <span style="font-size: 14px;">$a_0$: deterministic to state $2$, reward $6$. $Q(s, a_0) = 6 + 0.9 \cdot 4 = 9.6$</span>
* <span style="font-size: 14px;">$a_1$: to state $1$ with prob $0.5$ (reward $0$), to state $2$ with prob $0.5$ (reward $0$). $Q(s, a_1) = 0.5(0.9 \cdot 20) + 0.5(0.9 \cdot 4) = 9 + 1.8 = 10.8$</span>

<span style="font-size: 14px;">Improvement picks $a_1$ since $10.8 > 9.6$, even though $a_0$ has the larger immediate reward. The greedy step weighs the full discounted expectation of each action, not the one-step reward, which is exactly what makes the improved policy provably better under the current values.</span>

---

## <span style="font-size: 16px;">Evaluation: Iterative vs Exact</span>

<span style="font-size: 14px;">Policy evaluation can be done two ways. The **iterative** form sweeps the expectation backup until $\texttt{eval\_tol}$ is met, costing $O(S^2)$ per sweep (for a fixed policy each state has one action). The **exact** form solves the linear system $V = (I - \gamma P^\pi)^{-1} R^\pi$ directly in $O(S^3)$, since with a fixed policy the Bellman expectation equation is linear.</span>

The exercise stops evaluation when the largest absolute change falls below the supplied tolerance. A small difference between competing action values can be reversed by errors in the continuation values.

---

## <span style="font-size: 16px;">Relation to Value Iteration and Modified Policy Iteration</span>

<span style="font-size: 14px;">Value iteration is the extreme case of policy iteration where evaluation is **truncated to a single sweep** before improving. Full policy iteration sits at the other extreme, evaluating to convergence each time. Between them lies **modified policy iteration**, which runs a fixed small number of evaluation sweeps per improvement, often the most efficient choice in practice.</span>

* <span style="font-size: 14px;">**Policy iteration:** few outer iterations, each expensive (full evaluation). Best when evaluation is cheap relative to the number of policies</span>
* <span style="font-size: 14px;">**Value iteration:** many cheap sweeps, no separate evaluation. Best when the state space is large and full evaluation is costly</span>
* <span style="font-size: 14px;">**Modified policy iteration:** a tunable middle ground that usually dominates both on wall-clock time</span>

---

## How a loose tolerance can hide a better action

Let $\gamma=0.9$. Staying in state 0 earns 1 each step. Switching to state 1 earns zero immediately, then state 1 pays 1.5 each step forever. Starting from zero under the stay policy, one sweep gives $[1,1.5]$. With tolerance 2, evaluation stops here. Staying scores $1+0.9(1)=1.9$ and switching scores $0.9(1.5)=1.35$, so the policy stays unchanged.

Exact evaluation gives $[10,15]$ by summing the two geometric series. Switching now scores $0.9(15)=13.5$, beating the value 10 of staying. Stability under approximate evaluation alone cannot certify optimality.

---

## <span style="font-size: 16px;">Warm-Starting Evaluation</span>

The exercise carries the latest values into the next evaluation. When the policies have similar returns this can save sweeps. Approximate values can lie above or below the next policy's true values, so each new evaluation still needs its stopping check.

---

## <span style="font-size: 16px;">Complexity and Convergence Rate</span>

For dense transitions an evaluation sweep costs $O(S^2)$ and comparing every action costs $O(S^2 A)$. Tightening the evaluation tolerance can require more sweeps, particularly when $\gamma$ is close to one, but can help distinguish actions with similar returns.

---

## <span style="font-size: 16px;">Pitfalls</span>

* <span style="font-size: 14px;">**Not re-initializing or carrying stale values into evaluation incorrectly.** Each evaluation must compute the value of the current policy. Warm-starting evaluation from the previous policy's values is fine and speeds convergence, but the sweep must still run until $\texttt{eval\_tol}$ is met, otherwise the improvement step sees values that do not reflect the current policy and may pick wrong actions or fail to converge.</span>
* **Changing the tie rule.** Alternating between equally good actions can keep the policy changing even when the exact values have stabilized. Use the lowest index consistently.
* <span style="font-size: 14px;">**Using the max in policy evaluation.** Evaluation must use the fixed policy action $\pi(s)$, not a max over actions. Slipping a max into the evaluation backup turns it into value iteration and breaks the clean separation, often producing values that do not match the policy being improved.</span>
* <span style="font-size: 14px;">**Comparing rounded values for the argmax or the change test.** If you round to 4 decimals, do it only for the output. Using rounded values inside the evaluation tolerance check or the improvement argmax can cause spurious action flips or premature stopping. Keep the internal computation in full precision.</span>

---