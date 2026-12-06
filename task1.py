"""Task 1: value iteration and Figure 1."""

import matplotlib.pyplot as plt
import numpy as np

from prep import feasible_by_state, one_step_value, portfolio_menu, portfolio_names, wealth_grid, x0, x0_idx


def main():
    eta = 1e-8
    max_sweeps = 10_000

    n_states = len(wealth_grid)
    # v_0(x) = 0
    value = np.zeros(n_states, dtype=float)
    value_at_x0_history = [value[x0_idx]]

    for sweep in range(1, max_sweeps + 1):
        new_value = np.zeros(n_states, dtype=float)

        for state_idx, x in enumerate(wealth_grid):
            action_ids = feasible_by_state[state_idx]

            q_values = np.array([
                one_step_value(x, action_id, value)
                for action_id in action_ids
            ])

            new_value[state_idx] = np.max(q_values)

        max_change = np.max(np.abs(new_value - value))

        value = new_value
        value_at_x0_history.append(value[x0_idx])

        if max_change <= eta:
            print(f"converges at {sweep} rounds, max change is {max_change:.3e}")
            break
    else:
        raise RuntimeError("reaches the maximum of sweeps, but still not converged.")


    # find greedy portfolio at x0 using the converged value function
    x0_actions = feasible_by_state[x0_idx]

    x0_q_values = np.array([
        one_step_value(x0, action_id, value)
        for action_id in x0_actions
    ])

    best_position = int(np.argmax(x0_q_values))
    best_action_id = x0_actions[best_position]

    print(f"v*(x0) = {value[x0_idx]:.10f}")
    print(f"greedy at x0: {portfolio_names[best_action_id]}")
    print("investment allocation for the greedy portfolio:")

    for stock_idx, amount in enumerate(portfolio_menu[best_action_id]):
        if amount > 0:
            print(f"  Stock {stock_idx + 1}: {amount:.2f}")


    # plot v_k(x0) against the number of sweeps
    plt.figure(figsize=(8, 5))
    plt.plot(range(len(value_at_x0_history)), value_at_x0_history)
    plt.xlabel("Value-iteration sweep k")
    plt.ylabel(r"$v_k(x_0)$")
    plt.title(r"Value iteration at initial wealth $x_0$")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("task1_value_iteration.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
