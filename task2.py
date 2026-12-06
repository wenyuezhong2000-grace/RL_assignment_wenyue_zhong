"""Task 2: policy iteration, Figure 2, and Table 1."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prep import L, feasible_by_state, one_step_value, portfolio_menu, portfolio_names, wealth_grid, x0, x0_idx


def solve_policy_iteration(verbose=False):
    """Return the converged value at x0 and the policy iteration history."""
    eval_eta = 1e-10
    max_eval_sweeps = 10_000
    tie_atol = 1e-12
    tie_rtol = 1e-10

    # initialize a deterministic policy (the first feasible one)
    policy = [
        int(action_ids[0])
        for action_ids in feasible_by_state
    ]

    # initialize value function for the current policy
    policy_value = np.zeros(len(wealth_grid), dtype=float)

    policy_snapshots = {}
    value_at_x0_by_round = []

    policy_round = 0

    # policy iteration

    while True:

        # policy evaluation:
        # fix the current policy, compute v_pi until the value function converges
        for eval_sweep in range(1, max_eval_sweeps + 1):
            new_policy_value = np.zeros_like(policy_value)

            for state_idx, x in enumerate(wealth_grid):
                action_idx = policy[state_idx]

                new_policy_value[state_idx] = one_step_value(
                    x,
                    action_idx,
                    policy_value
                )

            eval_change = np.max(
                np.abs(new_policy_value - policy_value)
            )
            policy_value = new_policy_value

            if eval_change <= eval_eta:
                break
        else:
            raise RuntimeError(
                f"failed to converge after {max_eval_sweeps} sweeps"
            )

        policy_snapshots[policy_round] = policy.copy()
        value_at_x0_by_round.append(float(policy_value[x0_idx]))

        if verbose:
            print(
                f"policy rounds {policy_round}: "
                f"policy evaluation used {eval_sweep} sweeps; "
                f"v_pi(x0) = {policy_value[x0_idx]:.10f}"
            )

        # B. policy improvement:
        # compare all feasible actions and choose the best one for each state
        improved_policy = policy.copy()

        for state_idx, x in enumerate(wealth_grid):
            action_ids = feasible_by_state[state_idx]

            q_values = np.array([
                one_step_value(x, int(action_idx), policy_value)
                for action_idx in action_ids
            ])

            best_q = np.max(q_values)

            # keep the current if there is a tie
            current_action = policy[state_idx]
            current_position = np.flatnonzero(
                action_ids == current_action
            )[0]

            current_is_tied = np.isclose(
                q_values[current_position],
                best_q,
                atol=tie_atol,
                rtol=tie_rtol
            )

            if current_is_tied:
                improved_policy[state_idx] = current_action
            else:
                # if current portfolio is not optimal, choose an optimal action.
                # when multiple actions are tied for optimal, select the first one in the menu.
                best_positions = np.flatnonzero(
                    np.isclose(
                        q_values,
                        best_q,
                        atol=tie_atol,
                        rtol=tie_rtol
                    )
                )
                improved_policy[state_idx] = int(
                    action_ids[best_positions[0]]
                )

        # policy converged
        if improved_policy == policy:
            if verbose:
                print(f"\npolicy is converged after {policy_round} rounds, policy iteration terminated.")
            break

        # otherwise, continue to the next round
        policy = improved_policy
        policy_round += 1

    return float(policy_value[x0_idx]), policy_snapshots, value_at_x0_by_round


def main():
    _, policy_snapshots, value_at_x0_by_round = solve_policy_iteration(verbose=True)

    # Figure 2: v_{pi_j}(x0) against policy-iteration rounds

    policy_round_numbers = range(len(value_at_x0_by_round))

    plt.figure(figsize=(8, 5))
    plt.plot(
        policy_round_numbers,
        value_at_x0_by_round,
        marker="o"
    )
    plt.xlabel("Policy-iteration round j")
    plt.ylabel(r"$v_{\pi_j}(x_0)$")
    plt.title(r"Policy iteration at initial wealth $x_0$")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        "task2_policy_iteration.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


    # Table 1: portfolios at selected rounds and wealth levels

    def format_portfolio(action_idx):
        amounts = portfolio_menu[action_idx]

        allocations = [
            f"Stock {i + 1}: {amount:g}"
            for i, amount in enumerate(amounts)
            if amount > 0
        ]

        return (
            f"{portfolio_names[action_idx]} "
            f"({', '.join(allocations)})"
        )


    # select a few wealth levels
    selected_wealths = [
        float(L),
        float(x0),
        70.0,
        float(wealth_grid[-1])
    ]

    # select a few rounds: 0, 1, 2 and the final round
    final_round = max(policy_snapshots)
    selected_rounds = sorted({
        j for j in [0, 1, 2, final_round]
        if j in policy_snapshots
    })

    table_rows = []

    for round_idx in selected_rounds:
        round_policy = policy_snapshots[round_idx]

        for x in selected_wealths:
            state_idx = np.flatnonzero(
                np.isclose(wealth_grid, x)
            )[0]
            action_idx = round_policy[state_idx]

            table_rows.append({
                "Policy round": round_idx,
                "Wealth": x,
                "Portfolio": format_portfolio(action_idx)
            })

    table1 = pd.DataFrame(table_rows)

    print("\nTable 1: Portfolios at selected rounds and wealth levels")
    print(table1.to_string(index=False))


if __name__ == "__main__":
    main()
