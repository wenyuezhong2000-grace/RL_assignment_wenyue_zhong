"""Task 3: Monte Carlo control, Figure 3, and Table 2."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prep import (
    H, HIGH, LOW, feasible_by_state, gamma, outcome_bits, outcome_prob,
    portfolio_menu, portfolio_names, portfolio_return, utility, wealth_grid, x0_idx,
)
from task2 import solve_policy_iteration

N_EPISODES = 10_000
N_TEST = 5_000
EPSILONS = [0.10, 0.30]
CHECKPOINTS = [500, 2_000, 5_000, N_EPISODES]
# P(all down) is about 0.000121, so using m=1 keeps episodes practical.
max_down_weeks = 1
random_seed = 42

# Consecutive all-down weeks trigger a forced exit
all_down_idx = np.flatnonzero(np.all(outcome_bits == 0, axis=1))[0]
m = max_down_weeks

# Precompute rewards and projected states for every sampled market outcome.
wealth_after_trade = wealth_grid[:, None, None] + portfolio_return.T[None, :, :]
reward_by_outcome = utility(wealth_after_trade)
next_by_outcome = np.searchsorted(wealth_grid, wealth_after_trade, side='right') - 1
next_by_outcome[wealth_after_trade >= H] = HIGH
outcome_cdf = np.cumsum(outcome_prob)
outcome_cdf[-1] = 1.0

expected_reward = reward_by_outcome @ outcome_prob
transition = np.zeros((*expected_reward.shape, len(wealth_grid)))
for destination in range(len(wealth_grid)):
    transition[:, :, destination] = (next_by_outcome == destination) @ outcome_prob

def make_policy(epsilon=None):
    """Initialize a policy using a fixed tie-breaking rule."""
    policy = np.zeros((len(wealth_grid), len(portfolio_menu)))

    for s, actions in enumerate(feasible_by_state):
        first_action = int(actions[0])

        if epsilon is None:
            # Exploring starts uses a deterministic initial policy
            policy[s, first_action] = 1.0
        else:
            # Initialize an epsilon-greedy policy
            policy[s, actions] = epsilon / len(actions)
            policy[s, first_action] += 1.0 - epsilon

    return policy


def choose_action(s, policy, rng):
    """Sample a feasible action from the policy at state s."""
    actions = feasible_by_state[s]
    return int(rng.choice(actions, p=policy[s, actions]))


def simulate_episode(start_s, first_a, policy, rng):
    """Simulate one episode and return its trajectory and exit type."""
    trajectory = []
    s, a = int(start_s), int(first_a)
    down_streak = 0

    policy_cdf = np.cumsum(policy, axis=1)
    policy_cdf[:, -1] = 1.0
    while True:
        outcomes = outcome_cdf.searchsorted(rng.random(128), side='right')
        action_draws = rng.random(128)
        for outcome, draw in zip(outcomes, action_draws):
            trajectory.append((s, a, reward_by_outcome[s, a, outcome]))
            down_streak = down_streak + 1 if outcome == all_down_idx else 0
            next_s = next_by_outcome[s, a, outcome]
            if next_s == LOW:
                return trajectory, "Low"
            if next_s == HIGH:
                return trajectory, "High"
            if down_streak >= m:
                return trajectory, "Forced"
            s = int(next_s)
            a = int(policy_cdf[s].searchsorted(draw, side='right'))


def evaluate_policy(policy):
    """Solve the frozen policy's Bellman equations on the Task 2 benchmark MDP."""
    policy_reward = np.sum(policy * expected_reward, axis=1)
    policy_transition = np.einsum('sa,sat->st', policy, transition)
    return np.linalg.solve(np.eye(len(wealth_grid)) - gamma * policy_transition, policy_reward)


# Uniform distribution over all feasible state-action pairs.
# This gives every feasible pair a positive probability of being selected.
feasible_pairs = np.array([
    (s, int(a))
    for s, actions in enumerate(feasible_by_state)
    for a in actions
])


# First-visit Monte Carlo control
# epsilon=None selects the exploring-starts method

def train_mc(epsilon, seed, v_star_benchmark):
    rng = np.random.default_rng(seed)
    q_hat = np.zeros((len(wealth_grid), len(portfolio_menu)))
    counts = np.zeros_like(q_hat, dtype=int)
    policy = make_policy(epsilon)
    gaps = {}
    checkpoint_actions = {}

    for episode_no in range(1, N_EPISODES + 1):

        # Exploring starts samples a feasible state-action pair uniformly.
        # Epsilon-greedy runs start from x0.
        if epsilon is None:
            s, first_a = feasible_pairs[rng.integers(len(feasible_pairs))]
        else:
            s = x0_idx
            first_a = choose_action(s, policy, rng)

        trajectory, _ = simulate_episode(s, first_a, policy, rng)

        # Compute the discounted return from each time step, working backward.
        G = 0.0
        returns_to_go = np.zeros(len(trajectory))

        for t in range(len(trajectory) - 1, -1, -1):
            G = trajectory[t][2] + gamma * G
            returns_to_go[t] = G

        # Update each state-action pair only at its first visit in this episode.
        first_visit = {}
        for t, (s, a, _) in enumerate(trajectory):
            first_visit.setdefault((s, a), t)

        for (s, a), t in first_visit.items():
            counts[s, a] += 1
            q_hat[s, a] += (
                returns_to_go[t] - q_hat[s, a]
            ) / counts[s, a]

        # Improve the policy only at visited states.
        # Unvisited states keep their previous policy.
        visited_states = {s for s, _ in first_visit}

        for s in visited_states:
            actions = feasible_by_state[s]
            greedy_a = int(actions[np.argmax(q_hat[s, actions])])

            policy[s, :] = 0.0
            if epsilon is None:
                # Exploring starts uses a deterministic greedy policy.
                policy[s, greedy_a] = 1.0
            else:
                # Update the epsilon-greedy policy at the visited state.
                policy[s, actions] = epsilon / len(actions)
                policy[s, greedy_a] += 1.0 - epsilon

        # Freeze and evaluate the current policy at each checkpoint.
        if episode_no in CHECKPOINTS:
            v_pi = evaluate_policy(policy)
            gaps[episode_no] = v_star_benchmark - v_pi[x0_idx]
            checkpoint_actions[episode_no] = portfolio_names[int(np.argmax(policy[x0_idx]))]

    return policy.copy(), gaps, checkpoint_actions


def test_policy(policy, seed):
    """Test a frozen policy without updating its Q values or policy."""
    rng = np.random.default_rng(seed)
    low = high = forced = 0
    lengths = []

    for _ in range(N_TEST):
        first_a = choose_action(x0_idx, policy, rng)
        trajectory, exit_type = simulate_episode(
            x0_idx, first_a, policy, rng
        )
        lengths.append(len(trajectory))

        if exit_type == "Low":
            low += 1
        elif exit_type == "High":
            high += 1
        else:
            forced += 1

    # Forced exits are included in the Low fraction and also reported separately.
    return {
        "Low fraction": (low + forced) / N_TEST,
        "High fraction": high / N_TEST,
        "Forced fraction": forced / N_TEST,
        "Mean weeks to exit": np.mean(lengths),
    }


def main():
    v_star_benchmark, _, _ = solve_policy_iteration()

    # Each run has its own Q table, visit counts, and policy.
    runs = {
        "Exploring starts": train_mc(None, random_seed, v_star_benchmark),
        f"Epsilon = {EPSILONS[0]}": train_mc(EPSILONS[0], random_seed + 1, v_star_benchmark),
        f"Epsilon = {EPSILONS[1]}": train_mc(EPSILONS[1], random_seed + 2, v_star_benchmark),
    }


    # Figure 3

    plt.figure(figsize=(8, 5))

    for label, (_, gaps, _) in runs.items():
        xs = sorted(gaps)
        plt.plot(xs, [gaps[n] for n in xs], marker="o", label=label)

    plt.xlabel("Training episodes n")
    plt.ylabel(r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    plt.title("First-visit Monte Carlo control")
    plt.grid(True, alpha=0.3)
    plt.legend()
    caption = [f'Greedy portfolio at x0, episode {CHECKPOINTS[0]:,} → {CHECKPOINTS[-1]:,}']
    for label, (_, _, actions) in runs.items():
        first, last = (actions[n].replace('_', ' ') for n in (CHECKPOINTS[0], CHECKPOINTS[-1]))
        caption.append(f'{label}: {first} → {last}')
    plt.figtext(0.12, 0.02, '\n'.join(caption), fontsize=8)
    plt.tight_layout(rect=(0, 0.17, 1, 1))
    plt.savefig("task3_mc_control_gap.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Table 2: test the final frozen policies from x0.
    policies_to_test = {
        "Exploring starts": runs["Exploring starts"][0],
        f"Epsilon = {EPSILONS[0]}": runs[f"Epsilon = {EPSILONS[0]}"][0],
    }

    table2 = pd.DataFrame([
        {"Policy": name, **test_policy(policy, random_seed + 100 + i)}
        for i, (name, policy) in enumerate(policies_to_test.items())
    ])

    print(f'\nTable 2. Exit outcomes from x0 ({N_TEST:,} fresh episodes per policy)')
    print(table2.to_string(index=False, float_format=lambda x: f'{x:.4f}'))


    # Print the most probable action at x0 for each tested policy.
    for name, policy in policies_to_test.items():
        actions = feasible_by_state[x0_idx]
        best_a = int(actions[np.argmax(policy[x0_idx, actions])])
        print(f"{name}: main portfolio at x0 is {portfolio_names[best_a]}")


if __name__ == "__main__":
    main()
