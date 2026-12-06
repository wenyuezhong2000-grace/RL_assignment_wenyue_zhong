import itertools
import numpy as np


# 1. set up parameters

# number of stocks
d = 10

# returns of each stock when it goes up
r_up = np.array(
    [0.06, 0.07, 0.08, 0.09, 0.10,
     0.11, 0.12, 0.13, 0.14, 0.15],
    dtype=float
)

# returns of each stock when it goes down
r_down = np.array(
    [-0.03, -0.04, -0.05, -0.06, -0.07,
     -0.08, -0.09, -0.10, -0.11, -0.12],
    dtype=float
)

# probabilities of each stock going up
p_up = np.array(
    [0.45, 0.48, 0.51, 0.54, 0.57,
     0.60, 0.63, 0.66, 0.69, 0.72],
    dtype=float
)


# wealth grid
L = 20.0
H = 100.0
grid_step = 1.0

wealth_grid = np.arange(L, H, grid_step, dtype=float)
x0 = 50.0


# Investment menu: rows are portfolios, columns are stocks.
# Every portfolio invests a total of L.
# Keep all single-stock portfolios and add 2-, 3-, 4-, and 10-stock allocations.

mixed_portfolios = [
    ("Half_Stock_1_Half_Stock_2", {1: 0.50, 2: 0.50}),
    ("Half_Stock_9_Half_Stock_10", {9: 0.50, 10: 0.50}),
    ("Three_Stock_Equal_Weight", {2: 1/3, 5: 1/3, 9: 1/3}),
    ("Three_Stock_Tilted", {1: 0.50, 6: 0.30, 10: 0.20}),
    ("Four_Stock_Equal_Weight", {3: 0.25, 5: 0.25, 8: 0.25, 10: 0.25}),
    ("All_Stocks_Equal_Weight", {i: 1 / d for i in range(1, d + 1)}),
]

portfolio_menu = np.zeros((d + len(mixed_portfolios), d), dtype=float)
portfolio_names = [f"Stock_{i + 1}" for i in range(d)]

for i in range(d):
    portfolio_menu[i, i] = L

for row, (name, weights) in enumerate(mixed_portfolios, start=d):
    for stock, weight in weights.items():
        portfolio_menu[row, stock - 1] = L * weight
    portfolio_names.append(name)


# risk aversion and discount factor
alpha = 0.02
gamma = 0.95

# portfolio_cost: b(a) = a_1 + ... + a_d
portfolio_cost = portfolio_menu.sum(axis=1)

# the indices of portfolios that are feasible given the current wealth x
def feasible_portfolio_indices(x):
    return np.flatnonzero(portfolio_cost <= x + 1e-12)

# 2. enumerate all possible market outcomes and compute their probabilities

# each row is a market outcome, each column corresponds to a stock
# 1 for up and 0 for down
outcome_bits = np.array(
    list(itertools.product([0, 1], repeat=d)),
    dtype=int
)

# returns[k, i] refers to the return of stock i in the k-th market outcome
returns = np.where(
    outcome_bits == 1,
    r_up[None, :],
    r_down[None, :]
)

# outcome_prob[k] is the probability of the k-th market outcome
outcome_prob = np.prod(
    np.where(
        outcome_bits == 1,
        p_up[None, :],
        (1 - p_up)[None, :]
    ),
    axis=1
)

# 3. calculate the expected amount gain and variance of amount gain for each portfolio

# portfolio_return has one row per market outcome and one column per portfolio.
# for k-th market outcome, the amount gain of portfolio j is a · Z
portfolio_return = returns @ portfolio_menu.T

# the expected amount gain of each portfolio
portfolio_mean_gain = outcome_prob @ portfolio_return

# the variance of amount gain of each portfolio
portfolio_var_gain = outcome_prob @ (
    (portfolio_return - portfolio_mean_gain[None, :]) ** 2
)


# 4. wealth projection

# two terminal states: LOW, HIGH
LOW = -1
HIGH = -2

def project_wealth(y):
    if y < L:
        return LOW

    if y >= H:
        return HIGH

    grid_index = np.searchsorted(wealth_grid, y, side="right") - 1
    return int(grid_index)


# 5. utility function and one-step value function

def utility(y):
    return 1.0 - np.exp(-alpha * y)


def one_step_value(x, portfolio_index, value):
    portfolio = portfolio_menu[portfolio_index]

    # reward y-t+1
    y = x + returns @ portfolio

    next_state_indices = np.searchsorted(wealth_grid, y, side="right") - 1
    next_state_indices[y >= H] = HIGH

    # the value for terminal states is 0
    continuation_value = np.zeros_like(y, dtype=float)

    # continual states: wealth in [L, H)
    still_in_grid = next_state_indices >= 0
    continuation_value[still_in_grid] = value[
        next_state_indices[still_in_grid]
    ]

    # expected value of taking action portfolio_index in state x
    return outcome_prob @ (
        utility(y) + gamma * continuation_value
    )


x0_idx = int(np.flatnonzero(np.isclose(wealth_grid, x0))[0])
feasible_by_state = [feasible_portfolio_indices(x) for x in wealth_grid]
