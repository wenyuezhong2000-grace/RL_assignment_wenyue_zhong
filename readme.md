# MH6832 Portfolio Optimization

Shared market parameters, the wealth grid, and the portfolio menu are defined in `prep.py`.

From this directory, run:

```bash
python -m pip install numpy pandas matplotlib
python task1.py
python task2.py
python task3.py
```

- `task1.py` runs value iteration and saves Figure 1.
- `task2.py` runs policy iteration, saves Figure 2, and prints Table 1.
- `task3.py` runs first-visit Monte Carlo control, saves Figure 3, and prints Table 2. It computes its benchmark using the Task 2 solver.

Each task can run independently. Figures are saved as PNG files in the working directory, replacing files with the same names.
