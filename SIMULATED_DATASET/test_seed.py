from SIMULATED_DATASET.trial import simulate_trial


# Same seed twice
trial_a = simulate_trial(
    n_patients=5,
    seed=42,
)

trial_b = simulate_trial(
    n_patients=5,
    seed=42,
)


# Different seed
trial_c = simulate_trial(
    n_patients=5,
    seed=43,
)


print("Run A:", trial_a.total_visits)
print("Run B:", trial_b.total_visits)
print("Run C:", trial_c.total_visits)

