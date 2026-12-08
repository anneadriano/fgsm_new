import numpy as np

def wilson_ci(n_correct, n_total, z=1.95996398454):
    p = n_correct / n_total

    denominator = 1 + z**2 / n_total

    centre = (p + z**2 / (2 * n_total)) / denominator

    margin = (
        z * np.sqrt(
            p * (1 - p) / n_total
            + z**2 / (4 * n_total**2)
        )
    ) / denominator

    return (centre - margin) * 100, (centre + margin) * 100


cm = np.array([
    [1053, 617],
    [248, 1463]
])

n_correct = np.trace(cm)
n_total = np.sum(cm)

lower, upper = wilson_ci(n_correct, n_total)

print(f'95% CI: [{lower:.2f}%, {upper:.2f}%]')