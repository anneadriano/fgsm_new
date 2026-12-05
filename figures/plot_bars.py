'''
Plot bar graphs of the adversarial testing results
takes the accuracy from the most effective epsilon value when testing on surogate models
'''

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

save_loc = '/home/anne/scripts/fgsm/figures/'

# Data
types = ['perturbed & undefended', 'wf-db2', 'wf-haar', 'maf-30', 'maf-60']

# eps = 8%
# eps = 0.08
# fcn_accuracies = [48.12, 48.09, 45.31, 44.31, 46.91]
# lstm_accuracies = [48.30, 66.37, 58.92, 56.58, 50.9]

# # eps = 1%
# eps = 0.01
# fcn_accuracies = [63.18, 64.92, 62.76, 51.29, 50.7]
# lstm_accuracies = [66.64, 71.72, 70.3, 59.12, 51.4]

# # eps = 2%
# eps = 0.02
# fcn_accuracies = [56.05, 57.05, 54.27, 45.79, 49.84]
# lstm_accuracies = [58.39, 71.93, 67.79, 59.48, 51.26]

#eps = 3%
eps=0.03
fcn_accuracies = [52.68, 53.21, 49.81, 43.83, 48.68]
lstm_accuracies = [53.86, 70.87, 64.8, 58.47, 51.46]

# Define fixed colors for each adversarial type
colors = {
    'perturbed & undefended': '#FFB347',     # orange
    'wf-db2': '#E57373',    # red
    'wf-haar': '#64B5F6',   # blue
    'maf-30': '#81C784',     # green
    'maf-60': '#FFD54F'      # yellow
}

x = np.arange(2)  # Two groups: FCN and LSTM
width = 0.10
offsets = np.linspace(-width*2, width*2, len(types))

# Plot
plt.figure(figsize=(8, 4))
for i, label in enumerate(types):
    plt.bar(x[0] + offsets[i], fcn_accuracies[i], width=width, color=colors[label], label=label if x[0] == 0 else "", alpha=0.9)
    plt.bar(x[1] + offsets[i], lstm_accuracies[i], width=width, color=colors[label], alpha=0.9)

# 50% horizontal line
plt.axhline(73, color='green', linestyle='--', linewidth=1, label='No Attack/No Defense')

# Axis and legend
plt.xticks(ticks=x, labels=['FCN-FGSM Samples', 'LSTM-FGSM Samples'])
plt.ylabel('Model Accuracy [%]')
plt.xlabel('Surrogate Model')
plt.title(f'LSTM-FCN Performances by Defense Type (\u03B5 = lc_range*{eps})')
plt.legend(title='Defense Type', fontsize='small')
plt.grid(axis='y', linestyle=':', alpha=0.5)
plt.tight_layout()
plt.savefig(save_loc + f'performance_bars_{int(eps*100)}pct.png', dpi=400)