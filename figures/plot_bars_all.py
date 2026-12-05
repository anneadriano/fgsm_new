'''
Plot bar graphs of the adversarial testing results
plots results from each epsilon value for each surrogate model
plotting by defense type
performs same function as adv_testing/compateEpsilon.py but with bars
'''

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import ast

save_loc = '/home/anne/scripts/fgsm/figures/'
defense = 'undefended'
filepath_FCN = f'/home/anne/scripts/fgsm/adv_testing/FCN/{defense}/calc_best_eps.log'
filepath_LSTM = f'/home/anne/scripts/fgsm/adv_testing/LSTM/{defense}/calc_best_eps.log'

# Data
types = ['LSTM', 'FCN']
epsilons = np.arange(0.0, 0.11, 0.01)

with open(filepath_FCN, 'r') as file:
    lines = file.readlines()
    last_line_FCN = lines[-1].strip()

with open(filepath_LSTM, 'r') as file:
    lines = file.readlines()
    last_line_LSTM = lines[-1].strip()

eps_fcn = last_line_FCN.split(':', 1)[1].strip()
eps_fcn = ast.literal_eval(eps_fcn)

eps_lstm = last_line_LSTM.split(':', 1)[1].strip()
eps_lstm = ast.literal_eval(eps_lstm)

if defense == 'defended_30':
    defense_name = 'MAF-30'
elif defense == 'defended_60':
    defense_name = 'MAF-60'
elif defense == 'defended_db2':
    defense_name = 'WF-DB2'
elif defense == 'defended_haar':
    defense_name = 'WF-Haar'
else:
    defense_name = 'NO DEFENSE'

# Plot settings
x = np.arange(len(epsilons))
width = 0.35

plt.figure(figsize=(10, 5))
plt.bar(x - width/2, eps_lstm, width=width, label='LSTM', color='#FFB347')
plt.bar(x + width/2, eps_fcn, width=width, label='FCN', color='#E57373')

# 50% horizontal line
# plt.axhline(73, color='green', linestyle='--', linewidth=1, label='No Attack/No Defense')

# Axis and legend
plt.xticks(ticks=x, labels=epsilons)
plt.ylabel('Target Model Accuracy [%]')
plt.xlabel('Perturbation Strength (fraction of LC range)')
plt.title(f'Target Model Performance vs. Perturbation Strength ({defense_name})')
plt.legend(title='Defense Type', fontsize='small')
plt.grid(axis='y', linestyle=':', alpha=0.5)
plt.tight_layout()
plt.savefig(save_loc + f'performance_bars_{defense_name}.png', dpi=400)