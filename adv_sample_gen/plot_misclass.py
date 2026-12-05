'''
pots misclassification rate (right to wrong over total) for each class
alsoplots wrong to right rate
info from attack log files
'''

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_misclass(right_to_wrong, wrong_to_right, accuracies, baseline_accuracy, epsilons, save_loc, surrogate):
    sns.set_palette("tab20c")
    
    fig, ax1 = plt.subplots()

    # Left Y-axis: Misclassifications
    ax1.plot(epsilons, right_to_wrong, label='Correct to Incorrect', color='tab:green')
    ax1.plot(epsilons, wrong_to_right, label='Incorrect to Correct', color='tab:red')
    ax1.set_xlabel("Epsilon")
    ax1.set_ylabel("# of Samples", color='black')
    ax1.tick_params(axis='y', labelcolor='black')

    # Combine legend for both lines on left axis
    lines_1, labels_1 = ax1.get_legend_handles_labels()

    # Right Y-axis: Accuracy
    ax2 = ax1.twinx()
    ax2.axhline(y=baseline_accuracy, color='gray', linestyle=':', linewidth=1, label='Original Accuracy')
    ax2.plot(epsilons, accuracies, label='Perturbed Accuracy', color='tab:blue', linestyle='dotted', linewidth=2)
    ax2.set_ylabel("Accuracy", color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    ax2.set_ylim(0.0, 1.0)


    # Combine legends from both axes
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='best', fontsize='small')

    plt.title(f"{surrogate} Classification Analysis vs Epsilon")
    plt.tight_layout()
    plt.savefig(save_loc + f'misclass_plots_{surrogate}.png', dpi=400)

model_type = 'defended'
window_size = 30
surrogate = 'FCN'

if model_type == 'undefended':
    save_loc = f'/home/anne/scripts/fgsm/adv_sample_gen/{model_type}/'
else:
    save_loc = f'/home/anne/scripts/fgsm/adv_sample_gen/{model_type}_{window_size}/'

total_preds = 3381
'''
LSTM win=30
adv_accuracies =  [0.77, 0.75, 0.73, 0.71, 0.69, 0.69, 0.67, 0.66, 0.65, 0.63, 0.64]
right_to_wrong = [0, 404, 453, 535, 578, 588, 638, 653, 715, 765, 751]
wrong_to_right = [0, 336, 324, 329, 320, 307, 291, 303, 305, 306, 308]
'''

'''
#LSTM win=60
adv_accuracies = [0.85, 0.82, 0.78, 0.75, 0.71, 0.69, 0.66, 0.64, 0.62, 0.6, 0.58]
right_to_wrong = [0, 344, 457, 563, 675, 746, 836, 880, 946, 1017, 1069]
wrong_to_right = [0, 249, 228, 209, 203, 187, 170, 170, 157, 158, 150]

'''


#FCN defended win=60
# adv_accuracies = [0.84, 0.65, 0.46, 0.33, 0.26, 0.22, 0.2, 0.19, 0.18, 0.18, 0.19]
# right_to_wrong =  [0, 643, 1279, 1730, 1956, 2098, 2170, 2219, 2241, 2236, 2220]
# wrong_to_right =  [0, 0, 0, 3, 4, 8, 10, 13, 15, 20, 24]


#FCN defended win=30
right_to_wrong = [0, 981, 1602, 1901, 2026, 2101, 2145, 2184, 2202, 2212, 2206]
wrong_to_right = [0, 0, 0, 2, 4, 8, 8, 11, 13, 15, 17]
adv_accuracies = [0.87, 0.57, 0.39, 0.3, 0.27, 0.25, 0.23, 0.22, 0.22, 0.22, 0.22]


'''
#FCN defended wf-db2
adv_accuracies = [0.88, 0.61, 0.47, 0.39, 0.36, 0.34, 0.32, 0.3, 0.28, 0.27, 0.26]
right_to_wrong = [0, 895, 1369, 1626, 1743, 1825, 1892, 1957, 2000, 2044, 2092]
wrong_to_right = [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 5]
'''
'''
#FCN defended wf-haar
adv_accuracies =  [0.89, 0.6, 0.44, 0.36, 0.32, 0.29, 0.28, 0.26, 0.25, 0.24, 0.24]
right_to_wrong = [0, 986, 1505, 1799, 1926, 2016, 2078, 2135, 2181, 2199, 2223]
wrong_to_right = [0, 0, 0, 0, 2, 2, 3, 5, 5, 5, 10]
'''
'''
# LSTM defended wf-db2
adv_accuracies = [0.75, 0.69, 0.64, 0.63, 0.58, 0.56, 0.55, 0.54, 0.52, 0.51, 0.51]
right_to_wrong = [0, 507, 650, 706, 824, 895, 924, 966, 1028, 1050, 1057]
wrong_to_right = [0, 328, 299, 304, 274, 257, 250, 253, 260, 267, 254]

'''
'''
#LSTM defended wf-haar
adv_accuracies = [0.76, 0.72, 0.69, 0.68, 0.65, 0.64, 0.63, 0.62, 0.61, 0.6, 0.6]
right_to_wrong = [0, 488, 559, 602, 679, 709, 738, 780, 803, 843, 848]
wrong_to_right = [0, 357, 328, 331, 315, 307, 308, 309, 291, 310, 303]
'''

#FCN
# right_to_wrong = [0, 1213, 1676, 1874, 1993, 2052, 2097, 2124, 2146, 2167, 2183]
# wrong_to_right = [0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 6]
# adv_accuracies = [0.92, 0.57, 0.43, 0.37, 0.34, 0.32, 0.3, 0.3, 0.29, 0.29, 0.28]


'''
#LSTM
adv_accuracies = [0.81, 0.68, 0.58, 0.53, 0.51, 0.5, 0.5, 0.51, 0.54, 0.58, 0.6]
right_to_wrong = [0, 699, 964, 1103, 1192, 1216, 1208, 1192, 1121, 1026, 973]
wrong_to_right = [0, 261, 196, 178, 176, 182, 183, 204, 227, 254, 273]
'''

epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
baseline = adv_accuracies[0]

plot_misclass(right_to_wrong, wrong_to_right, adv_accuracies, baseline, epsilons, save_loc, surrogate)