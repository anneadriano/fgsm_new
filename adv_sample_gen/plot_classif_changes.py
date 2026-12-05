'''
Plots number of samples that were initially classified correctly and then misclassified after perturbation
OR
Plots number of samples that were initially misclassified and then classified correctly after perturbation
Specify surrogate model
'''

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_data(epsilons, plot_data, plot_type, save_file, surrogate):
    plt.figure(figsize=(8, 5))

    plot_labels = ['Undefended', 'MAF_30', 'MAF_60', 'WF_db2', 'WF_haar']

    if surrogate.upper() == 'LSTM':
        colors = {
            'Undefended': '#ff7f0e',     # orange
            'MAF_30': '#d62728',         # red
            'MAF_60': '#b2182b',         # darker red
            'WF_db2': '#fdbf11',         # mustard yellow
            'WF_haar': '#e6ac00'         # darker mustard
        }
    elif surrogate.upper() == 'FCN':
        colors = {
            'Undefended': '#1f77b4',     # blue
            'MAF_30': '#2ca02c',         # green
            'MAF_60': '#006400',         # dark green
            'WF_db2': '#9467bd',         # purple
            'WF_haar': '#6a3d9a'         # dark purple
        }
    else:
        # fallback to gray if unknown surrogate
        colors = {label: '#7f7f7f' for label in plot_labels}

    for data, label in zip(plot_data, plot_labels):
        plt.plot(epsilons, data, marker='o', label=label, color=colors[label])


    plt.title(f"FGSM Net Attack Effectiveness (Instances): {surrogate} Surrogate")
    plt.xlabel("Perturbation Strength")
    plt.ylabel("Number of Samples")
    plt.yticks(np.arange(0, 2600, 250))
    plt.xticks(epsilons, [f"{eps:.2f}" for eps in epsilons])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_file, dpi=400)
    plt.close()

    return


epsilons = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

surrogate = 'FCN'
plot_type = 'classificationDifference'  # 'wrongToRight' or 'rightToWrong'

if surrogate == 'FCN':
    undefended_rtw = [1213, 1676, 1874, 1993, 2052, 2097, 2124, 2146, 2167, 2183]  #right to wrong
    undefended_wtr = [0, 0, 1, 2, 3, 3, 4, 5, 6, 6] #wrong to right
    defended_30_rtw = [981, 1602, 1901, 2026, 2101, 2145, 2184, 2202, 2212, 2206]
    defended_30_wtr = [0, 0, 2, 4, 8, 8, 11, 13, 15, 17]  
    defended_60_rtw = [643, 1279, 1730, 1956, 2098, 2170, 2219, 2241, 2236, 2220]
    defended_60_wtr = [0, 0, 3, 4, 8, 10, 13, 15, 20, 24]
    defended_db2_rtw = [895, 1369, 1626, 1743, 1825, 1892, 1957, 2000, 2044, 2092]
    defended_db2_wtr = [0, 0, 0, 0, 0, 0, 0, 1, 2, 5]
    defended_haar_rtw = [986, 1505, 1799, 1926, 2016, 2078, 2135, 2181, 2199, 2223]
    defended_haar_wtr = [0, 0, 0, 2, 2, 3, 5, 5, 5, 10]
else:
    undefended_rtw = [699, 964, 1103, 1192, 1216, 1208, 1192, 1121, 1026, 973]
    undefended_wtr = [261, 196, 178, 176, 182, 183, 204, 227, 254, 273]  
    defended_haar_rtw = [488, 559, 602, 679, 709, 738, 780, 803, 843, 848]
    defended_haar_wtr = [357, 328, 331, 315, 307, 308, 309, 291, 310, 303]
    defended_db2_rtw  = [507, 650, 706, 824, 895, 924, 966, 1028, 1050, 1057]
    defended_db2_wtr = [328, 299, 304, 274, 257, 250, 253, 260, 267, 254]
    defended_60_rtw  = [344, 457, 563, 675, 746, 836, 880, 946, 1017, 1069]
    defended_60_wtr = [249, 228, 209, 203, 187, 170, 170, 157, 158, 150]
    defended_30_rtw = [404, 453, 535, 578, 588, 638, 653, 715, 765, 751]
    defended_30_wtr = [336, 324, 329, 320, 307, 291, 303, 305, 306, 308]      

if plot_type == 'wrongToRight':
    save_file = f'/home/anne/scripts/fgsm/figures/misclass_plots_surr/wrongToRight_{surrogate}.png'
    plot_labels = ['Undefended', 'MAF (win=30)', 'MAF (win=60)', 'WF (db2)', 'WF (haar)']

elif plot_type == 'rightToWrong':
    save_file = f'/home/anne/scripts/fgsm/figures/misclass_plots_surr/rightToWrong_{surrogate}.png'
   
else:
    save_file = f'/home/anne/scripts/fgsm/figures/misclass_plots_surr/classifDiff_{surrogate}.png'

    for i in range(len(undefended_rtw)):
        undefended_diff = np.array(undefended_rtw) - np.array(undefended_wtr)
        defended_30_diff = np.array(defended_30_rtw) - np.array(defended_30_wtr)
        defended_60_diff = np.array(defended_60_rtw) - np.array(defended_60_wtr)
        defended_db2_diff = np.array(defended_db2_rtw) - np.array(defended_db2_wtr)
        defended_haar_diff = np.array(defended_haar_rtw) - np.array(defended_haar_wtr)


    data = [undefended_diff, defended_30_diff, defended_60_diff, defended_db2_diff, defended_haar_diff]

plot_data(epsilons, data, plot_type, save_file, surrogate)
