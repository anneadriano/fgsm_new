'''
Compare performance of samples across surrogate models 
plots classification differences (rtw - wtr)
specify defense type
'''

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_data(epsilons, plot_data, plot_type, save_file):
    plt.figure(figsize=(8, 5))
    
    if plot_type == 'Undef':
        plot_labels = ['FCN Surrogate', 'LSTM Surrogate']
        plot_type = 'Undefended'
        plot_dict = {
            'FCN Surrogate': {'data': plot_data[0], 'color': '#4A90E2'},
            'LSTM Surrogate': {'data': plot_data[1], 'color': '#F5A623'}
        }
    elif plot_type == 'MAF':
        plot_labels = ['FCN - MAF_30', 'FCN - MAF_60', 'LSTM - MAF_30', 'LSTM - MAF_60']
        plot_dict = {
            'FCN - MAF_30': {'data': plot_data[0], 'color': '#4A90E2'},
            'FCN - MAF_60': {'data': plot_data[1], 'color': '#065892'},
            'LSTM - MAF_30': {'data': plot_data[2], 'color': '#F5A623'},
            'LSTM - MAF_60': {'data': plot_data[3], 'color': '#C47A02'},
        }
    else:
        plot_labels = ['FCN - WF-db2', 'FCN - WF-haar', 'LSTM - WF-db2', 'LSTM - WF-haar']
        plot_dict = {
            'FCN - WF-db2': {'data': plot_data[0], 'color': '#4A90E2'},
            'FCN - WF-haar': {'data': plot_data[1], 'color': '#065892'},
            'LSTM - WF-db2': {'data': plot_data[2], 'color': '#F5A623'},
            'LSTM - WF-haar': {'data': plot_data[3], 'color': '#C47A02'},
        }

    # Plotting
    for label in plot_labels:
        entry = plot_dict[label]
        plt.plot(epsilons, entry['data'], marker='o', label=label, color=entry['color'])

    plt.title(f'FGSM Net Attack Effectiveness: {plot_type} Surrogate Models')
    plt.xlabel("Perturbation Strength")
    plt.ylabel("% Net Effectiveness")
    plt.yticks(np.arange(0, 101, 10))
    plt.xticks(epsilons, [f"{eps:.2f}" for eps in epsilons])
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_file, dpi=400)
    plt.close()

    return


epsilons = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

model_def = 'WF' # 'Undef.', 'MAF', 'WF'
save_file = f'/home/anne/scripts/fgsm/figures/misclass_plots_surr/surrComparison_{model_def}.png'

if model_def == 'Undef':
    fcn_rtw = np.array([1213, 1676, 1874, 1993, 2052, 2097, 2124, 2146, 2167, 2183])  #right to wrong
    fcn_wtr = np.array([0, 0, 1, 2, 3, 3, 4, 5, 6, 6]) # wrong to right
    lstm_rtw = np.array([699, 964, 1103, 1192, 1216, 1208, 1192, 1121, 1026, 973])
    lstm_wtr = np.array([261, 196, 178, 176, 182, 183, 204, 227, 254, 273])

    fcn_diff = (fcn_rtw - fcn_wtr) / (fcn_rtw + fcn_wtr) * 100
    lstm_diff = (lstm_rtw - lstm_wtr) / (lstm_rtw + lstm_wtr) * 100
    data = [fcn_diff, lstm_diff]
else:
    if model_def == 'MAF':
        fcn_maf30_rtw = np.array([981, 1602, 1901, 2026, 2101, 2145, 2184, 2202, 2212, 2206])
        fcn_maf30_wtr = np.array([0, 0, 2, 4, 8, 8, 11, 13, 15, 17])
        lstm_maf30_rtw = np.array([404, 453, 535, 578, 588, 638, 653, 715, 765, 751])
        lstm_maf30_wtr = np.array([336, 324, 329, 320, 307, 291, 303, 305, 306, 308])
        fcn_maf60_rtw = np.array([643, 1279, 1730, 1956, 2098, 2170, 2219, 2241, 2236, 2220])
        fcn_maf60_wtr = np.array([0, 0, 3, 4, 8, 10, 13, 15, 20, 24])
        lstm_maf60_rtw = np.array([344, 457, 563, 675, 746, 836, 880, 946, 1017, 1069])
        lstm_maf60_wtr = np.array([249, 228, 209, 203, 187, 170, 170, 157, 158, 150])

        fcn_diff1 = (fcn_maf30_rtw - fcn_maf30_wtr) / (fcn_maf30_rtw + fcn_maf30_wtr) * 100
        lstm_diff1 = (lstm_maf30_rtw - lstm_maf30_wtr) / (lstm_maf30_rtw + lstm_maf30_wtr) * 100
        fcn_diff2 = (fcn_maf60_rtw - fcn_maf60_wtr) / (fcn_maf60_rtw + fcn_maf60_wtr) * 100
        lstm_diff2 = (lstm_maf60_rtw - lstm_maf60_wtr) / (lstm_maf60_rtw + lstm_maf60_wtr) * 100

    elif model_def == 'WF':
        fcn_WFdb2_rtw = np.array([895, 1369, 1626, 1743, 1825, 1892, 1957, 2000, 2044, 2092])
        fcn_WFdb2_wtr = np.array([0, 0, 0, 0, 0, 0, 0, 1, 2, 5])
        lstm_WFdb2_rtw = np.array([507, 650, 706, 824, 895, 924, 966, 1028, 1050, 1057])
        lstm_WFdb2_wtr = np.array([328, 299, 304, 274, 257, 250, 253, 260, 267, 254])
        fcn_WFhaar_rtw = np.array([986, 1505, 1799, 1926, 2016, 2078, 2135, 2181, 2199, 2223])
        fcn_WFhaar_wtr = np.array([0, 0, 0, 2, 2, 3, 5, 5, 5, 10])
        lstm_WFhaar_rtw = np.array([488, 559, 602, 679, 709, 738, 780, 803, 843, 848])
        lstm_WFhaar_wtr = np.array([357, 328, 331, 315, 307, 308, 309, 291, 310, 303])

        fcn_diff1 = (fcn_WFdb2_rtw - fcn_WFdb2_wtr) / (fcn_WFdb2_rtw + fcn_WFdb2_wtr) * 100
        lstm_diff1 = (lstm_WFdb2_rtw - lstm_WFdb2_wtr) / (lstm_WFdb2_rtw + lstm_WFdb2_wtr) * 100
        fcn_diff2 = (fcn_WFhaar_rtw - fcn_WFhaar_wtr) / (fcn_WFhaar_rtw + fcn_WFhaar_wtr) * 100
        lstm_diff2 = (lstm_WFhaar_rtw - lstm_WFhaar_wtr) / (lstm_WFhaar_rtw + lstm_WFhaar_wtr) * 100
    
    
    data = [fcn_diff1, fcn_diff2, lstm_diff1, lstm_diff2]


plot_data(epsilons, data, model_def, save_file)
