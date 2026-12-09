'''
plots surrogate model accuracy against epsilon
'''
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_accs(epsilons, plot_data, plot_type, save_file):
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

    plt.title(f'FGSM Attack Performance on Surrogates ({plot_type} Models)')
    plt.xlabel("Perturbation Strength")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.yticks(np.arange(0, 101, 10))
    plt.xticks(epsilons, [f"{eps:.2f}" for eps in epsilons])
    plt.legend(loc='lower left')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_file, dpi=400)
    plt.close()

    return


epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

model_def = 'WF' # 'Undef', 'MAF', 'WF'

save_file = f'/home/anne/scripts/IEEE_revisions/fgsm_new/figures/surr_acc_plots/surrAccs_{model_def}.png'

if model_def == 'Undef':

    fcn_accs = np.array([94, 50, 25, 18, 15, 13, 12, 12, 13, 14, 16])
    lstm_accs = np.array([92, 63, 48, 43, 42, 41, 41, 41, 43, 46, 50])

    accs = [fcn_accs, lstm_accs]

elif model_def == 'MAF':

    fcn_accs_30 = np.array([87, 47, 25, 18, 15, 13, 13, 13, 13, 15, 18])
    fcn_accs_60 = np.array([85, 46, 24, 17, 14, 12, 11, 11, 12, 13, 15])
    lstm_accs_30 = np.array([89, 77, 67, 57, 49, 45, 42, 40, 39, 39, 39])
    lstm_accs_60 = np.array([94, 75, 62, 55, 51, 48, 47, 45, 44, 44, 44])

    accs = [fcn_accs_30, fcn_accs_60, lstm_accs_30, lstm_accs_60]

elif model_def == 'WF':

    # TODO: Insert db2 FCN results
    fcn_accs_db2 = np.array([0.9, 0.53, 0.32, 0.25, 0.22, 0.2, 0.19, 0.18, 0.18, 0.19, 0.2])*100
    fcn_accs_haar = np.array([66, 65, 65, 64, 63, 62, 62, 61, 60, 60, 59])
    lstm_accs_db2 = np.array([90, 59, 42, 35, 32, 31, 30, 30, 30, 32, 34])
    lstm_accs_haar = np.array([80, 78, 76, 74, 72, 69, 66, 63, 60, 58, 56])

    accs = [fcn_accs_db2, fcn_accs_haar, lstm_accs_db2, lstm_accs_haar]

plot_accs(epsilons, accs, model_def, save_file)