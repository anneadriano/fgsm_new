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

model_def = 'Undef' # 'Undef.', 'MAF', 'WF'
save_file = f'/home/anne/scripts/IEEE_revisions/fgsm_new/figures/surr_acc_plots/surrAccs_{model_def}.png'

if model_def == 'Undef':
    fcn_accs = np.array([75.07, 63.21, 48.06, 40.4, 37.3, 35.82, 34.9, 34.13, 34.22, 34.66, 35.55])
    lstm_accs = np.array([75.07, 69.09, 59.75, 53.03, 49.51, 47.23, 45.43, 44.78, 44.13, 44.93, 46.97])

    accs = [fcn_accs, lstm_accs]


else:
    if model_def == 'MAF':
        fcn_accs_30 = np.array([76.01, 71.31, 65.78, 61.25, 57.73, 56.7, 55.78, 55.49, 55.78, 56.64, 57.85])
        fcn_accs_60 = np.array([78.65, 75.18, 69.59, 65.22, 62.94, 60.96, 60.28, 60.31, 60.1, 61.02, 62.67])
        lstm_accs_30 = np.array([76.01, 72.97, 68.62, 63.41, 58.47, 55.87, 53.53, 51.97, 51.55, 50.93, 50.96])
        lstm_accs_60 = np.array([78.65, 75.18, 68.8, 64.3, 61.22, 58.44, 56.14, 54.75, 53.36, 52.29, 51.73])

        accs = [fcn_accs_30, fcn_accs_60, lstm_accs_30, lstm_accs_60]

    elif model_def == 'WF':
        fcn_accs_db2 = np.array([73.59, 66.58, 54.69, 47.74, 44.63, 42.98, 42.53, 42.47, 42.92, 43.39, 43.98])
        fcn_accs_haar = np.array([74.42, 74.12, 74.12, 74.36, 73.47, 72.88, 71.81, 71.49, 70.87, 70.48, 70.3])
        lstm_accs_db2 = np.array([73.59, 69.71, 61.7, 55.28, 51.2, 49.87, 48.65, 48.77, 49.13, 49.45, 49.96])
        lstm_accs_haar = np.array([74.42, 74.27, 73.38, 73.23, 72.94, 72.32, 71.34, 70.25, 69.57, 68.18, 67.55])

        accs = [fcn_accs_db2, fcn_accs_haar, lstm_accs_db2, lstm_accs_haar]

plot_accs(epsilons, accs, model_def, save_file)
        


