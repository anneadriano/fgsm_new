'''
Plots adversarial samples against original samples
'''
import numpy as np
import pandas as pd
import torch
import sys
import time
import matplotlib.pyplot as plt
import seaborn as sns
import pywt
from torch.nn import functional as F


def bayes_thresh(coeffs, eps=1e-8):
    # Bayesian thresholding

    thresholded_coeffs = []
    for _ , detail in enumerate(coeffs[1:]):
        sigma = np.median(np.abs(detail)) / 0.6745
        std_detail = np.std(detail)

        if sigma < eps or std_detail < eps:
            threshold = 0.0
        else:
            threshold = sigma**2 / std_detail

        
        thresholded_detail = pywt.threshold(detail, threshold, mode='hard')
        thresholded_coeffs.append(thresholded_detail)
    return [coeffs[0]] + thresholded_coeffs

def wavelet_filter(x, wavelet='haar'):
    T = len(x)
    level = int(np.floor(0.5 * np.log2(T)))
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level)
    coeffs_thresh = bayes_thresh(coeffs)
    x_filtered = pywt.waverec(coeffs_thresh, wavelet=wavelet)
    return x_filtered[:T]

def apply_wavelet_filtering(tensor, wavelet):
    #Applies wavelet filtering to each sample in a 3D PyTorch tensor [N, T, 1]
    
    N, T, C = tensor.shape
    assert C == 1, "Expected univariate time series (last dim = 1)"
    
    tensor_np = tensor.squeeze(-1).cpu().numpy()  # shape: [N, T]
    
    # Apply filtering to each sample
    filtered_np = np.array([wavelet_filter(sample, wavelet) for sample in tensor_np])
    
    # Convert back to torch and reshape to [N, T, 1]
    filtered_tensor = torch.from_numpy(filtered_np).float().unsqueeze(-1)
    
    return filtered_tensor

def plot_og_vs_filtered(raw_data, filtered_data,  i, wavelet, save_location):
    # Flatten the tensors to 1D arrays
    y1 = raw_data.squeeze().numpy()
    y2 = filtered_data.squeeze().numpy()

    # Time axis
    t = np.arange(0, 1200) * 0.1  # seconds

    if wavelet == 'haar':
        name = 'Haar'
    elif wavelet == 'db2':
        name = 'Db-2'

    # Plot
    plt.figure(figsize=(7, 5))
    plt.plot(t[150:200], y1[150:200], color='green', label='Raw Light Curve')
    plt.plot(t[150:200], y2[150:200], color='orange', label='Filtered Light Curve')
    plt.xlabel('Time (s)')
    plt.ylabel('Apparent Magnitude (Normalized)')
    plt.title(f'Raw vs. Wavelet Filtered Sample ({name})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()  
    plt.savefig(save_location + f"sample_{i}_{wavelet}.png", dpi=400)

def plot_attacked_vs_filtered(raw_data, filtered_data,  i, wavelet, save_location):
    # Flatten the tensors to 1D arrays
    y1 = raw_data.squeeze().numpy()
    y2 = filtered_data.squeeze().numpy()

    if wavelet == 'haar':
        name = 'Haar'
    elif wavelet == 'db2':
        name = 'Db-2'

    # Time axis
    t = np.arange(0, 1200) * 0.1  # seconds

    # Plot
    plt.figure(figsize=(7, 5))
    plt.plot(t[150:200], y1[150:200], color='red', label='Attacked Light Curve')
    plt.plot(t[150:200], y2[150:200], color='orange', linestyle='--',label='Filtered Light Curve')
    plt.xlabel('Time (s)')
    plt.ylabel('Apparent Magnitude (Normalized)')
    plt.title(f'FGSM-FCN-Attacked vs. Wavelet Filtered Sample ({name})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()  
    plt.savefig(save_location + f"sample_{i}_{wavelet}_attackOnly.png", dpi=400)

def moving_average_filter(data, window_size):
    """
    Applies moving average filtering to the input data tensor of shape [samples, 1200, 1]
    """
    # Make sure data is of shape [batch, channels, time] for conv1d
    x = data.permute(0, 2, 1)  # [samples, 1, 1200]

    # Define averaging kernel
    kernel = torch.ones(1, 1, window_size, device=x.device) / window_size

    # Apply convolution (no padding => valid window)
    filtered = F.conv1d(x, kernel)

    print(f'Original shape: {x.shape}. Filtered shape: {filtered.shape}')
    
    return filtered.permute(0, 2, 1)  # [samples, 1171, 1]

def plot_maf_signal(raw_data, filtered_data, window_size, i, save_location):
    # Flatten tensors to 1D arrays
    y_raw = raw_data.squeeze().numpy()
    y_filtered = filtered_data.squeeze().numpy()

    # Compute shift amount (half window size)
    shift = window_size // 2

    # Adjust indices to align filtered data correctly with raw data
    start_idx = 150
    end_idx = 200

    # Corresponding indices for filtered data
    filtered_start = start_idx - shift
    filtered_end = end_idx - shift

    # Time axis
    t = np.arange(len(y_raw)) * 0.1  # seconds

    # Adjusted time axis for filtered data
    t_filtered = t[start_idx:end_idx]

    # Plot
    plt.figure(figsize=(7, 5))
    plt.plot(t[start_idx:end_idx], y_raw[start_idx:end_idx], color='green', label='Raw Light Curve')
    plt.plot(t_filtered, y_filtered[filtered_start:filtered_end], color='orange', label=f'Filtered Light Curve')

    plt.xlabel('Time (s)')
    plt.ylabel('Apparent Magnitude (Normalized)')
    plt.title(f'Moving Average Filtered Sample\n(window_size={window_size})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(f"{save_location}sample_{i}_window{window_size}.png", dpi=400)
    plt.close()

def plot_maf_multiple(raw_data, filtered_data1, attacked_data, filtered_data2,window_size, i, save_location):
    # Flatten tensors to 1D arrays
    y_raw = raw_data.squeeze().numpy()
    y_filtered1 = filtered_data1.squeeze().numpy()
    y_attacked = attacked_data.squeeze().numpy()
    y_filtered2 = filtered_data2.squeeze().numpy()

    # Compute shift amount (half window size)
    shift = window_size // 2

    # Adjust indices to align filtered data correctly with raw data
    start_idx = 150
    end_idx = 200

    # Corresponding indices for filtered data
    filtered_start = start_idx - shift
    filtered_end = end_idx - shift

    # Time axis
    t = np.arange(len(y_raw)) * 0.1  # seconds

    # Adjusted time axis for filtered data
    t_filtered = t[start_idx:end_idx]

    # Plot
    plt.figure(figsize=(7, 5))
    #Raw
    plt.plot(t[start_idx:end_idx], y_raw[start_idx:end_idx], color='green', label='Raw Light Curve')
    plt.plot(t_filtered, y_filtered1[filtered_start:filtered_end], color='orange', label=f'Filtered Light Curve')
    #Attacked
    plt.plot(t[start_idx:end_idx], y_attacked[start_idx:end_idx], color='red', linestyle='--', label='Attacked Light Curve')
    plt.plot(t_filtered, y_filtered2[filtered_start:filtered_end], color='orange', linestyle='--', label=f'Filtered Attacked Light Curve')
    plt.xlabel('Time (s)')
    plt.ylabel('Apparent Magnitude (Normalized)')
    plt.title(f'Raw and FGSM-FCN-Attacked Samples with MAF\n(window_size={window_size})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(f"{save_location}sample_{i}_window{window_size}_attack.png", dpi=400)
    plt.close()

def plot_wf_multiple(raw_data, filtered_data1, attacked_data, filtered_data2,wavelet, i, save_location):
    # Flatten tensors to 1D arrays
    y_raw = raw_data.squeeze().numpy()
    y_filtered1 = filtered_data1.squeeze().numpy()
    y_attacked = attacked_data.squeeze().numpy()
    y_filtered2 = filtered_data2.squeeze().numpy()

    if wavelet == 'haar':
        name = 'Haar'
    elif wavelet == 'db2':
        name = 'Db-2'

    # Adjust indices to align filtered data correctly with raw data
    start_idx = 150
    end_idx = 200

    # Time axis
    t = np.arange(len(y_raw)) * 0.1  # seconds

    # Plot
    plt.figure(figsize=(7, 5))
    #Raw
    plt.plot(t[start_idx:end_idx], y_raw[start_idx:end_idx], color='green', label='Raw Light Curve')
    plt.plot(t[start_idx:end_idx], y_filtered1[start_idx:end_idx], color='orange', label=f'Filtered Light Curve')
    #Attacked
    plt.plot(t[start_idx:end_idx], y_attacked[start_idx:end_idx], color='red', linestyle='--', label='Attacked Light Curve')
    plt.plot(t[start_idx:end_idx], y_filtered2[start_idx:end_idx], color='orange', linestyle='--', label=f'Filtered Attacked Light Curve')
    plt.xlabel('Time (s)')
    plt.ylabel('Apparent Magnitude (Normalized)')
    plt.title(f'Raw and FGSM-FCN-Attacked Samples with WF\n({name})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(f"{save_location}sample_{i}_{wavelet}_attack.png", dpi=400)
    plt.close()


X_test_path = '/home/anne/scripts/fgsm/data/X_test.pt'
y_test_path = '/home/anne/scripts/fgsm/data/y_test_og.pt'
X_train_path = '/home/anne/scripts/fgsm/data/X_train.pt'
y_train_path = '/home/anne/scripts/fgsm/data/y_train.pt'

wavelet = 'haar' #db2 or haar
window_size = 'haar'
model = 'fcn'
idx = 12


plot_location = f'/home/anne/scripts/fgsm/adv_sample_gen/plots/defended_{window_size}/'
sample_loc = f'/home/anne/scripts/fgsm/adv_sample_gen/defended_{window_size}/results_{model}/'


plot_location= f'/home/anne/scripts/fgsm/defense_methods/results_{wavelet}/'

raw = torch.load(sample_loc + f'adv_samples0_{model}.pt').detach().numpy()[idx]
raw = torch.from_numpy(raw).unsqueeze(0)  # Add batch dimension
print('Raw sample shape: ', raw.shape)

attacked = torch.load(sample_loc + f'adv_samples3_{model}.pt').detach().numpy()[idx] # Perturbation strength of 0.3
attacked = torch.from_numpy(attacked).unsqueeze(0)  # Add batch dimension
print('Attacked sample shape: ', attacked.shape)


# Apply wavelet filtering (e.g., with Daubechies-2 or Haar)
print(f'Applying wavelet filtering with {wavelet} wavelet')
filtered1 = apply_wavelet_filtering(raw, wavelet=wavelet) 
filtered2 = apply_wavelet_filtering(attacked, wavelet=wavelet)
# plot_og_vs_filtered(raw, filtered1, idx, wavelet, plot_location) #plot original vs filtered data
plot_attacked_vs_filtered(attacked, filtered2, idx, wavelet, plot_location)  # Plot attacked vs filtered data
# plot_wf_multiple(raw, filtered1, attacked, filtered2, wavelet, idx, plot_location)  # Plot original vs filtered data

'''
# Apply moving average filtering
print(f'Applying moving average filtering with window size {window_size}')
filtered1 = moving_average_filter(raw, window_size)
filtered2 = moving_average_filter(attacked, window_size)

plot_maf_signal(raw, filtered1, window_size, idx, plot_location)  # Plot original vs filtered data
plot_maf_multiple(raw, filtered1, attacked, filtered2, window_size, idx, plot_location)  # Plot original vs filtered data
'''


