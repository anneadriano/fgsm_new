'''
Implements wavelet filtering as a defense method for LSTM-FCN
python defense_methods/LSTM-FCN_WF.py 2>&1 | tee defense_methods/results_db2/classif_results.log
'''

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from collections import Counter
import sys
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
import pywt

np.random.seed(42)
torch.manual_seed(42)

class LSTM_FCN(nn.Module):
    def __init__(self, 
                 input_dim, 
                 lstm_hidden_dim, 
                 num_lstm_layers, 
                 num_classes, 
                 lstm_dropout,
                 bn_momentum):
        
        super(LSTM_FCN, self).__init__()
        
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_lstm_layers = num_lstm_layers
        self.input_dim = input_dim
        # self.momentum = bn_momentum

        # LSTM part
        self.lstm = nn.LSTM(input_dim, lstm_hidden_dim, num_lstm_layers, 
                            batch_first=True, dropout=lstm_dropout if num_lstm_layers > 1 else 0)
        
        # Dropout after LSTM
        self.dropout_lstm_out = nn.Dropout(lstm_dropout)
        
        # Fully Convolutional Network part
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=128, kernel_size=8, padding=3)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, padding=1)
        
        # Batch Normalization layers
        self.bn1 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-3)
        self.bn2 = nn.BatchNorm1d(num_features=256, momentum=bn_momentum, eps=1e-3)
        self.bn3 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-3)
        
        # Global Average Pooling layer
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # CNN Dropout
        # self.dropout_cnn = nn.Dropout(cnn_dropout)
        
        self.fc = nn.Linear(lstm_hidden_dim + 128, num_classes)
        
    def forward(self, x):
        cnn_input = x.transpose(1, 2)# Transpose to (batch_size, input_dim/channels, sequence_length)
        lstm_input = x

        # FCN part
        x = F.relu(self.bn1(self.conv1(cnn_input)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.global_avg_pool(x)
        fcn_out = torch.flatten(x, 1)
        # fcn_out = self.dropout_cnn(x)  

        # LSTM part
        h0 = torch.zeros(self.num_lstm_layers, lstm_input.size(0), self.lstm_hidden_dim).to(lstm_input.device)
        c0 = torch.zeros(self.num_lstm_layers, lstm_input.size(0), self.lstm_hidden_dim).to(lstm_input.device)
        lstm_out, _ = self.lstm(lstm_input, (h0, c0))
        lstm_out = self.dropout_lstm_out(lstm_out[:, -1, :])  # Apply dropout to LSTM output
        
        # Concatenate LSTM and FCN outputs
        combined = torch.cat((lstm_out, fcn_out), dim=1)
        
        # Fully connected layer for classification
        out = self.fc(combined)
        
        return out

class CustomDataset(Dataset):
    def __init__(self, X, y):
        """
            X (Tensor): The input features of shape (samples, timesteps, features)
            y (Tensor): The labels or target values of shape (samples,)
        """
        self.X = X
        self.y = y

    def __len__(self):
        """
        Returns the total number of samples in the dataset
        """
        return len(self.X)

    def __getitem__(self, idx):
        """
        Returns a single sample and its corresponding label
        """
        return self.X[idx], self.y[idx]
    
def set_device():
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("GPU is available")
    else:
        device = torch.device("cpu")
        print("GPU is not available, using CPU instead")

    return device

class CustomReduceLROnPlateau:
    def __init__(self, optimizer, factor, patience, min_lr=1e-4, verbose=False):
        self.optimizer = optimizer
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.verbose = verbose
        self.best_loss = float('inf')
        self.num_bad_epochs = 0

    def step(self, current_loss):
        if current_loss < self.best_loss:
            self.best_loss = current_loss
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.num_bad_epochs > self.patience:
            self._reduce_lr()
            self.num_bad_epochs = 0

    def _reduce_lr(self):
        for param_group in self.optimizer.param_groups:
            new_lr = max(param_group['lr'] * self.factor, self.min_lr)
            if self.verbose and new_lr != param_group['lr']:
                print(f'Reducing learning rate from {param_group["lr"]:.6f} to {new_lr:.6f}')
            param_group['lr'] = new_lr

def save_plots(val_losses, train_losses, plot_location):
    plt.figure(figsize=(10, 6))

    # Plot training and validation losses
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='green')

    # Add labels and title
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss vs. Epoch')
    plt.legend()

    # Save the plot to a file (e.g., as a PNG)
    plt.savefig(plot_location + f'loss_plot.png')
    plt.close()

    return

def save_confMatrix(matrix, plot_location):
    # Create a seaborn heatmap for the confusion matrix
    # Normalize confusion matrix by dividing each row by its sum
    row_sums = matrix.sum(axis=1, keepdims=True)  # Sum of each row (per-class total)
    normalized_matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)  # Avoid division by zero

    # Create heatmap with normalized values
    plt.figure(figsize=(10, 7))  
    sns.heatmap(normalized_matrix, annot=True, fmt=".2f", cmap="Blues", xticklabels=["INACT", "ACT"], yticklabels=["INACT", "ACT"])

    # Add labels and title
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')

    # Save the heatmap
    plt.savefig(plot_location + 'confMatrix.png')
    plt.close()

    return

def bayes_thresh(coeffs, eps=1e-8):
    '''
    Calculates threshold for each subband using Bayesian approach
    '''
    thresholded_coeffs = []
    for j, detail in enumerate(coeffs[1:]):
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
    '''
    Applies wavelet filtering to each sample in a 3D PyTorch tensor [N, T, 1]
    '''
    N, T, C = tensor.shape
    assert C == 1, "Expected univariate time series (last dim = 1)"
    
    tensor_np = tensor.squeeze(-1).cpu().numpy()  # shape: [N, T]
    
    # Apply filtering to each sample
    filtered_np = np.array([wavelet_filter(sample, wavelet) for sample in tensor_np])
    
    # Convert back to torch and reshape to [N, T, 1]
    filtered_tensor = torch.from_numpy(filtered_np).float().unsqueeze(-1)
    
    return filtered_tensor

def plot_og_vs_filtered(raw_data, filtered_data, i, save_location):
    # Flatten the tensors to 1D arrays
    y1 = raw_data[i].squeeze(-1).detach().cpu().numpy()
    y2 = filtered_data[i].squeeze(-1).detach().cpu().numpy()

    # Time axis
    t = np.arange(len(y1)) * 0.1  # seconds

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(t[150:200], y1[150:200], label='Raw Light Curve')
    plt.plot(t[150:200], y2[150:200], label='Filtered Light Curve')
    plt.xlabel('Time (s)')
    plt.ylabel('Apparent Magnitude (Normalized)')
    plt.title(f'Raw vs. Wavelet Filtered Sample ({wavelet})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()  
    plt.savefig(save_location + f"sample_{i}_{wavelet}.png", dpi=400)
    plt.close()


attack_method = 'fgsm'
wavelet = 'haar' #db2 or haar

X_test_path = '/home/anne/scripts/IEEE_revisions/new_data/X_test.pt'
y_test_path = '/home/anne/scripts/IEEE_revisions/new_data/y_test_og.pt'
X_train_path = '/home/anne/scripts/IEEE_revisions/new_data/X_train.pt'
y_train_path = '/home/anne/scripts/IEEE_revisions/new_data/y_train.pt'

results_path = f'/home/anne/scripts/IEEE_revisions/{attack_method}_new/defense_methods/results_{wavelet}/'
best_path = f'/home/anne/scripts/IEEE_revisions/{attack_method}_new/defense_methods/results_{wavelet}/lstmfcn_wf.pth'
plot_location= f'/home/anne/scripts/IEEE_revisions/{attack_method}_new/defense_methods/results_{wavelet}/'
new_labels_path = f'/home/anne/scripts/IEEE_revisions/{attack_method}_new/defense_methods/results_{wavelet}/y_test_pred.pt'

os.makedirs(results_path, exist_ok=True)
device = set_device()

#load data
X = torch.load(X_train_path).float()
y = torch.load(y_train_path).long().reshape(-1)
X_test = torch.load(X_test_path).float()
y_test = torch.load(y_test_path).long().reshape(-1)

# Check feature/label alignment before filtering
for name, features, labels in [('train', X, y), ('test', X_test, y_test)]:
    if features.ndim != 2 or features.shape[1] != 1200:
        raise ValueError(f'{name}: expected [N, 1200], got {features.shape}')
    if len(features) != len(labels):
        raise ValueError(f'{name}: {len(features)} samples but {len(labels)} labels')
    if not torch.isin(labels, torch.tensor([0, 1], device=labels.device)).all():
        raise ValueError(f'{name}: expected binary labels 0 and 1')
    if not torch.isfinite(features).all():
        raise ValueError(f'{name}: non-finite input values')

# Reshape the data so that it is in the form [samples, timesteps, features], where features = 1
X_old = X.unsqueeze(2)
X_test_old = X_test.unsqueeze(2)

print(X_old.shape)
print(X_test_old.shape)

# Apply wavelet filtering (e.g., with Daubechies-2 or Haar)
print(f'Applying wavelet filtering with {wavelet} wavelet')
X = apply_wavelet_filtering(X_old, wavelet=wavelet) 
X_test = apply_wavelet_filtering(X_test_old, wavelet=wavelet)

print(f'Wavelet data shape: {X.shape}')


plot_og_vs_filtered(X_old, X, 0, plot_location) #plot original vs filtered data


# Split X into train and validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#plot
# plot_og_vs_filtered(X, filtered_ts, 0, plot_location, wavelet)

print(f'Train Data Shape: {X_train.shape}')
print(f'Val Data Shape: {X_val.shape}')
print(f'Test Data Shape: {X_test.shape}')

# Create Datasets
train_set = CustomDataset(X_train, y_train)
val_set = CustomDataset(X_val, y_val)
test_set = CustomDataset(X_test, y_test)

# --------------------------------------------
batch_size = 64  # Batch size
input_dim = 1  # Number of input features
hidden_dim = 32  # Number of hidden units
lstm_layers = 6  # Number of LSTM layers
output_dim = 2  # Number of classes
num_epochs = 1000
learning_rate = 0.0001
lstm_dropout = 0.1
bn_momentum = 0.6
# --------------------------------------------

# PRINT
print('*******************************')
print('Batch Size:', batch_size)
print('Input Dim:', input_dim)
print('Hidden Dim:', hidden_dim)
print('LSTM Layers:', lstm_layers)
print('Output Dim:', output_dim)
print('Num Epochs:', num_epochs)
print('Learning Rate:', learning_rate)
print('LSTM Dropout:', lstm_dropout)
print('Batch Norm Momentum:', bn_momentum)
print('*******************************')

start = time.time()

# Create DataLoaders
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

# Set up Model
patience, trials = 50, 0
best_acc = -1.0
best_loss = np.inf
model = LSTM_FCN(input_dim, 
                hidden_dim, 
                lstm_layers, 
                output_dim, 
                lstm_dropout,
                bn_momentum
                ).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = CustomReduceLROnPlateau(optimizer, factor=1/(2)**(1/3), patience=45, min_lr=1e-4, verbose=True)

print('*****\nTRAINING\n*****')

## Run Model
train_losses = []
val_losses = []
for epoch in range(1, num_epochs+1):
    model.train()
    running_loss = 0.0
    correct_train, total_train = 0, 0
    for i, (x_batch, y_batch) in enumerate(train_loader):
        batch = y_batch.size(0)
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(x_batch)
        # print(outputs.shape)
        # print(y_batch.shape)
        # sys.exit()
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x_batch.size(0)
        # print(loss.item())

        # Calculate training accuracy
        preds_train = torch.argmax(outputs, dim=1)
        total_train += batch
        correct_train += (preds_train == y_batch).sum().item()
    
    average_train_loss = running_loss / total_train
    train_acc = correct_train / total_train  # Calculate training accuracy

    model.eval()
    correct, total = 0, 0
    running_val_loss = 0.0

    with torch.no_grad():
        for x_val, y_val in val_loader:
            batch = y_val.size(0)
            x_val, y_val = [t.to(device) for t in (x_val, y_val)]
            out = model(x_val)
            val_loss = criterion(out, y_val)

            running_val_loss += val_loss.item() * y_val.size(0)  # Multiply by batch size
            # print(val_loss.item())
            preds = torch.argmax(out, dim=1)
            correct += (preds == y_val).sum().item()

            total += batch
    average_val_loss = running_val_loss / total
    val_acc = correct / total

    scheduler.step(average_val_loss)
    train_losses.append(average_train_loss)
    val_losses.append(average_val_loss)
    if epoch % 5 == 0:
        print(f'Epoch: {epoch:3d}. Train Loss: {average_train_loss:.4f}. Train Acc: {train_acc:2.2%}. Val Loss: {average_val_loss:.4f}. Val Acc: {val_acc:2.2%}')

    if val_acc > best_acc:
        trials = 0
        best_acc = val_acc
        best_acc_train = train_acc
        best_loss = average_val_loss
        torch.save(model.state_dict(), best_path)
        print(f'Epoch: {epoch:3d}. Train Loss: {average_train_loss:.4f}. Train Acc: {train_acc:2.2%}. Val Loss: {average_val_loss:.4f}. Val Acc: {val_acc:2.2%}')
        print(f'Epoch {epoch} best model saved by val accuracy; val loss: {best_loss:.4f}; and val acc: {best_acc:2.2%}')
    else:
        trials += 1
        if trials >= patience:
            print(f'Early stopping on epoch {epoch}')
            break
    
#Save loss plots
save_plots(val_losses, train_losses, plot_location)

#Record accuracies
# val_accs.append(best_acc)
# train_accs.append(best_acc_train)

model.load_state_dict(torch.load(best_path, map_location=device))
model.eval()

# Run model on test data
predictions = []
with torch.no_grad():
    for x_test, _ in test_loader:
        # batch = batch.permute(0, 2, 1)
        out = model(x_test.to(device))
        y_hat = torch.argmax(out, dim=1)
        predictions += y_hat.tolist()

predictions_tensor = torch.tensor(predictions, dtype=torch.int64) 
predictions_tensor = predictions_tensor.view(-1, 1)
torch.save(predictions_tensor, new_labels_path)

# Calculate accuracy
test_acc = accuracy_score(y_test, predictions)
# test_accs.append(test_acc)
print(f"Test Accuracy: {test_acc * 100:.2f}%")

# Calculate F1 score
f1 = f1_score(y_test, predictions, average='weighted')
print(f"F1 Score: {f1:.2f}")

# Calculate confusion matrix
conf_matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
print("Confusion Matrix:")
print(conf_matrix)
np.save(os.path.join(results_path, "confusion_matrix.npy"), conf_matrix)
save_confMatrix(conf_matrix, plot_location) #saves confusion matrix

# Get a classification report
class_report = classification_report(y_test, predictions, labels=[0, 1], target_names=["INACT", "ACT"], zero_division=0)
print("Classification Report:")
print(class_report)


end = time.time()
print(f"Training and evaluation time: {end - start:.2f} seconds")