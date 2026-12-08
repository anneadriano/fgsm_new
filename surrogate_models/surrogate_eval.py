import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

class FCNClassifier(nn.Module):
    def __init__(self, input_dim, bn_momentum):
        super(FCNClassifier, self).__init__()

        # parameters optimized with lc only
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=128, kernel_size=8, padding=3)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, padding=1)
        
        # Batch Normalization layers
        self.bn1 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-4)
        self.bn2 = nn.BatchNorm1d(num_features=256, momentum=bn_momentum, eps=1e-4)
        self.bn3 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-4)

        # Global Average Pooling layer
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        fcn_input = x.transpose(1, 2)# Transpose to (batch_size, input_dim/channels, sequence_length)

        x = F.relu(self.bn1(self.conv1(fcn_input)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.global_avg_pool(x)
        x = torch.flatten(x, start_dim=1)

        return x


class LSTMClassifier(nn.Module):
  def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, dropout_prob):
    super().__init__()
    self.hidden_dim = hidden_dim
    self.layer_dim = layer_dim
    self.rnn = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first=True, dropout=dropout_prob)
    self.dropout = nn.Dropout(dropout_prob)
    self.batch_norm = nn.BatchNorm1d(hidden_dim)
    

  def forward(self, x):
    h0, c0 = self.init_hidden(x)
    out, (hn, cn) = self.rnn(x, (h0, c0))
    out = self.batch_norm(out[:, -1, :])
    out = self.dropout(out)
    return out

  def init_hidden(self, x):
    h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim)
    c0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim)
    return [t.cuda() for t in (h0, c0)]

# --------------------------------------------
# CONFIGURATION
# --------------------------------------------

surrogate = 'lstm'       # fcn, lstm
attack_type = 'fgsm'     # fgsm, pgd
model_type = 'defended'  # undefended, defended
window_size = 'haar'     # 30, 60, haar, db2

# --------------------------------------------

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

base_path = Path('/home/anne/scripts/IEEE_revisions')
shared_root = base_path / 'fgsm_new'
attack_root = base_path / f'{attack_type}_new'

config = (
    'undefended' if model_type == 'undefended'
    else f'defended_{window_size}'
)

surrogate_dir = (
    shared_root / 'surrogate_models'
    / config / f'results_{surrogate}'
)

adv_dir = (
    attack_root / 'adv_sample_gen'
    / config / f'results_{surrogate}'
)

# Load trained surrogate
if surrogate == 'fcn':
    model = FCNClassifier(
        input_dim=1,
        bn_momentum=0.956
    ).to(device)

    batch_size = 256

elif surrogate == 'lstm':
    model = LSTMClassifier(
        input_dim=1,
        hidden_dim=64,
        layer_dim=2,
        output_dim=2,
        dropout_prob=0.152
    ).to(device)

    batch_size = 64

else:
    raise ValueError('Invalid surrogate type')

model.load_state_dict(
    torch.load(
        surrogate_dir / f'{surrogate}.pth',
        map_location=device
    )
)

# IMPORTANT: evaluation mode
model.eval()

# Load original test samples and target labels
X_clean = torch.load(
    surrogate_dir / f'X_test_{surrogate}.pt',
    map_location='cpu'
).float()

y_test = torch.load(
    surrogate_dir / f'y_test_{surrogate}.pt',
    map_location='cpu'
).long().reshape(-1)

assert len(X_clean) == len(y_test)
assert torch.isin(y_test, torch.tensor([0, 1])).all()


def evaluate(X, y):

    assert len(X) == len(y)

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )

    predictions = []

    with torch.no_grad():
        for x_batch, _ in loader:

            outputs = model(x_batch.to(device))

            preds = torch.argmax(outputs, dim=1)

            predictions.extend(preds.cpu().tolist())

    predictions = np.asarray(predictions)
    labels = y.cpu().numpy()

    accuracy = np.mean(predictions == labels) * 100

    invalid = ~np.isin(predictions, [0, 1])

    invalid_count = invalid.sum()
    invalid_pct = invalid.mean() * 100

    return accuracy, invalid_count, invalid_pct, predictions


print('\nCONFIGURATION')
print('Surrogate:', surrogate)
print('Attack:', attack_type)
print('Defense:', config)
print('Training mode:', model.training)

# Evaluate clean samples
clean_acc, invalid_count, invalid_pct, clean_preds = (
    evaluate(X_clean, y_test)
)

print('\nCLEAN RESULTS')
print(f'Surrogate fidelity: {clean_acc:.2f}%')
print(f'Invalid predictions: {invalid_count}')
print(f'Invalid percentage: {invalid_pct:.2f}%')

# Evaluate existing adversarial samples
epsilons = np.arange(11) / 100

accs = []

print('\nADVERSARIAL RESULTS')

for i, eps in enumerate(epsilons):

    adv_path = adv_dir / f'adv_samples{i}_{surrogate}.pt'

    X_adv = torch.load(
        adv_path,
        map_location='cpu'
    ).float()

    assert X_adv.shape == X_clean.shape

    if i == 0:
        assert torch.equal(X_adv, X_clean), \
            'Epsilon-zero samples do not match clean data'

    acc, invalid_count, invalid_pct, preds = (
        evaluate(X_adv, y_test)
    )

    if i == 0:
        assert np.array_equal(preds, clean_preds)

    accs.append(round(acc, 2))

    print(
        f'Epsilon: {eps:.2f} | '
        f'Accuracy: {acc:.2f}% | '
        f'Invalid predictions: {invalid_count} | '
        f'Invalid percentage: {invalid_pct:.2f}%'
    )

print('\nAccuracies for all epsilons:', accs)