'''
Input index (idx) and outputs whether the sample is a debris or satellite
'''

import torch
import numpy as np


model = 'lstm'
model_type = 'undefended'


idx = 12
true_labels = '/home/anne/scripts/fgsm/surrogate_models/y_test_true.pt'
lstmfcn_labels = f'/home/anne/scripts/fgsm/surrogate_models/{model_type}/results_{model}/y_test_{model}.pt' 
surrogate_predictions = f'/home/anne/scripts/fgsm/surrogate_models/{model_type}/results_{model}/{model}_predictions.pt'
epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
# labels_idx = range(0, len(epsilons))

ground_truth = torch.load(true_labels)
black_box_label = torch.load(lstmfcn_labels)
s = torch.load(surrogate_predictions)

if ground_truth[idx] == 0:
    print("Ground Truth: Debris")
else:
    print("Ground Truth: Satellite")

if black_box_label[idx] == 0:
    print("Black Box: Debris")
else:
    print("Black Box: Satellite")

if s[idx] == 0:
    print("Surrogate Model: Debris")
else:
    print("Surrogate Model: Satellite")


# Get information on which epsilons misclassify the FGSM sample at this index

# for i, eps in enumerate(epsilons):
