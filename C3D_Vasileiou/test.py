import timeit
from datetime import datetime
import socket
import os
import glob
from tqdm import tqdm

import torch
from tensorboardX import SummaryWriter
from torch import nn, optim
from torch.utils.data import DataLoader
from torch.autograd import Variable

from dataset import VideoDataset
import C3D_model

# Use GPU if available else revert to CPU
torch.backends.cudnn.enabled =False
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
print("Device being used:", device)

nEpochs = 80  # Number of epochs for training
resume_epoch = 0  # Default is 0, change if want to resume
useTest = True # See evolution of the test set when training
nTestInterval = 8 # Run on test set every nTestInterval epochs
snapshot = 16 # Store a model every snapshot epochs
lr = 1e-3 # Learning rate

dataset = 'chalearn' # Options: hmdb51 or ucf101

if dataset == 'chalearn':
    num_classes=249
elif dataset == 'ucf101':
    num_classes = 101
else:
    print('We only implemented hmdb and ucf datasets.')
    raise NotImplementedError

modelName = 'C3D' # Options: C3D or R2Plus1D or R3D
saveName = modelName + '-' + dataset

def train_model(dataset=dataset, num_classes=num_classes, save_epoch=snapshot, useTest=useTest, test_interval=nTestInterval):

    model = C3D_model.C3D(num_classes=num_classes)
    checkpoint = torch.load('/rmt7/vvas/check_c3d/run/run_0/models/C3D-chalearn_epoch-19.pth.tar', map_location=lambda storage, loc: storage)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    test_dataloader  = DataLoader(VideoDataset(dataset=dataset, split='test', clip_len=16), batch_size=20, num_workers=4)
    test_size = len(test_dataloader.dataset)
    start_time = timeit.default_timer()

    running_loss = 0.0
    running_corrects = 0.0

    for inputs, labels in tqdm(test_dataloader):
      inputs = inputs.to(device)
      labels = labels.to(device)

      with torch.no_grad():
        outputs = model(inputs)
      probs = nn.Softmax(dim=1)(outputs)
      preds = torch.max(probs, 1)[1]
      loss = criterion(outputs, labels)

      running_loss += loss.item() * inputs.size(0)
      running_corrects += torch.sum(preds == labels.data)

    epoch_loss = running_loss / test_size
    epoch_acc = running_corrects.double() / test_size

    print("[test] Loss: {} Acc: {}".format(epoch_loss, epoch_acc))
    stop_time = timeit.default_timer()
    print("Execution time: " + str(stop_time - start_time) + "\n")


if __name__ == "__main__":
    train_model()
