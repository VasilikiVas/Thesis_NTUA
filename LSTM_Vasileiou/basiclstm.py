from numpy import array
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import SubsetRandomSampler, DataLoader
import os
import json
import copy
import torch
import numpy as np
import pandas as pd
#import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import tensorflow as tf
import pdb

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]="1"
config = tf.compat.v1.ConfigProto( device_count = {'GPU': 1})
config.gpu_options.allow_growth = True
session = tf.compat.v1.Session(config=config)

def torch_train_val_split(
        dataset, batch_train, batch_eval,
        val_size=.2, shuffle=True, seed=None):
    # Creating data indices for training and validation splits:
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    val_split = int(np.floor(val_size * dataset_size))
    if shuffle:
        np.random.seed(seed)
        np.random.shuffle(indices)
    train_indices = indices[val_split:]
    val_indices = indices[:val_split]

    # Creating PT data samplers and loaders:
    train_sampler = SubsetRandomSampler(train_indices)
    val_sampler = SubsetRandomSampler(val_indices)

    train_loader = DataLoader(dataset,
                              batch_size=batch_train,
                              sampler=train_sampler)
    val_loader = DataLoader(dataset,
                            batch_size=batch_eval,
                            sampler=val_sampler)
    return train_loader, val_loader

#create dictionary of labels
d = {}
with open("../../gpu-data2/vvas/chalearn/IGR_fr_op/train1_list.txt") as f:
    for line in f:
        (key, _, val) = line.split()
        d[key] = val
d1 = {}
with open("../../gpu-data2/vvas/chalearn/IGR_fr_op/test1_list.txt") as f:
    for line in f:
        (key, _, val) = line.split()
        d1[key] = val

class LabelTransformer(LabelEncoder):
    def inverse(self, y):
        try:
            return super(LabelTransformer, self).inverse_transform(y)
        except:
            return super(LabelTransformer, self).inverse_transform([y])

    def transform(self, y):
        try:
            return super(LabelTransformer, self).transform(y)
        except:
            return super(LabelTransformer, self).transform([y])

class PaddingTransform(object):
    def __init__(self, max_length, padding_value=0):
        self.max_length = max_length
        self.padding_value = padding_value

    def __call__(self, s):
        if len(s) == self.max_length:
            return s

        if len(s) > self.max_length:
            return s[:self.max_length]

        if len(s) < self.max_length:
            s1 = copy.deepcopy(s)
            pad = np.zeros((self.max_length - s.shape[0], s.shape[1]), dtype=np.float32)
            s1 = np.vstack((s1, pad))
            return s1

class PoseDataset(Dataset):
    def __init__(self, path, train=True, max_length=-1):
        t = 'train1' if train else 'test1'
        p = os.path.join(path, t)
        self.index = os.path.join(path, "{}_list.txt".format(t))
        self.video_data, self.video_label = self.get_videos_labels(path)
        self.new_video_data = self.get_new_data()
        self.new_video_data_dim = self.new_video_data[0].shape[1]
        self.lengths = [len(i) for i in self.new_video_data]
        self.max_length = max(self.lengths) if max_length <= 0 else max_length
        self.zero_pad_and_stack = PaddingTransform(self.max_length)
        self.label_transformer = LabelTransformer()
        if isinstance(self.video_label, (list, tuple)):
            self.video_label = np.array(self.label_transformer.fit_transform(self.video_label)).astype('int64')
    
    def get_videos_labels(self, path):
        video_data = []
        video_label = []
        for file in sorted(os.listdir(path)):
            #print(file)
            for video in sorted(os.listdir(path+'/'+file)):
                if len(video) > 8:
                    #os.mkdir('train_set/'+file+ ' output')
                    video_kp = []
                    for frame_json in range(len(os.listdir(path+'/'+file+'/'+video))):
                        filename = 'frame'+str(frame_json)+'_keypoints.json'
                        with open(path+'/'+file+'/'+video+'/'+filename) as json_file:
                            data = json.load(json_file)
                            if(data['people'] != []):
                                pose = data['people'][0]['pose_keypoints_2d']   
                                face = data['people'][0]['face_keypoints_2d']
                                hand_left = data['people'][0]['hand_left_keypoints_2d']
                                hand_right = data['people'][0]['hand_right_keypoints_2d']
                                frame_kp = []
                                for i in range(len(pose)):
                                    if (i-2)%3 != 0:
                                        frame_kp.append(pose[i])
                                for i in range(len(hand_left)):
                                    if (i-2)%3 != 0:
                                        frame_kp.append(hand_left[i])
                                for i in range(len(hand_right)):
                                    if (i-2)%3 != 0:
                                        frame_kp.append(hand_right[i])
                                #import pdb; pdb.set_trace()
                                #array of each frame (1 x #keypoints) --> 50 when you use only pose
                                frames_ar = array(frame_kp)
                                #keypoints = pose_kp + face_kp + hl_kp + hr_kp
                                video_kp.append(frames_ar)
                    #array of each video (#frames x #keypoints) --> (.., 50) when you use only pose          
                    video_ar = array(video_kp)
                    #list of arrays (#number of videos x len(current_video))
                    video_data.append(video_ar)
                    if path == "../../gpu-data2/vvas/chalearn/IGR_fr_op/train1":
                       directory = 'train/'+file+'/'+video
                       directory = directory.split('_json')[0]
                       video_label.append(d[directory+'.avi'])
                    else: 
                       directory = 'test/'+file+'/'+video
                       directory = directory.split('_json')[0]
                       video_label.append(d1[directory+'.avi'])

        return video_data, video_label
    
    def get_new_data(self):
        #Keep a copy of old data
        new_video_data = copy.deepcopy(self.video_data)

        #Useless keypoints set to zero
        useless = [20, 21, 22, 23, 26, 27, 28, 29, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]

        #Calculate the mean value of shoulder to predict spine_base
        #coordinates when the are not calculated (zero values)
        summ = 0
        length = 0
        for i in range(len(self.video_data)):
            for j in range(len(self.video_data[i])):
                summ = self.video_data[i][j][3] + summ
                length = length + 1
        
        #spine_base is our new coordinate system base      
        for i in range(len(self.video_data)):
            for j in range(len(self.video_data[i])):
                spine_base_x = self.video_data[i][j][16]
                spine_base_y = self.video_data[i][j][17]
                if spine_base_x == 0.0:
                    spine_base_x = self.video_data[i][j][2]
                    spine_base_y = self.video_data[i][j][3] + summ/length
                for k in range(len(self.video_data[i][j])):
                    if self.video_data[i][j][k] != 0:
                        if k % 2 == 0: new_video_data[i][j][k] = self.video_data[i][j][k] - spine_base_x
                        else: new_video_data[i][j][k] = spine_base_y - self.video_data[i][j][k]
                    if k in useless:
                        new_video_data[i][j][k] = 0

        #Calculate mean_spane to normilize the distance of the camera                 
        summ = 0
        length = 0
        for i in range(len(self.video_data)):
            for j in range(len(self.video_data[i])):
                summ = new_video_data[i][j][3] + summ
                length = length + 1
        mean_spine = summ/length
     
        for i in range(len(self.video_data)):
            for j in range(len(self.video_data[i])):
                if abs(new_video_data[i][j][3] - mean_spine) >= 3:
                    for k in range(len(self.video_data[i][j])):
                        if new_video_data[i][j][3] != 0:
                            new_video_data[i][j][k] = (mean_spine/new_video_data[i][j][3])*new_video_data[i][j][k]
        return new_video_data

    def __getitem__(self, item):
        l = min(self.lengths[item], self.max_length)
        return self.zero_pad_and_stack(self.new_video_data[item]), self.video_label[item], l

    def __len__(self):
        return len(self.video_label)

data = PoseDataset('../../gpu-data2/vvas/chalearn/IGR_fr_op/train1', train=True, max_length=-1)

class BasicLSTM(nn.Module):
    
    def __init__(self, input_dim, rnn_size, output_dim, num_layers, bidirectional=False):
        super(BasicLSTM, self).__init__()
        self.bidirectional = bidirectional
        self.feature_size = rnn_size * 2 if self.bidirectional else rnn_size
        self.lstm=nn.LSTM(input_dim, rnn_size, num_layers, bidirectional=self.bidirectional, batch_first = True)
        self.lin = nn.Linear (self.feature_size, output_dim)
        self.layers = num_layers
        # hidden marks the number of nodes in each LSTM's hidden layer.
        self.hidden = rnn_size

    def forward(self, x, lengths):
        lstm_out, _ = self.lstm(x) #lstm output
        last_outputs = self.lin(self.last_timestep(lstm_out, lengths,self.bidirectional))
        return last_outputs

    def last_timestep(self, outputs, lengths, bidirectional=False):
        if bidirectional:
            forward, backward = self.split_directions(outputs)
            last_forward = self.last_by_index(forward, lengths)
            last_backward = backward[:, 0, :]
            return torch.cat((last_forward, last_backward), dim=-1)

        else:
            return self.last_by_index(outputs, lengths)

    @staticmethod
    def split_directions(outputs):
        direction_size = int(outputs.size(-1) / 2)
        forward = outputs[:, :, :direction_size]
        backward = outputs[:, :, direction_size:]
        return forward, backward

    @staticmethod
    def last_by_index(outputs, lengths):
        # Index of the last output for each sequence.
        idx = (lengths-1).view(-1, 1).expand(outputs.size(0),
                                               outputs.size(2)).unsqueeze(1).long()
        return outputs.gather(1,idx).squeeze()

train_loader, val_loader = torch_train_val_split(data, 256, 128, val_size=.1)
EMBEDDING_DIM = 134
HIDDEN_DIM = 249
model = BasicLSTM(EMBEDDING_DIM, 180, HIDDEN_DIM, 1, bidirectional = True).double()

def train_def(model, train_loader, val_loader):
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    t_ls=[]
    v_ls=[]
    old_loss=1000
    old_mod=model
    stopped=False
    for epoch in range(2):  
        loss_ep = 0
        model.train()
        for x, y, l in train_loader:
            x=x.to(device)
            y=y.to(device)
            l=l.to(device)
            model.zero_grad()

            # Step 3. Run our forward pass.
            tag_scores = model(x,l)

            loss = loss_function(tag_scores, y)

            loss_ep+=loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print("Training data loss", loss_ep)
        t_ls.append(loss_ep)
   
        with torch.no_grad():
            loss_ep=0
            for x, y, l in val_loader:
                x=x.to(device)
                y=y.to(device)
                l=l.to(device)
                model.eval()
                tag_scores = model(x,l)

                loss = loss_function(tag_scores, y)
                loss_ep+=loss
            if epoch%1==0:
                print("epoch: ", epoch)
                print("Validation data loss", loss_ep)
            v_ls.append(loss_ep)
            '''if (loss_ep>old_loss+0.1):
                stopped=True
                print("Training stopped due to early stopping")
                print("epoch: ", epoch)
                model = old_mod   #creating checkpoint
                break
        
        old_loss = loss_ep
        old_mod = model
    if stopped: model=old_mod'''

train_def(model, train_loader, val_loader)

test_loader = PoseDataset('../../gpu-data2/vvas/chalearn/IGR_fr_op/test1', train=False, max_length=-1)

def test_results(model, test_loader):
    test_dataloader = DataLoader(test_loader, batch_size=len(test_loader.video_label))
    #print(len(test_dataloader.dataset))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    with torch.no_grad():
        for x, y, l in test_dataloader:
            x=x.to(device)
            #y=y.to(device)
            l=l.to(device)
            tag_scores = model(x,l)
            #print(type(F.softmax (tag_scores, dim = -1)))
            #print("lalalalalala", F.softmax (tag_scores, dim = -1))
            preds = F.softmax (tag_scores, dim = -1).argmax (dim = -1)
            print(type(preds))
    return preds

from sklearn.metrics import classification_report
print("Accuracy is:")
preds = test_results(model, test_loader)
summ = 0
for i in range(len(preds)):
   print(preds.cpu().numpy()[i], test_loader.video_label[i])
   if preds.cpu().numpy()[i] == test_loader.video_label[i]:
      summ = summ+1
#print(summ)
print(summ*1.0/len(preds))
#print(sum([1 if preds.cpu().numpy()[i]==test_loader.video_label[i] else 0 for i in range(len(test_loader.video_label))]) / len (test_loader.video_label))
print(classification_report(test_loader.video_label, preds.cpu()))
