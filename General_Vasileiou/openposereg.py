import os
import json
import copy
import numpy as np
from numpy import array

video_data = []
for video in sorted(os.listdir("/gpu-data/vvas/THUMOS_fr_op/val")):
  video_kp = []
  for frame_json in range(len(os.listdir('/gpu-data/vvas/THUMOS_fr_op/val/'+video))):
    filename = 'frame'+str(frame_json+1)+'_keypoints.json'
    #print(filename)
    with open('/gpu-data/vvas/THUMOS_fr_op/val/'+video+'/'+filename) as json_file:
      data = json.load(json_file)
      if (data['people'] != []):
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
      else:
        frames_ar = np.zeros((134))
        video_kp.append(frames_ar) 
  video_ar = array(video_kp)
  video_data.append(video_ar)


new_video_data = copy.deepcopy(video_data)
#Useless keypoints set to zero
useless = [20, 21, 22, 23, 26, 27, 28, 29, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]
#Calculate the mean value of shoulder to predict spine_base
#coordinates when the are not calculated (zero values)
summ = 0
length = 0
for i in range(len(video_data)):
    for j in range(len(video_data[i])):
        summ = video_data[i][j][3] + summ
        length = length + 1
#spine_base is our new coordinate system base      
for i in range(len(video_data)):
    for j in range(len(video_data[i])):
        spine_base_x = video_data[i][j][16]
        spine_base_y = video_data[i][j][17]
        if spine_base_x == 0.0:
            spine_base_x = video_data[i][j][2]
            spine_base_y = video_data[i][j][3] + summ/length
        for k in range(len(video_data[i][j])):
            if video_data[i][j][k] != 0:
                if k % 2 == 0: new_video_data[i][j][k] = video_data[i][j][k] - spine_base_x
                else: new_video_data[i][j][k] = spine_base_y - video_data[i][j][k]
            if k in useless:
                new_video_data[i][j][k] = 0

#Calculate mean_spane to normilize the distance of the camera                 
summ = 0
length = 0
for i in range(len(video_data)):
    for j in range(len(video_data[i])):
        summ = new_video_data[i][j][3] + summ
        length = length + 1
mean_spine = summ/length

for i in range(len(video_data)):
    for j in range(len(video_data[i])):
        if abs(new_video_data[i][j][3] - mean_spine) >= 3:
            for k in range(len(video_data[i][j])):
                if new_video_data[i][j][3] != 0:
                    new_video_data[i][j][k] = (mean_spine/new_video_data[i][j][3])*new_video_data[i][j][k]

pl = 0
for file in sorted(os.listdir("/gpu-data/vvas/THUMOS_fr_op/val")):
  name = file.split("_json")[0]+".npy"
  np.save("/rmt7/vvas/THUMOS_openpose/val/"+name,new_video_data[pl])
  pl = pl+1
