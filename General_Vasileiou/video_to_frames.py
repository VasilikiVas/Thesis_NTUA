import os
import cv2

os.environ["CUDA_VISIBLE_DEVICES"]="2"
files = []
os.mkdir('/gpu-data/vvas/THUMOS_fr_val')
os.mkdir('/gpu-data/vvas/THUMOS_fr_val/val')
for video in os.listdir('/rmt7/vvas/TH14_test_set_mp4'):
   video_name = video.split('.')[0]
   os.mkdir('/gpu-data/vvas/THUMOS_fr_val/val/'+video_name)
   vidcap = cv2.VideoCapture('/rmt7/vvas/TH14_test_set_mp4/'+video)
   success,image = vidcap.read()
   count = 0
   while success:
     cv2.imwrite('/gpu-data/vvas/THUMOS_fr_val/val/'+video_name+'/frame%d.jpg' % count, image)
     success,image = vidcap.read()
     print('Read a new frame: ', success)
     count += 1

