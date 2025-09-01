import os
import tensorflow as tf
from os import path

#os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]="0"
config = tf.ConfigProto( device_count = {'GPU': 0})
config.gpu_options.allow_growth = True
session = tf.Session(config=config)

files = []
#os.mkdir('/gpu-data/vvas/THUMOS_fr_op')
#os.mkdir('/gpu-data/vvas/THUMOS_fr_op/train')
for video in os.listdir('/rmt7/vvas/THUMOS_fr/train'):
   if path.exists("/rmt7/vvas/THUMOS_14_two_stream_feature/val_appearance_conc/"+video.split("_json")[0]+".npy"):
     video_name = video.split('_')[2]
     if int(video_name)%2 != 0:
       os.mkdir('/gpu-data/vvas/THUMOS_fr_op/train/'+video)
       os.mkdir('/gpu-data/vvas/THUMOS_fr_op/train/'+video+'_json')
       imdir = '/gpu-data/vvas/THUMOS_fr/train/'+video
       outdir = '/gpu-data/vvas/THUMOS_fr_op/train/'+video
       jsondir = '/gpu-data/vvas/THUMOS_fr_op/train/'+video+'_json'
       os.chdir('/home/pkoutras/openpose')
       os.system("./build/examples/openpose/openpose.bin --image_dir "+imdir+" --render_pose 0 --display 0 --face --hand --write_json "+jsondir)
     os.chdir('/home/vvas')

