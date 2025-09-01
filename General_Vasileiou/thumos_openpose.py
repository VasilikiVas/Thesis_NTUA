import os

os.environ["CUDA_VISIBLE_DEVICES"]="0"

files = []
os.mkdir('/rmt7/vvas/THUMOS_fr_op')
os.mkdir('/rmt7/vvas/THUMOS_fr_op/train')
for video in os.listdir('/rmt7/vvas/THUMOS_fr/train'):
   video_name = video.split('_')[2]
   if int(video_name)%2 == 0:
     os.mkdir('/rmt7/vvas/THUMOS_fr_op/train/'+video)
     os.mkdir('/rmt7/vvas/THUMOS_fr_op/train/'+video+'_json')
     imdir = '/rmt7/vvas/THUMOS_fr/train/'+video
     outdir = '/rmt7/vvas/THUMOS_fr_op/train/'+video
     jsondir = '/rmt7/vvas/THUMOS_fr_op/train/'+video+'_json'
     os.chdir('/home/nick/code/openpose')
     os.system("./build/examples/openpose/openpose.bin --image_dir "+imdir+" --face --hand --write_images "+outdir+" --write_json "+jsondir)
   os.chdir('/home/vvas')
