import os
import tensorflow as tf

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]="0"
config = tf.compat.v1.ConfigProto( device_count = {'GPU': 0})
config.gpu_options.allow_growth = True
session = tf.compat.v1.Session(config=config)

files = []

for number in os.listdir('../../gpu-data2/vvas/chalearn/IsGeRefr/test'):
        os.mkdir('../../gpu-data2/vvas/chalearn/IGR_fr_op/test/'+number)
        for video in os.listdir('../../gpu-data2/vvas/chalearn/IsGeRefr/test/'+number):
                video_name = video.split('.')[0]
                if video_name[0] == "M":
                        os.mkdir('../../gpu-data2/vvas/chalearn/IGR_fr_op/test/'+number+'/'+video_name)
                        os.mkdir('../../gpu-data2/vvas/chalearn/IGR_fr_op/test/'+number+'/'+video_name+'_json')
                        imdir = '~/../../gpu-data2/vvas/chalearn/IsGeRefr/test/'+number+'/'+video_name
                        outdir = '~/../../gpu-data2/vvas/chalearn/IGR_fr_op/test/'+number+'/'+video_name
                        jsondir = '~/../../gpu-data2/vvas/IGR_fr_op/train/'+number+'/'+video_name+'_json'
                        os.chdir('openpose')
                                os.system("./build/examples/openpose/openpose.bin --image_dir "+imdir+" --face --hand --write_images "+outdir+" --write_json "+jsondir+" --display 0")
                        os.chdir('../../vvas')

