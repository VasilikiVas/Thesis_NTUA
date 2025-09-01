import os
import cv2

os.environ["CUDA_VISIBLE_DEVICES"]="2"
files = []
#os.mkdir('../../gpu-data2/vvas/chalearn/IsGeRefr')
os.mkdir('../../gpu-data2/vvas/chalearn/IsGeRefr/test')
for number in os.listdir('../../gpu-data2/vvas/chalearn/IsGeRe/test'):
  os.mkdir('../../gpu-data2/vvas/chalearn/IsGeRefr/test/'+number)
  for video in os.listdir('../../gpu-data2/vvas/chalearn/IsGeRe/test/'+number):
    video_name = video.split('.')[0]
    if video_name.split("_")[0] == "K":
      os.mkdir('../../gpu-data2/vvas/chalearn/IsGeRefr/test/'+number+'/'+video_name)
      vidcap = cv2.VideoCapture('../../gpu-data2/vvas/chalearn/IsGeRe/test/'+number+'/'+video)
      success,image = vidcap.read()
      count = 0
      while success:
         cv2.imwrite('../../gpu-data2/vvas/chalearn/IsGeRefr/test/'+number+'/'+video_name+'/frame%d.jpg' % count, image)
         success,image = vidcap.read()
         print('Read a new frame: ', success)
         count += 1
