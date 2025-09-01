import os
from shutil import copy

for i in range(250):
  if i != 0:
    os.makedirs("../../../gpu-data/vvas/data/"+str(i))

d = {}
with open("../../../gpu-data/vvas/chalearn/IsGeRe/train_list.txt") as f:
    for line in f:
        (key, _, val) = line.split()
        d[key] = val

with open("../../../gpu-data/vvas/chalearn/IsGeRe/train_list.txt") as f:
    content = f.readlines()
for i in range(len(content)):
  src = "../../../gpu-data/vvas/chalearn/IsGeRe/"+content[i].split()[0]
  name = content[i].split()[0]
  dst = "../../../gpu-data/vvas/data/"+d[name]
  copy(src, dst)

with open('../../../gpu-data/vvas/chalearn/IsGeRe/chalearn_labels.txt', 'w') as f:
  for i in range(250):
    if i != 0:
      name = str(i)
      f.write(name)
      f.write(" ")
      f.write(name)
      if i != 249:
        f.write("\n")
