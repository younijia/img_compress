import torch
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
from autoencoder import AutoEncoder
from encode import model_name
from encode import hidden_pic
from PIL import Image


reconstructed_image="hidden1"
# 假设已经训练好的模型定义在Autoencoder类中，同上

# 加载已经训练好的模型
model = AutoEncoder()
model.load_state_dict(torch.load(model_name))
model.eval()

# 加载隐藏表示
hidden_representation = torch.load(hidden_pic)

# 将隐藏表示解码为图像
with torch.no_grad():
    output= model.decoder(hidden_representation)
    #Image.fromarray( (outputs*255).squeeze(0).detach().cpu().numpy().astype('uint8').transpose(1,2,0) ).save('recons_%s.png'%(opts.loss_type))
    Image.fromarray( (output*255).squeeze(0).detach().cpu().numpy().astype('uint8').transpose(1,2,0) ).save(reconstructed_image)
# 可视化重构的图像
plt.imshow(reconstructed_image)
plt.axis('off')
plt.show()
