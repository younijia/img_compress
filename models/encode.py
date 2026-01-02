import torch
from PIL import Image
from torchvision import transforms
from autoencoder import AutoEncoder, Encoder, Decoder
import torchvision.transforms.functional as TF
from gdn import GDN
import os
import lzma
import gzip
import shutil
import numpy as np

def save_as_quantized(tensor, path):
    # 获取张量的最小值和最大值
    min_val = tensor.min().item()
    max_val = tensor.max().item()
    
    # 计算scale和zero_point
    scale = (max_val - min_val) / 255
    zero_point = int(-min_val / scale)
    
    # 确保zero_point在0到255之间
    zero_point = max(0, min(255, zero_point))
    
    # 量化张量
    hidden_quantized = torch.quantize_per_tensor(tensor, scale=scale, zero_point=zero_point, dtype=torch.quint8)
    
    # 保存量化后的张量
    torch.save(hidden_quantized, path)
    print("Hidden representation saved as Quantized!")


model_name = "best_model-mssim.pt"
hidden_pic = "./hidden/hidden1."

# 假设已经训练好的模型定义在Autoencoder类中

# 加载已经训练好的模型
model = AutoEncoder()
model.load_state_dict(torch.load('best_model-ms_ssim.pt'))
model.eval()

# 定义图像预处理步骤
transform = transforms.Compose([
    transforms.ToTensor()
])

# 加载图像并进行预处理
image = Image.open('/home/yuanhua/Downloads/MachineLearning/work-space/pytorch-ms-ssim/pytorch-msssim/tests/ae_example/datasets/data/kodak/kodim24.png')
# width, height = image.size
# dw = 32 - (width % 32)
# dh = 32 - (height % 32)
# img = TF.pad(img, (dw, dh, 0, 0))
image = transform(image)
image = image.unsqueeze(0)  # 添加一个batch维度




# 将图像编码为隐藏表示
with torch.no_grad():
    hidden_representation = model.encoder(image)
print('input shape:', image.shape, 'size:', image.numel())
print('hidden shape:', hidden_representation.shape, 'size:', hidden_representation.numel())

# comp_dw = BitArray(uint=dw,length=8)
# comp_dh = BitArray(uint=dh,length=8)
# comp_S2 = BitArray(uint=y.shape[2],length = 16)
# comp_S3 = BitArray(uint = y.shape[3],length=16)


# numpy_array = hidden_representation.numpy()

# # 将NumPy数组转换为字节数组
# byte_array = numpy_array.tobytes()
# # 压缩字节数组
# compressed_data = lzma.compress(byte_array)
# with lzma.open('compressed_tensor.lzma', 'wb',preset=9) as f:
#     f.write(compressed_data)

# os.makedirs('./hidden', exist_ok=True)
# # 保存或处理隐藏表示
# torch.save(hidden_representation, hidden_pic)
save_as_quantized(hidden_representation, "quantized_out_path")

print("Hidden representation saved!")
