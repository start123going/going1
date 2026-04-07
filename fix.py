# clean_convert.py
import torchvision
from PIL import Image
import os

data_path = 'D:/EDGE/FedSECA-ByzantineTolerance-CVPR2025/data/cifar10-jfed'
train_img_dir = os.path.join(data_path, 'train_images')

# 确保文件夹是空的（刚创建的）
print(f"图片保存路径：{train_img_dir}")

print("正在加载 CIFAR-10 训练集...")
trainset = torchvision.datasets.CIFAR10(
    root=data_path, train=True, download=True
)

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

print(f"开始转换 {len(trainset)} 张图片...")
for i, (img, label) in enumerate(trainset):
    if i % 1000 == 0:
        print(f"  已处理 {i}/{len(trainset)} 张图片")

    class_name = class_names[label]
    img_name = f"{class_name}_{i}.png"
    img_path = os.path.join(train_img_dir, img_name)

    img.save(img_path)

print(f"完成！共 {len(trainset)} 张图片")

# 验证数量
import glob

actual_count = len(glob.glob(os.path.join(train_img_dir, "*.png")))
print(f"实际图片数量：{actual_count}")
if actual_count == 50000:
    print("✅ 正确！")
else:
    print(f"❌ 错误！应该是 50000，实际是 {actual_count}")