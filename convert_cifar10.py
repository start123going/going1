import numpy as np
import pickle
import os
import cv2
import sys

# ==================== 配置路径 ====================
# 你的原始数据路径（cifar-10-batches-py 文件夹）
path_to_batches = 'D:/EDGE/FedSECA-ByzantineTolerance-CVPR2025/data/cifar10-jfed/cifar-10-batches-py'

# 图片输出路径（项目需要的位置）
output_image_dir = 'D:/EDGE/FedSECA-ByzantineTolerance-CVPR2025/data/cifar10-jfed'
# =================================================

# CIFAR-10的类别名称（用于生成文件名）
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']


def unpickle(file):
    """读取CIFAR-10的data_batch文件"""
    with open(file, 'rb') as fo:
        data_dict = pickle.load(fo, encoding='bytes')
    return data_dict


def convert_and_save_flat(data_dict, output_dir, prefix='train'):
    """
    将数据解码并保存为图片文件（平铺方式，所有图片直接放在output_dir下）
    文件名格式：类别名_序号.png 例如：ship_0.png, frog_123.png
    """
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)

    data = data_dict[b'data']  # 图像数据，形状为 (10000, 3072)
    labels = data_dict[b'labels']  # 标签列表，长度为10000

    for i in range(data.shape[0]):
        # 1. 重塑图像数据为 (3, 32, 32)，然后转置为 (32, 32, 3)
        img_data = data[i].reshape(3, 32, 32).transpose(1, 2, 0)

        # 2. 将通道顺序从RGB转换为BGR（OpenCV使用BGR）
        img_bgr = cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)

        # 3. 获取标签和类别名
        label_idx = labels[i]
        class_name = class_names[label_idx]

        # 4. 生成文件名：类别名_序号.png（例如：ship_0.png）
        filename = f"{class_name}_{i}.png"
        filepath = os.path.join(output_dir, filename)

        # 5. 保存图片
        cv2.imwrite(filepath, img_bgr)

        # 6. 可选：打印进度
        if (i + 1) % 1000 == 0:
            print(f"  已处理 {i + 1}/{data.shape[0]} 张图片")


if __name__ == '__main__':
    if not os.path.exists(path_to_batches):
        print(f"错误：找不到 {path_to_batches}")
        sys.exit(1)

    print("开始转换 CIFAR-10 数据集（平铺格式）...")

    # === 先删除旧的图片文件夹（如果存在）===
    train_img_dir = os.path.join(output_image_dir, 'train_images')
    test_img_dir = os.path.join(output_image_dir, 'test_images')

    if os.path.exists(train_img_dir):
        print(f"删除旧的训练集文件夹：{train_img_dir}")
        import shutil

        shutil.rmtree(train_img_dir)
    if os.path.exists(test_img_dir):
        print(f"删除旧的测试集文件夹：{test_img_dir}")
        shutil.rmtree(test_img_dir)

    # 转换训练集（5个batch，50000张图片）
    print("\n正在处理训练集...")
    os.makedirs(train_img_dir, exist_ok=True)
    for i in range(1, 6):
        batch_file = os.path.join(path_to_batches, f'data_batch_{i}')
        print(f"  读取 {batch_file}")
        train_data = unpickle(batch_file)
        convert_and_save_flat(train_data, train_img_dir, prefix=f'train_batch{i}')

    # 转换测试集（1个batch，10000张图片）
    print("\n正在处理测试集...")
    test_batch_file = os.path.join(path_to_batches, 'test_batch')
    print(f"  读取 {test_batch_file}")
    test_data = unpickle(test_batch_file)
    os.makedirs(test_img_dir, exist_ok=True)
    convert_and_save_flat(test_data, test_img_dir, prefix='test')

    print("\n✅ 所有图片转换完成！")
    print(f"训练集图片位置：{train_img_dir}")
    print(f"测试集图片位置：{test_img_dir}")

    # 显示前几个文件的示例
    print("\n生成的文件示例：")
    files = os.listdir(train_img_dir)[:5]
    for f in files:
        print(f"  {f}")