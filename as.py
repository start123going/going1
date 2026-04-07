# generate_csv_final.py
import os
import pandas as pd
import numpy as np

# 配置路径
data_path = 'D:/EDGE/FedSECA-ByzantineTolerance-CVPR2025/data/cifar10-jfed'
train_img_dir = os.path.join(data_path, 'train_images')
test_img_dir = os.path.join(data_path, 'test_images')
num_clients = 5  # 和配置文件一致

# CIFAR-10 类别映射
class_to_label = {
    'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3, 'deer': 4,
    'dog': 5, 'frog': 6, 'horse': 7, 'ship': 8, 'truck': 9
}


def create_train_csv():
    """生成训练集 CSV"""
    print("\n正在生成训练集 CSV...")

    # 获取所有训练图片
    all_images = [f for f in os.listdir(train_img_dir) if f.endswith('.png')]
    print(f"找到 {len(all_images)} 张训练图片")

    # 解析文件名，获取标签
    data_list = []
    for img_name in all_images:
        class_name = img_name.split('_')[0]
        label = class_to_label[class_name]
        data_list.append([img_name, label])

    # 随机分配到各个客户端
    np.random.seed(73)  # 固定种子，保证可重复
    indices = np.random.permutation(len(data_list))
    client_indices = np.array_split(indices, num_clients)

    # 创建带客户端ID的 DataFrame
    csv_data = []
    for client_id, client_idx in enumerate(client_indices):
        for idx in client_idx:
            img_name, label = data_list[idx]
            csv_data.append([img_name, label, 'train', client_id])

    df = pd.DataFrame(csv_data, columns=['filename', 'label', 'fold', 'center'])

    # 保存 CSV
    csv_path = os.path.join(data_path, 'cifar10_train_data.csv')
    df.to_csv(csv_path, index=False)
    print(f"已保存: {csv_path}")
    print(f"训练集总样本数: {len(df)}")

    # 打印每个客户端的数据量
    print("客户端数据分布：")
    for client_id in range(num_clients):
        client_data = df[df['center'] == client_id]
        print(f"  客户端 {client_id}: {len(client_data)} 张图片")

    return df


def create_test_csv():
    """生成测试集 CSV"""
    print("\n正在生成测试集 CSV...")

    # 获取所有测试图片
    all_images = [f for f in os.listdir(test_img_dir) if f.endswith('.png')]
    print(f"找到 {len(all_images)} 张测试图片")

    # 解析文件名，获取标签
    csv_data = []
    for img_name in all_images:
        class_name = img_name.split('_')[0]
        label = class_to_label[class_name]
        csv_data.append([img_name, label, 'test', -1])

    df = pd.DataFrame(csv_data, columns=['filename', 'label', 'fold', 'center'])

    # 保存 CSV
    csv_path = os.path.join(data_path, 'cifar10_test_data.csv')
    df.to_csv(csv_path, index=False)
    print(f"已保存: {csv_path}")
    print(f"测试集总样本数: {len(df)}")

    return df


def verify_csv():
    """验证生成的 CSV 文件"""
    print("\n=== 验证 CSV 文件 ===")

    # 验证训练集
    train_path = os.path.join(data_path, 'cifar10_train_data.csv')
    if os.path.exists(train_path):
        df_train = pd.read_csv(train_path)
        print(f"训练集 CSV: {len(df_train)} 行")
        print(df_train.head())
    else:
        print("❌ 训练集 CSV 不存在")

    # 验证测试集
    test_path = os.path.join(data_path, 'cifar10_test_data.csv')
    if os.path.exists(test_path):
        df_test = pd.read_csv(test_path)
        print(f"\n测试集 CSV: {len(df_test)} 行")
        print(df_test.head())
    else:
        print("❌ 测试集 CSV 不存在")


if __name__ == '__main__':
    # 生成训练集 CSV
    create_train_csv()

    # 生成测试集 CSV
    create_test_csv()

    # 验证
    verify_csv()

    print("\n✅ CSV 文件生成完成！")