# dataset.py
import os
import pandas as pd
import numpy as np
from PIL import Image, ImageFile
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import logging
from tqdm import tqdm
import torch
import time
import random
class FlowerDataset(Dataset):
    """花卉分类数据集类"""
    
    def __init__(self, image_dir, csv_file, transform=None, is_train=True,seed=42):
        """
        初始化数据集
        
        参数:
            image_dir (str): 图像文件目录路径
            csv_file (str): 包含图像文件名和标签的CSV文件路径
            transform (callable, optional): 图像预处理和数据增强
            is_train (bool): 是否为训练集（影响数据增强）
        """
        self.image_dir = image_dir
        self.transform = transform
        self.is_train = is_train
        self.logger = logging.getLogger(__name__)
        self.seed = seed
        # 读取CSV文件
        self.df = self._load_csv(csv_file)
        
        # 检查图像完整性并创建有效记录
        self.valid_records = self._check_and_create_valid_records()
        
        # 创建标签映射
        self._create_label_mapping()
        
        self.logger.info(f"数据集初始化完成 - 总样本: {len(self.valid_records)}, 类别数: {len(self.classes)}")
    def _set_augmentation_seed(self):
        """为数据增强设置随机种子"""
        random.seed(self.seed)
        np.random.seed(self.seed)
    def _load_csv(self, csv_file):
        """加载CSV文件"""
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"CSV文件不存在: {csv_file}")
        
        df = pd.read_csv(csv_file)
        self.logger.info(f"成功加载CSV文件，包含 {len(df)} 条记录")
        
        # 检查必要的列是否存在
        required_columns = ['filename', 'category_id']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"CSV文件缺少必要的列: {missing_columns}")
        
        return df
    
    def _check_and_create_valid_records(self):
        """
        检查CSV中所有图像的完整性并创建有效记录
        直接检查CSV中列出的图像，排除损坏的图像
        """
        valid_records = []
        corrupted_images = []
        missing_images = []
        
        self.logger.info("开始检查CSV中所有图像的完整性...")
        start_time = time.time()
        
        for idx, row in tqdm(self.df.iterrows(), total=len(self.df), desc="检查图像"):
            image_id = row['filename']
            label = row['category_id']
            
            # 查找图像路径
            image_path = self._find_image_path(image_id)
            
            if image_path is None:
                missing_images.append(image_id)
                continue
            
            # 检查图像是否损坏
            if not self._is_valid_image_strict(image_path):
                corrupted_images.append(image_path)
                continue
            
            # 如果图像有效，添加到有效记录
            valid_records.append({
                'image_id': image_id,
                'label': label,
                'image_path': image_path
            })
        
        # 记录检查结果
        total_time = time.time() - start_time
        
        if missing_images:
            self.logger.warning(f"发现 {len(missing_images)} 个缺失的图像文件")
            self._save_list_to_file(missing_images, 'logs/missing_images.txt')
        
        if corrupted_images:
            self.logger.warning(f"发现 {len(corrupted_images)} 个损坏的图像文件")
            self._save_list_to_file(corrupted_images, 'logs/corrupted_images.txt')
            
            # 打印损坏的图像列表
            self.logger.info("损坏的图像列表:")
            for img_path in corrupted_images:
                self.logger.info(f"  {os.path.basename(img_path)}")
        
        self.logger.info(f"图像检查完成 - 总用时: {total_time:.2f}秒")
        self.logger.info(f"有效: {len(valid_records)}, 缺失: {len(missing_images)}, 损坏: {len(corrupted_images)}")
        
        return valid_records
    
    def _find_image_path(self, image_id):
        """查找图像文件路径，支持多种扩展名"""
        # 可能的图像扩展名
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.JPEG', '.PNG']
        
        for ext in extensions:
            image_path = os.path.join(self.image_dir, f"{image_id}{ext}")
            if os.path.exists(image_path):
                return image_path
        
        # 如果没有扩展名，尝试直接使用image_id作为文件名
        image_path = os.path.join(self.image_dir, image_id)
        if os.path.exists(image_path):
            return image_path
        
        return None
    
    def _is_valid_image_strict(self, image_path):
        """严格的图像文件有效性检查（基于您已验证有效的函数）"""
        try:
            # 打开图像并验证
            with Image.open(image_path) as img:
                # 尝试加载图像数据
                img.verify()
            
            # 第二次打开并尝试加载像素数据
            # 这一步可以捕获verify()可能遗漏的问题
            with Image.open(image_path) as img:
                img.load()
            
            return True
        except Exception as e:
            filename = os.path.basename(image_path)
            self.logger.warning(f"发现损坏的图像: {filename} - 错误: {str(e)}")
            return False
    
    def _save_list_to_file(self, item_list, filename):
        """保存列表到文件"""
        log_dir = os.path.dirname(filename)
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        with open(filename, 'w', encoding='utf-8') as f:
            for item in item_list:
                f.write(f"{item}\n")
        self.logger.info(f"列表已保存到: {filename}")
    
    def _create_label_mapping(self):
        """创建标签到索引的映射"""
        # 获取所有唯一的标签
        unique_labels = sorted(set(record['label'] for record in self.valid_records))
        
        # 创建映射
        self.classes = unique_labels
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for idx, cls in enumerate(self.classes)}
        
        self.logger.info(f"创建标签映射 - 类别: {self.classes}")
        self.logger.info(f"类别到索引映射: {self.class_to_idx}")
    
    def get_class_distribution(self):
        """获取类别分布"""
        labels = [record['label'] for record in self.valid_records]
        unique, counts = np.unique(labels, return_counts=True)
        distribution = {self.idx_to_class[idx]: count for idx, (label, count) in enumerate(zip(unique, counts))}
        return distribution
    
    def __len__(self):
        return len(self.valid_records)
    
    def __getitem__(self, idx):
        """获取数据样本"""
        record = self.valid_records[idx]
        
        try:
            # 加载图像
            image = Image.open(record['image_path']).convert('RGB')
            label = self.class_to_idx[record['label']]
            
            # 应用变换
            if self.transform:
                image = self.transform(image)
            
            return image, label
            
        except Exception as e:
            self.logger.error(f"加载图像失败: {record['image_path']}, 错误: {str(e)}")
            
            # 返回默认图像（白色图像）作为fallback
            default_image = Image.new('RGB', (224, 224), color='white')
            if self.transform:
                default_image = self.transform(default_image)
            return default_image, 0  # 默认标签为0
    
    def get_sample_info(self, idx):
        """获取样本的详细信息"""
        record = self.valid_records[idx]
        return {
            'image_id': record['image_id'],
            'label': record['label'],
            'label_index': self.class_to_idx[record['label']],
            'image_path': record['image_path']
        }


# 在dataset.py中修改get_transforms函数
def get_transforms():
    """
    获取数据预处理和增强变换
    
    返回:
        train_transform: 训练集的数据增强
        val_transform: 验证集的数据预处理
    """
    # 训练集的数据增强 - 使用256x256以适应SWINv2
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.RandomGrayscale(p=0.1),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3))
    ])
    
    # 验证集的数据预处理（不包含数据增强）- 使用256x256
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform



def get_advanced_transforms():
    """
    获取更高级的数据增强（可选）
    用于后续模型调优
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.2),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.25), ratio=(0.3, 3.3))
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform


# 保留独立的图像检查函数
def check_images_in_directory(data_dir):
    """检查目录中的图像是否损坏"""
    # 初始化变量
    start_time = time.time()
    corrupted_images = []
    
    # 获取所有图像文件路径
    image_files = []
    for f in os.listdir(data_dir):
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            # 重要：正确拼接完整的文件路径
            full_path = os.path.join(data_dir, f)
            image_files.append(full_path)
    
    total_images = len(image_files)
    print(f"图像总数: {total_images}")
    
    # 遍历并检查每张图像
    for i, img_path in enumerate(image_files, 1):
        # 每检查100张图片显示一次进度
        if i % 100 == 0 or i == total_images:
            progress = (i / total_images) * 100
            elapsed_time = time.time() - start_time
            print(f"进度: {i}/{total_images} ({progress:.2f}%) - 已用时: {elapsed_time:.2f}秒")
        
        try:
            # 打开图像并验证
            with Image.open(img_path) as img:
                # 尝试加载图像数据
                img.verify()
                # 额外检查：重新打开并尝试加载像素数据
                # 这一步可以捕获verify()可能遗漏的问题
                img = Image.open(img_path)
                img.load()
        except Exception as e:
            # 只记录真正损坏的图像（不是路径错误）
            filename = os.path.basename(img_path)
            corrupted_images.append((filename, str(e)))
            print(f"发现损坏的图像: {filename} - 错误: {str(e)}")
    
    # 计算总用时
    total_time = time.time() - start_time
    
    # 输出结果
    print(f"\n检查完成！")
    print(f"总图像数: {total_images}")
    print(f"损坏的图像数: {len(corrupted_images)}")
    print(f"总用时: {total_time:.2f}秒")
    
    # 打印损坏的图像列表
    if corrupted_images:
        print("\n损坏的图像列表:")
        for img, err in corrupted_images:
            print(f"{img} - 错误: {err}")
    else:
        print("\n没有发现损坏的图像。")


# 简单的测试代码
if __name__ == '__main__':
    # 设置日志
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # 测试数据集
    try:
        dataset = FlowerDataset(
            image_dir='mathorcup\\2025\\data\\train',  # 修改为您的实际路径
            csv_file='mathorcup\\2025\\data\\train_labels.csv',  # 修改为您的实际路径
            transform=None
        )
        
        print(f"数据集大小: {len(dataset)}")
        print(f"类别: {dataset.classes}")
        print(f"类别分布: {dataset.get_class_distribution()}")
        
        # 测试获取样本
        if len(dataset) > 0:
            sample, label = dataset[0]
            sample_info = dataset.get_sample_info(0)
            print(f"样本信息: {sample_info}")
            print(f"图像形状: {sample.shape if hasattr(sample, 'shape') else 'PIL Image'}")
            print(f"标签: {label}")
            
    except Exception as e:
        print(f"测试失败: {e}")
        print("请确保数据路径正确")
