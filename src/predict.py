#!/usr/bin/env python3
"""
花卉分类模型预测脚本（基于训练好的SWIN Transformer模型）

使用方法:
    python predict.py <测试集文件夹> <输出文件路径>

示例:
    python predict.py ./unified_flower_dataset/images/test ./results/submission.csv

输出格式:
    CSV文件包含三列: filename, category_id, confidence
    - filename: 测试图片文件名
    - category_id: 预测的类别ID (对应花卉类别编号)
    - confidence: 预测置信度 (0-1之间)
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import json
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TestFlowerDataset(Dataset):
    """测试数据集类"""
    
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        
        # 获取所有图像文件
        self.image_files = []
        for f in os.listdir(image_dir):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp')):
                self.image_files.append(f)
        
        # 按文件名排序以确保一致性
        self.image_files.sort()
        
        logger.info(f"找到 {len(self.image_files)} 个测试图像")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        try:
            # 加载图像
            image = Image.open(img_path).convert('RGB')
            
            # 应用变换
            if self.transform:
                image = self.transform(image)
            
            return image, img_name
            
        except Exception as e:
            logger.error(f"加载图像失败: {img_path}, 错误: {str(e)}")
            # 返回默认图像
            default_image = Image.new('RGB', (224, 224), color='white')
            if self.transform:
                default_image = self.transform(default_image)
            return default_image, img_name

def get_test_transform():
    """获取测试集的数据预处理 - 与训练时保持一致"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def load_model_and_config():
    """加载SWIN Transformer模型和配置"""
    try:
        # 获取当前文件所在目录，找到模型目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)  # diy_baseline目录
        model_dir = os.path.join(parent_dir, 'model')
        
        # 模型文件路径
        model_path = os.path.join(model_dir, 'best_model.pth')
        config_path = os.path.join(model_dir, 'config.json')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        # 加载配置
        with open(config_path, 'r') as f:
            config = json.load(f)
        # 加载模型检查点
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # 获取类别信息
        classes = checkpoint.get('classes', [])
        class_to_idx = checkpoint.get('class_to_idx', {})
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        
        # 获取配置信息
        config = checkpoint.get('config', {})
        model_name = config.get('model_name', 'swin_tiny')
        use_multiscale = config.get('use_multiscale', False)
        
        logger.info(f"模型配置: {model_name}, 多尺度: {use_multiscale}")
        logger.info(f"类别数: {len(classes)}")
        
        # 导入SWIN模型定义
        try:
            from model_swin import get_swin_model
        except ImportError:
            # 如果导入失败，尝试从当前目录导入
            current_dir = os.path.dirname(os.path.abspath(__file__))
            sys.path.append(current_dir)
            from model_swin import get_swin_model
        
        # 创建SWIN模型
        model = get_swin_model(
            model_name=model_name,
            num_classes=len(classes),
            pretrained=False,
            use_multiscale=use_multiscale
        )
        
        # 加载模型权重
        model.load_state_dict(checkpoint['model_state_dict'])
        
        logger.info(f"SWIN Transformer模型加载成功")
        logger.info(f"模型名称: {model_name}")
        logger.info(f"使用多尺度特征融合: {use_multiscale}")
        
        return model, idx_to_class, config
        
    except Exception as e:
        logger.error(f"加载模型失败: {e}")
        raise

def predict_single_batch(model, images, device):
    """预测单个批次，减少内存使用"""
    with torch.no_grad():
        images = images.to(device)
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        confidences, predicted_indices = torch.max(probabilities, 1)
        
        # 立即转移到CPU并释放GPU内存
        predicted_indices = predicted_indices.cpu().numpy()
        confidences = confidences.cpu().numpy()
        
        # 手动清理
        del images, outputs, probabilities
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    return predicted_indices, confidences

def main():
    """主预测函数"""
    if len(sys.argv) != 3:
        print("使用方法: python predict.py <测试集文件夹> <输出文件路径>")
        print("示例: python predict.py ./unified_flower_dataset/images/test ./results/submission.csv")
        print("当前目录预测: python predict.py data/test ./results/submission.csv")
        sys.exit(1)
    
    test_dir = sys.argv[1]
    output_file = sys.argv[2]
    
    # 检查参数
    if not os.path.exists(test_dir):
        logger.error(f"测试集文件夹不存在: {test_dir}")
        sys.exit(1)
    
    # 创建输出目录（如果需要）
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"创建输出目录: {output_dir}")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'使用设备: {device}')
    
    # 在开始时清理GPU内存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    try:
        # 加载模型和配置
        model, idx_to_class, config = load_model_and_config()
        model = model.to(device)
        model.eval()  # 设置为评估模式
        
        # 创建测试数据集和数据加载器
        test_transform = get_test_transform()
        test_dataset = TestFlowerDataset(test_dir, transform=test_transform)
        
        # 使用较小的batch_size避免内存问题
        batch_size = 8
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        
        logger.info("开始预测...")
        
        all_predictions = []
        all_confidences = []
        all_img_names = []
        
        # 逐批次预测，避免内存问题
        for batch_idx, (images, img_names) in enumerate(test_loader):
            try:
                logger.info(f"处理批次 {batch_idx + 1}/{len(test_loader)}")
                
                predicted_indices, confidences = predict_single_batch(model, images, device)
                
                # 转换为类别名称
                predicted_classes = [idx_to_class[idx] for idx in predicted_indices]
                
                all_predictions.extend(predicted_classes)
                all_confidences.extend(confidences)
                all_img_names.extend(img_names)
                
            except Exception as e:
                logger.error(f"批次 {batch_idx + 1} 预测失败: {e}")
                # 为失败的批次生成默认预测
                for img_name in img_names:
                    all_predictions.append(list(idx_to_class.values())[0])  # 使用第一个类别作为默认
                    all_confidences.append(0.5)  # 默认置信度
                    all_img_names.append(img_name)
                continue
        
        # 创建结果DataFrame
        results_df = pd.DataFrame({
            'filename': all_img_names,
            'category_id': all_predictions,
            'confidence': all_confidences
        })
        
        # 按照文件名排序（与官方脚本保持一致）
        results_df = results_df.sort_values('filename').reset_index(drop=True)
        
        # 保存结果（UTF-8编码）
        results_df.to_csv(output_file, index=False, encoding='utf-8')
        logger.info(f"预测结果已保存到: {output_file}")
        logger.info(f"总共预测了 {len(results_df)} 张图像")
        
        # 显示一些统计信息
        logger.info("预测结果统计:")
        logger.info(f"平均置信度: {results_df['confidence'].mean():.4f}")
        logger.info(f"最高置信度: {results_df['confidence'].max():.4f}")
        logger.info(f"最低置信度: {results_df['confidence'].min():.4f}")
        
        # 显示每个类别的预测数量
        class_counts = results_df['category_id'].value_counts()
        logger.info("各类别预测数量:")
        for class_name, count in class_counts.head(10).items():  # 只显示前10个
            logger.info(f"  {class_name}: {count}")
        
        if len(class_counts) > 10:
            logger.info(f"  ... 还有 {len(class_counts) - 10} 个类别")
            
        print("预测完成!")
            
    except Exception as e:
        logger.error(f"预测过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
#python predict.py data/test ./results/submission.csv
#python subsussion\\SWIn_FPN_Focal\\code\\predict.py test_data\test results/submission.csv