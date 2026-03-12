# train_swin.py - 修复梯度错误版本
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import time
import numpy as np
from sklearn.model_selection import train_test_split

# 导入自定义模块
from model import get_model
from model_swin import get_swin_model
from dataset import FlowerDataset, get_transforms
from utils import (
    setup_logger, EarlyStopping, plot_training_history, 
    plot_confusion_matrix, plot_roc_curve, save_classification_report,
    visualize_predictions, save_checkpoint, count_parameters,
    create_output_directory, setup_environment,
    mixup_data, cutmix_data, mixup_criterion, monitor_gradients,
    load_checkpoint_for_resume, find_latest_checkpoint
)

# 焦点损失函数
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# 简化的难样本挖掘
class SimpleHardMiner:
    def __init__(self, ratio=0.5):
        self.ratio = ratio
    
    def mine_hard_examples(self, losses):
        """简化版难样本挖掘 - 只返回索引"""
        batch_size = len(losses)
        keep_num = int(batch_size * self.ratio)
        
        # 选择损失最大的样本
        _, indices = torch.topk(losses, keep_num, largest=True)
        return indices

def train_epoch_simple(model, dataloader, criterion, optimizer, device, scheduler=None):
    """简化的训练epoch - 移除复杂操作"""
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)
        
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度监控
        if batch_idx % 50 == 0:
            grad_norm = monitor_gradients(model, batch_idx)
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # 统计信息
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct_predictions += (predicted == labels).sum().item()
        total_samples += labels.size(0)
    
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    
    if scheduler:
        scheduler.step()
    
    return epoch_loss, epoch_acc

def train_epoch_with_augmentation(model, dataloader, criterion, optimizer, device, 
                                 scheduler=None, augmentation_config=None):
    """支持数据增强的训练epoch"""
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    # 默认增强配置
    if augmentation_config is None:
        augmentation_config = {
            'use_mixup': False,
            'use_cutmix': False,
            'mixup_alpha': 0.2,
            'cutmix_alpha': 1.0,
            'mix_prob': 0.5
        }
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)
        
        # 决定是否使用数据增强
        use_augmentation = np.random.random() < augmentation_config['mix_prob']
        
        if use_augmentation and (augmentation_config['use_mixup'] or augmentation_config['use_cutmix']):
            # 随机选择MixUp或CutMix
            if augmentation_config['use_mixup'] and augmentation_config['use_cutmix']:
                aug_type = np.random.choice(['mixup', 'cutmix'])
            elif augmentation_config['use_mixup']:
                aug_type = 'mixup'
            else:
                aug_type = 'cutmix'
            
            if aug_type == 'mixup':
                mixed_images, labels_a, labels_b, lam = mixup_data(
                    images, labels, augmentation_config['mixup_alpha'], device
                )
                outputs = model(mixed_images)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                
                # 准确率计算
                _, predicted = torch.max(outputs, 1)
                correct_predictions += (
                    lam * (predicted == labels_a).sum().item() + 
                    (1 - lam) * (predicted == labels_b).sum().item()
                )
                
            else:  # cutmix
                mixed_images, labels_a, labels_b, lam = cutmix_data(
                    images, labels, augmentation_config['cutmix_alpha']
                )
                outputs = model(mixed_images)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                
                _, predicted = torch.max(outputs, 1)
                correct_predictions += (
                    lam * (predicted == labels_a).sum().item() + 
                    (1 - lam) * (predicted == labels_b).sum().item()
                )
        else:
            # 正常训练
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度监控
        if batch_idx % 50 == 0:
            grad_norm = monitor_gradients(model, batch_idx)
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # 统计信息
        running_loss += loss.item() * images.size(0)
        total_samples += labels.size(0)
    
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    
    if scheduler:
        scheduler.step()
    
    return epoch_loss, epoch_acc

def validate_epoch(model, dataloader, criterion, device):
    """验证一个epoch"""
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            # 收集预测结果
            probabilities = torch.softmax(outputs, dim=1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    
    return epoch_loss, epoch_acc, all_predictions, all_labels, all_probabilities

def get_optimizer_and_scheduler(model, config, train_loader_length=0):
    """根据模型类型获取优化器和学习率调度器"""
    model_name = config['model_name']
    
    # SWIN Transformer通常需要较小的学习率
    if model_name.startswith('swin'):
        base_lr = config.get('learning_rate', 5e-5)
        weight_decay = config.get('weight_decay', 1e-4)
        
        # 使用AdamW优化器
        optimizer = optim.AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        
        # 使用余弦退火学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=config['epochs']
        )
            
    else:
        # 其他模型使用默认配置
        base_lr = config.get('learning_rate', 1e-3)
        weight_decay = config.get('weight_decay', 1e-4)
        
        optimizer = optim.AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=weight_decay
        )
        
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=config['epochs']
        )
    
    return optimizer, scheduler

def create_model(config, num_classes, device):
    """根据配置创建模型"""
    model_name = config['model_name']
    
    # SWIN Transformer模型
    if model_name.startswith('swin'):
        logger.info(f"创建SWIN Transformer模型: {model_name}")
        
        # SWIN特定参数
        swin_config = {
            'dropout_rate': config.get('dropout_rate', 0.3),
            'pretrained_path': config.get('pretrained_path', None),
            'use_multiscale': False  # 禁用多尺度特征融合
        }
        
        model = get_swin_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=True,
            **swin_config
        )
        
    else:
        # 其他模型（EfficientNet等）
        logger.info(f"创建模型: {model_name}")
        model = get_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=True,
            dropout_rate=config.get('dropout_rate', 0.3)
        )
    
    model = model.to(device)
    
    # 记录模型信息
    total_params, trainable_params = count_parameters(model)
    logger.info(f"模型总参数: {total_params:,}")
    logger.info(f"可训练参数: {trainable_params:,}")
    logger.info(f"可训练参数比例: {trainable_params/total_params*100:.2f}%")
    
    return model

def progressive_unfreeze(model, epoch, config):
    """渐进式解冻模型层"""
    model_name = config['model_name']
    
    # SWIN Transformer的渐进式解冻
    if model_name.startswith('swin') and hasattr(model, 'unfreeze_all'):
        unfreeze_epoch = config.get('unfreeze_epoch', 10)
        
        if epoch == unfreeze_epoch:
            model.unfreeze_all()
            logger.info(f"第{epoch}轮: 解冻所有SWIN层")
    
    # EfficientNet的渐进式解冻
    elif hasattr(model, 'unfreeze_all'):
        unfreeze_epoch = config.get('unfreeze_epoch', 10)
        
        if epoch == unfreeze_epoch:
            model.unfreeze_all()
            logger.info(f"第{epoch}轮: 解冻所有层")

def main(resume_from=None, auto_resume=True):
    """主训练函数 - 修复梯度错误版本"""
    # 配置参数 - 简化配置
    config = {
        # 数据配置
        'data_dir': 'data/train',
        'csv_file': 'data/train_labels.csv',
        
        # 模型配置
        'model_name': 'swin_tiny',  # 使用SWIN tiny
        'dropout_rate': 0.3,
        'pretrained_path': None,  # 不使用本地权重
        
        # 训练配置
        'batch_size': 16,
        'num_workers': 4,
        'learning_rate': 5e-5,
        'weight_decay': 1e-4,
        'epochs': 100,  # 减少训练轮数
        'patience': 10,
        'save_interval': 5,
        
        # 损失函数配置
        'use_focal_loss': True,
        
        # 数据增强配置
        'use_augmentation': True,
        'use_mixup': True,
        'use_cutmix': True,
        'mixup_alpha': 0.2,
        'cutmix_alpha': 1.0,
        'mix_prob': 0.5,
        
        # 渐进式学习配置
        'unfreeze_epoch': 10,
        
        # 环境配置
        'seed': 42,
        'deterministic': True,
    }
    
    # 设置环境
    setup_environment(seed=config['seed'], deterministic=config['deterministic'])
    
    # 设置日志和输出目录
    global logger
    logger = setup_logger()
    output_dir = create_output_directory(name=f"{config['model_name']}_fixed")
    
    # 保存配置
    with open(os.path.join(output_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    
    # 恢复训练逻辑
    start_epoch = 0
    best_val_acc = 0.0
    history = {
        'train_loss': [], 'train_acc': [], 
        'val_loss': [], 'val_acc': [], 
        'learning_rate': []
    }
    
    # 自动查找或指定恢复点
    checkpoint_to_resume = None
    if resume_from:
        checkpoint_to_resume = resume_from
    elif auto_resume:
        checkpoint_to_resume = find_latest_checkpoint(output_dir)
    
    if checkpoint_to_resume:
        logger.info(f"尝试从检查点恢复训练: {checkpoint_to_resume}")
    else:
        logger.info("开始新的训练")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'使用设备: {device}')
    
    # 获取数据预处理
    train_transform, val_transform = get_transforms()
    
    # 创建完整数据集
    logger.info("创建数据集...")
    full_dataset = FlowerDataset(
        image_dir=config['data_dir'],
        csv_file=config['csv_file'],
        transform=train_transform
    )
    
    # 划分数据集
    labels = [full_dataset.valid_records[i]['label'] for i in range(len(full_dataset))]
    indices = list(range(len(full_dataset)))
    
    train_indices, val_indices = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=42
    )
    
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'], 
        shuffle=True,
        num_workers=config['num_workers'], 
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False,
        num_workers=config['num_workers'], 
        pin_memory=True
    )
    
    logger.info(f"训练集大小: {len(train_dataset)}")
    logger.info(f"验证集大小: {len(val_dataset)}")
    logger.info(f"类别数量: {len(full_dataset.classes)}")
    
    # 创建模型
    model = create_model(config, len(full_dataset.classes), device)
    
    # 定义损失函数和优化器
    if config.get('use_focal_loss', True):
        criterion = FocalLoss(alpha=1, gamma=2)
        logger.info("使用Focal Loss")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        logger.info("使用CrossEntropyLoss with label smoothing")
    
    optimizer, scheduler = get_optimizer_and_scheduler(
        model, config, len(train_loader)
    )
    
    early_stopping = EarlyStopping(patience=config['patience'])
    
    # 恢复训练状态
    if checkpoint_to_resume:
        resume_info = load_checkpoint_for_resume(
            checkpoint_to_resume, model, optimizer, scheduler
        )
        if resume_info:
            start_epoch = resume_info['start_epoch']
            best_val_acc = resume_info['best_val_acc']
            history = resume_info['history']
            logger.info(f"成功恢复训练状态，从第 {start_epoch} 轮开始")
    
    # 数据增强配置
    augmentation_config = {
        'use_mixup': config.get('use_mixup', False),
        'use_cutmix': config.get('use_cutmix', False),
        'mixup_alpha': config.get('mixup_alpha', 0.2),
        'cutmix_alpha': config.get('cutmix_alpha', 1.0),
        'mix_prob': config.get('mix_prob', 0.5)
    }
    
    # 训练循环
    logger.info("开始训练...")
    start_time = time.time()
    
    for epoch in range(start_epoch, config['epochs']):
        logger.info(f'\nEpoch {epoch+1}/{config["epochs"]}')
        logger.info('-' * 50)
        
        # 渐进式解冻
        progressive_unfreeze(model, epoch, config)
        
        # 选择训练函数
        if config.get('use_augmentation', False):
            train_loss, train_acc = train_epoch_with_augmentation(
                model, train_loader, criterion, optimizer, device, scheduler,
                augmentation_config=augmentation_config
            )
        else:
            train_loss, train_acc = train_epoch_simple(
                model, train_loader, criterion, optimizer, device, scheduler
            )
        
        # 验证
        val_loss, val_acc, val_preds, val_labels, val_probs = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # 更新历史记录
        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['learning_rate'].append(current_lr)
        
        logger.info(f'训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.4f}')
        logger.info(f'验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.4f}')
        logger.info(f'学习率: {current_lr:.6f}')
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_acc': best_val_acc,
                'history': history,
                'classes': full_dataset.classes,
                'class_to_idx': full_dataset.class_to_idx,
                'config': config
            }
            save_checkpoint(
                checkpoint, 
                os.path.join(output_dir, 'best_model.pth'),
                is_best=True,
                best_filename=os.path.join(output_dir, 'best_model.pth')
            )
            logger.info(f'新的最佳模型已保存! 验证准确率: {best_val_acc:.4f}')
        
        # 定期保存检查点
        if (epoch + 1) % config['save_interval'] == 0 or epoch == config['epochs'] - 1:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
                'history': history,
                'config': config
            }
            checkpoint_path = os.path.join(output_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save(checkpoint, checkpoint_path)
            logger.info(f'检查点已保存: {checkpoint_path}')
        
        # 早停检查
        early_stopping(val_loss, model, epoch)
        if early_stopping.early_stop:
            logger.info("触发早停机制!")
            break
    
    # 训练结束处理
    training_time = time.time() - start_time
    logger.info(f'训练完成! 总耗时: {training_time:.2f}秒')
    logger.info(f'最佳验证准确率: {best_val_acc:.4f}')
    
    # 恢复最佳模型并进行最终验证
    early_stopping.restore_model(model)
    final_val_loss, final_val_acc, final_preds, final_labels, final_probs = validate_epoch(
        model, val_loader, criterion, device
    )
    
    logger.info(f'最终验证准确率: {final_val_acc:.4f}')
    
    # 保存最终结果
    final_metrics = {
        'best_val_accuracy': best_val_acc,
        'final_val_accuracy': final_val_acc,
        'final_val_loss': final_val_loss,
        'training_time': training_time
    }
    
    # 保存训练结果
    checkpoint = {
        'epoch': config['epochs'],
        'model_state_dict': model.state_dict(),
        'classes': full_dataset.classes,
        'class_to_idx': full_dataset.class_to_idx,
        'config': config,
        'history': history,
        'final_metrics': final_metrics
    }
    
    model_path = os.path.join(output_dir, 'final_model.pth')
    torch.save(checkpoint, model_path)
    logger.info(f"最终模型已保存: {model_path}")
    
    # 可视化训练历史
    plot_training_history(history, output_dir)
    
    # 保存训练配置
    config_path = os.path.join(output_dir, 'training_config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    
    # 保存训练历史
    history_path = os.path.join(output_dir, 'training_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=4, ensure_ascii=False)
    
    # 可视化结果
    plot_confusion_matrix(final_labels, final_preds, full_dataset.classes, output_dir)
    save_classification_report(final_labels, final_preds, full_dataset.classes, output_dir)
    plot_roc_curve(final_labels, final_probs, full_dataset.classes, output_dir)
    
    # 可视化预测示例
    visualize_predictions(model, val_loader, full_dataset.classes, device, output_dir)
    
    logger.info(f"训练完成! 所有结果已保存到: {output_dir}")
    
    return best_val_acc, output_dir

if __name__ == '__main__':
    main()
