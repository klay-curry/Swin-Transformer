# model_swin.py - 修复多尺度特征融合版本
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import logging
import os

logger = logging.getLogger(__name__)

class FocalLoss(nn.Module):
    """焦点损失函数，用于处理类别不平衡和难样本"""
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class MultiScaleFeatureFusion(nn.Module):
    """多尺度特征融合模块"""
    def __init__(self, feature_dim):
        super(MultiScaleFeatureFusion, self).__init__()
        self.feature_dim = feature_dim
        
        # 多尺度池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 16),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 16, feature_dim),
            nn.Sigmoid()
        )
        
        # 空间注意力 (如果特征图是2D的)
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 16, 3, padding=1),
            nn.BatchNorm2d(feature_dim // 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 16, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size = x.shape[0]
        
        # 如果输入是1D特征，先转换为2D特征图
        if len(x.shape) == 2:
            # 假设特征可以reshape为 (batch, channels, H, W)
            # 寻找合适的H, W使得 H*W = feature_length / channels
            feature_length = x.shape[1]
            # 尝试reshape为正方形特征图
            H = W = int(feature_length ** 0.5)
            if H * W == feature_length:
                x_2d = x.view(batch_size, 1, H, W)
                # 扩展通道维度
                x_2d = x_2d.repeat(1, self.feature_dim, 1, 1)
            else:
                # 如果无法reshape为正方形，使用1x1特征图
                x_2d = x.view(batch_size, self.feature_dim, 1, 1)
        else:
            x_2d = x
        
        # 多尺度池化特征
        avg_features = self.avg_pool(x_2d).view(batch_size, -1)
        max_features = self.max_pool(x_2d).view(batch_size, -1)
        
        # 通道注意力
        channel_weights = self.channel_attention(avg_features)
        attended_avg = avg_features * channel_weights
        attended_max = max_features * channel_weights
        
        # 特征融合
        combined_features = torch.cat([attended_avg, attended_max], dim=1)
        
        return combined_features

class EnhancedMultiScaleFeatureFusion(nn.Module):
    """增强版多尺度特征融合"""
    def __init__(self, feature_dim, num_scales=3):
        super(EnhancedMultiScaleFeatureFusion, self).__init__()
        self.feature_dim = feature_dim
        self.num_scales = num_scales
        
        # 多尺度池化
        self.pool_sizes = [1, 2, 4]  # 不同尺度的池化
        
        # 通道注意力 - 增强版
        self.channel_attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 8),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 8, feature_dim),
            nn.Sigmoid()
        )
        
        # 空间金字塔池化
        self.pyramid_pool = nn.ModuleList([
            nn.AdaptiveAvgPool2d(size) for size in self.pool_sizes
        ])
        
        # 特征融合卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(feature_dim * len(self.pool_sizes), feature_dim, 1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        batch_size = x.shape[0]
        
        # 如果输入是1D特征，转换为2D
        if len(x.shape) == 2:
            feature_length = x.shape[1]
            H = W = int(feature_length ** 0.5)
            if H * W == feature_length:
                x_2d = x.view(batch_size, 1, H, W)
                x_2d = x_2d.repeat(1, self.feature_dim, 1, 1)
            else:
                x_2d = x.view(batch_size, self.feature_dim, 1, 1)
        else:
            x_2d = x
        
        # 多尺度金字塔池化
        pyramid_features = []
        for pool in self.pyramid_pool:
            pooled = pool(x_2d)
            # 上采样到相同尺寸
            if pooled.size(-1) != x_2d.size(-1):
                pooled = F.interpolate(pooled, size=x_2d.size()[-2:], 
                                     mode='bilinear', align_corners=False)
            pyramid_features.append(pooled)
        
        # 特征融合
        fused = torch.cat(pyramid_features, dim=1)
        fused = self.fusion_conv(fused)
        
        # 全局池化
        avg_features = F.adaptive_avg_pool2d(fused, 1).view(batch_size, -1)
        max_features = F.adaptive_max_pool2d(fused, 1).view(batch_size, -1)
        
        # 通道注意力
        channel_weights = self.channel_attention(avg_features)
        attended_avg = avg_features * channel_weights
        attended_max = max_features * channel_weights
        
        # 最终融合
        combined_features = torch.cat([attended_avg, attended_max], dim=1)
        
        return combined_features

class MultiScaleSWINModel(nn.Module):
    """修复的多尺度特征融合SWIN模型"""
    def __init__(self, num_classes=100, pretrained=True, model_size='tiny', 
                 dropout_rate=0.3, pretrained_path=None):
        super(MultiScaleSWINModel, self).__init__()
        
        self.model_size = model_size
        self.num_classes = num_classes
        
        try:
            if pretrained and pretrained_path and os.path.exists(pretrained_path):
                logger.info(f"从本地路径加载SWIN Transformer模型权重: {pretrained_path}")
                
                if model_size == 'tiny':
                    self.backbone = models.swin_v2_t(weights=None)
                elif model_size == 'small':
                    self.backbone = models.swin_v2_s(weights=None)
                elif model_size == 'base':
                    self.backbone = models.swin_v2_b(weights=None)
                else:
                    self.backbone = models.swin_v2_t(weights=None)
                
                # 加载本地权重
                state_dict = torch.load(pretrained_path, map_location='cpu')
                
                # 处理权重文件格式
                if 'model' in state_dict:
                    state_dict = state_dict['model']
                if 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                
                # 移除可能的前缀
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith('backbone.'):
                        k = k.replace('backbone.', '')
                    elif k.startswith('module.'):
                        k = k.replace('module.', '')
                    new_state_dict[k] = v
                
                # 加载权重
                missing_keys, unexpected_keys = self.backbone.load_state_dict(new_state_dict, strict=False)
                if missing_keys:
                    logger.warning(f"加载权重时缺失的键: {len(missing_keys)}个")
                if unexpected_keys:
                    logger.warning(f"加载权重时意外的键: {len(unexpected_keys)}个")
                    
            else:
                # 使用torchvision的预训练权重
                if model_size == 'tiny':
                    self.backbone = models.swin_v2_t(weights='DEFAULT' if pretrained else None)
                elif model_size == 'small':
                    self.backbone = models.swin_v2_s(weights='DEFAULT' if pretrained else None)
                elif model_size == 'base':
                    self.backbone = models.swin_v2_b(weights='DEFAULT' if pretrained else None)
                else:
                    self.backbone = models.swin_v2_t(weights='DEFAULT' if pretrained else None)
                    
        except Exception as e:
            logger.error(f"创建SWIN模型失败: {e}")
            logger.info("回退到ResNet50模型")
            self.backbone = models.resnet50(weights='DEFAULT' if pretrained else None)
        
        # 修改分类头
        if hasattr(self.backbone, 'head'):
            feature_dim = self.backbone.head.in_features
            self.backbone.head = nn.Identity()
        elif hasattr(self.backbone, 'fc'):
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            feature_dim = 768
        
        self.feature_dim = feature_dim
        
        # 多尺度特征融合
        self.multiscale_fusion = EnhancedMultiScaleFeatureFusion(feature_dim)
        
        # 分类器 - 输入维度是融合后的特征维度
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(feature_dim * 2, 1024),  # 融合后特征维度翻倍
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(p=dropout_rate * 0.5),
            nn.Linear(512, num_classes)
        )
        
        # 冻结策略
        self._freeze_layers()
        
        logger.info(f"多尺度SWIN {model_size.upper()} 模型初始化完成")
    
    def _freeze_layers(self):
        """智能冻结层策略"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # 解冻分类器和融合模块
        for param in self.classifier.parameters():
            param.requires_grad = True
        for param in self.multiscale_fusion.parameters():
            param.requires_grad = True
        
        # 解冻最后几个stage
        total_params = len(list(self.backbone.parameters()))
        unfrozen_count = 0
        for param in list(self.backbone.parameters())[-total_params//3:]:
            param.requires_grad = True
            unfrozen_count += 1
        
        logger.info(f"解冻了 {unfrozen_count} 个backbone参数")
    
    def forward(self, x):
        # 基础特征提取
        features = self.backbone(x)
        
        # 多尺度特征融合
        fused_features = self.multiscale_fusion(features)
        
        # 分类
        return self.classifier(fused_features)
    
    def unfreeze_all(self):
        """解冻所有层"""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("所有层已解冻")

# 其他类保持不变...
class SWINFlowerModel(nn.Module):
    """标准SWIN模型"""
    def __init__(self, num_classes=100, pretrained=True, model_size='tiny', 
                 dropout_rate=0.3, pretrained_path=None):
        super(SWINFlowerModel, self).__init__()
        
        self.model_size = model_size
        self.num_classes = num_classes
        
        try:
            if pretrained and pretrained_path and os.path.exists(pretrained_path):
                logger.info(f"从本地路径加载SWIN Transformer模型权重: {pretrained_path}")
                
                if model_size == 'tiny':
                    self.backbone = models.swin_v2_t(weights=None)
                elif model_size == 'small':
                    self.backbone = models.swin_v2_s(weights=None)
                elif model_size == 'base':
                    self.backbone = models.swin_v2_b(weights=None)
                else:
                    self.backbone = models.swin_v2_t(weights=None)
                
                state_dict = torch.load(pretrained_path, map_location='cpu')
                
                if 'model' in state_dict:
                    state_dict = state_dict['model']
                if 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith('backbone.'):
                        k = k.replace('backbone.', '')
                    elif k.startswith('module.'):
                        k = k.replace('module.', '')
                    new_state_dict[k] = v
                
                missing_keys, unexpected_keys = self.backbone.load_state_dict(new_state_dict, strict=False)
                if missing_keys:
                    logger.warning(f"加载权重时缺失的键: {len(missing_keys)}个")
                if unexpected_keys:
                    logger.warning(f"加载权重时意外的键: {len(unexpected_keys)}个")
                    
            else:
                if model_size == 'tiny':
                    self.backbone = models.swin_v2_t(weights='DEFAULT' if pretrained else None)
                elif model_size == 'small':
                    self.backbone = models.swin_v2_s(weights='DEFAULT' if pretrained else None)
                elif model_size == 'base':
                    self.backbone = models.swin_v2_b(weights='DEFAULT' if pretrained else None)
                else:
                    self.backbone = models.swin_v2_t(weights='DEFAULT' if pretrained else None)
                    
        except Exception as e:
            logger.error(f"创建SWIN模型失败: {e}")
            self.backbone = models.resnet50(weights='DEFAULT' if pretrained else None)
        
        if hasattr(self.backbone, 'head'):
            feature_dim = self.backbone.head.in_features
            self.backbone.head = nn.Identity()
        elif hasattr(self.backbone, 'fc'):
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            feature_dim = 768
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(feature_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(p=dropout_rate * 0.5),
            nn.Linear(512, num_classes)
        )
        
        self._freeze_layers()
        
    def _freeze_layers(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        for param in self.classifier.parameters():
            param.requires_grad = True
        
        total_params = len(list(self.backbone.parameters()))
        unfrozen_count = 0
        for param in list(self.backbone.parameters())[-total_params//3:]:
            param.requires_grad = True
            unfrozen_count += 1
        
        logger.info(f"解冻了 {unfrozen_count} 个backbone参数")
    
    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True
        logger.info("所有层已解冻")
    
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

def get_swin_model(model_name='swin_tiny', num_classes=100, pretrained=True, 
                  pretrained_path=None, use_multiscale=True, **kwargs):
    """获取SWIN模型工厂函数"""
    
    size_mapping = {
        'swin_tiny': 'tiny',
        'swin_small': 'small', 
        'swin_base': 'base',
        'swin_large': 'large',
        'swinv2_tiny': 'tiny',
        'swinv2_small': 'small',
        'swinv2_base': 'base',
        'swinv2_large': 'large'
    }
    
    if model_name not in size_mapping:
        raise ValueError(f"不支持的SWIN模型: {model_name}")
    
    model_size = size_mapping[model_name]
    
    if use_multiscale:
        logger.info(f"创建多尺度SWIN {model_size.upper()} 模型")
        return MultiScaleSWINModel(
            num_classes=num_classes,
            pretrained=pretrained,
            model_size=model_size,
            pretrained_path=pretrained_path,
            **kwargs
        )
    else:
        logger.info(f"创建标准SWIN {model_size.upper()} 模型")
        return SWINFlowerModel(
            num_classes=num_classes,
            pretrained=pretrained,
            model_size=model_size,
            pretrained_path=pretrained_path,
            **kwargs
        )

def get_swin_model_info(model):
    """获取SWIN模型信息"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    info = {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'frozen_params': total_params - trainable_params,
        'trainable_ratio': trainable_params / total_params * 100
    }
    
    return info

if __name__ == "__main__":
    print("=== 测试修复的多尺度SWIN Transformer模型 ===")
    
    local_weight_path = 'swin_vit/model/swinv2_base_patch4_window8_256.pth'
    
    if os.path.exists(local_weight_path):
        print(f"找到本地权重文件: {local_weight_path}")
        try:
            model = get_swin_model(
                model_name='swinv2_base', 
                num_classes=100,
                pretrained=True,
                pretrained_path=local_weight_path,
                use_multiscale=True
            )
            
            info = get_swin_model_info(model)
            print(f"总参数量: {info['total_params']:,}")
            print(f"可训练参数量: {info['trainable_params']:,}")
            print(f"冻结参数量: {info['frozen_params']:,}")
            print(f"可训练参数比例: {info['trainable_ratio']:.2f}%")
            
            # 测试前向传播
            x = torch.randn(2, 3, 224, 224)
            output = model(x)
            print(f"输出形状: {output.shape}")
            print("多尺度模型测试成功！")
            
        except Exception as e:
            print(f"多尺度模型测试失败: {e}")
    else:
        print("使用torchvision预训练权重测试...")
        model = get_swin_model(
            model_name='swin_tiny', 
            num_classes=100,
            pretrained=True,
            use_multiscale=True
        )
        info = get_swin_model_info(model)
        print(f"总参数量: {info['total_params']:,}")
