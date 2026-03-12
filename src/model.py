# model.py - 升级到EfficientNet V2-L的完整版本
import torch
import torch.nn as nn
from torchvision import models

class FlowerClassificationModel(nn.Module):
    """
    花卉分类模型 - 基于EfficientNet-V2-L
    """
    def __init__(self, num_classes=100, pretrained=True, dropout_rate=0.4):
        super(FlowerClassificationModel, self).__init__()
        
        # 加载预训练EfficientNet-V2-L
        self.backbone = models.efficientnet_v2_l(pretrained=pretrained)
        
        # 修改分类器适应100类花卉
        in_features = self.backbone.classifier[1].in_features
        
        # 更强大的分类器适配更大的backbone
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(inplace=True),  # EfficientNet V2使用SiLU激活函数
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout_rate*0.5, inplace=True),
            nn.Linear(512, num_classes),
        )
        
        # 冻结策略（更智能的冻结）
        self._freeze_layers()
    
    def _freeze_layers(self):
        """智能冻结层 - 解冻更多层以适应V2-L的强大特征提取能力"""
        # 首先冻结所有层
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # 解冻分类器
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True
        
        # 解冻最后几个block（V2-L有更多的层，我们解冻更多）
        # EfficientNet V2-L的特征层结构不同，需要解冻更多层
        for i in range(5, len(self.backbone.features)):
            for param in self.backbone.features[i].parameters():
                param.requires_grad = True
        
        print(f"解冻了最后 {len(self.backbone.features) - 5} 个特征块")
    
    def unfreeze_all(self):
        """解冻所有层用于精细调优"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("所有层已解冻，进入精细调优阶段")
    
    def partial_unfreeze(self, unfreeze_ratio=0.5):
        """部分解冻层"""
        total_blocks = len(self.backbone.features)
        start_block = int(total_blocks * (1 - unfreeze_ratio))
        
        # 冻结所有层
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # 解冻后部分层
        for i in range(start_block, total_blocks):
            for param in self.backbone.features[i].parameters():
                param.requires_grad = True
        
        # 总是解冻分类器
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True
        
        print(f"解冻了最后 {total_blocks - start_block} 个特征块 (比例: {unfreeze_ratio})")
    
    def forward(self, x):
        return self.backbone(x)

class ProgressiveFlowerModel(nn.Module):
    """
    渐进式学习模型 - 更高级的版本，支持渐进式解冻
    """
    def __init__(self, num_classes=100, pretrained=True):
        super(ProgressiveFlowerModel, self).__init__()
        
        # 加载预训练EfficientNet-V2-L
        self.backbone = models.efficientnet_v2_l(pretrained=pretrained)
        
        # 保存原始分类器输入特征数
        in_features = self.backbone.classifier[1].in_features
        
        # 增强的分类器
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(512, num_classes),
        )
        
        # 初始冻结策略
        self.freeze_stage = 0
        self.apply_initial_freeze()
    
    def apply_initial_freeze(self):
        """初始冻结 - 只训练分类器"""
        # 冻结所有backbone层
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        
        # 解冻分类器
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True
        
        self.freeze_stage = 1
        print("阶段1: 只训练分类器")
    
    def unfreeze_next_stage(self):
        """解冻下一个阶段"""
        total_blocks = len(self.backbone.features)
        
        if self.freeze_stage == 1:
            # 解冻最后3个block
            start_block = total_blocks - 3
            for i in range(start_block, total_blocks):
                for param in self.backbone.features[i].parameters():
                    param.requires_grad = True
            self.freeze_stage = 2
            print("阶段2: 解冻最后3个特征块")
        
        elif self.freeze_stage == 2:
            # 解冻最后6个block
            start_block = total_blocks - 6
            for i in range(start_block, total_blocks):
                for param in self.backbone.features[i].parameters():
                    param.requires_grad = True
            self.freeze_stage = 3
            print("阶段3: 解冻最后6个特征块")
        
        elif self.freeze_stage == 3:
            # 解冻所有层
            for param in self.backbone.parameters():
                param.requires_grad = True
            self.freeze_stage = 4
            print("阶段4: 解冻所有层，精细调优")
        
        else:
            print("已经是最终阶段，所有层都已解冻")
    
    def forward(self, x):
        return self.backbone(x)

def get_model(model_name='efficientnet_v2_l', num_classes=100, pretrained=True, progressive=False):
    """
    获取模型的工厂函数
    """
    if model_name == 'efficientnet_b0':
        # 保持对旧版本的支持
        backbone = models.efficientnet_b0(pretrained=pretrained)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(512, num_classes),
        )
        return backbone
        
    elif model_name == 'efficientnet_v2_l':
        if progressive:
            return ProgressiveFlowerModel(num_classes=num_classes, pretrained=pretrained)
        else:
            return FlowerClassificationModel(num_classes=num_classes, pretrained=pretrained)
    
    elif model_name == 'efficientnet_v2_m':
        # 也支持V2-M中等版本
        backbone = models.efficientnet_v2_m(pretrained=pretrained)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(512, num_classes),
        )
        return backbone
    
    else:
        raise ValueError(f"不支持的模型: {model_name}")

# 测试代码
if __name__ == "__main__":
    print("=== 测试 EfficientNet-V2-L ===")
    model = get_model('efficientnet_v2_l', num_classes=100)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"冻结参数量: {total_params - trainable_params:,}")
    print(f"可训练参数比例: {trainable_params/total_params*100:.2f}%")
    
    # 测试前向传播
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(f"输出形状: {output.shape}")
    
    print("\n=== 测试渐进式模型 ===")
    progressive_model = get_model('efficientnet_v2_l', num_classes=100, progressive=True)
    
    # 测试渐进式解冻
    progressive_model.unfreeze_next_stage()
    progressive_model.unfreeze_next_stage()
