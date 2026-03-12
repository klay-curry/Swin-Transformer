# utils.py
import os
import json
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageFile
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from tqdm import tqdm
import pandas as pd
from datetime import datetime
import random
# 设置matplotlib中文字体（如果需要）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def setup_logger():
    """设置日志记录器"""
    # 创建diy_baseline目录下的logs目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)  # 上一级目录 (diy_baseline)
    log_dir = os.path.join(parent_dir, 'logs')
    
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f'training_{current_time}.log')
    
    # 创建logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # 避免重复添加handler
    if logger.handlers:
        logger.handlers.clear()
    
    # 文件handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加handler
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    logging.info(f"日志文件已创建: {log_file}")
    return logger

def create_output_directory(name='model'):
    """创建输出目录 - 直接保存在diy_baseline/model目录下"""
    # 获取当前文件所在目录 (code目录)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 获取上一级目录 (diy_baseline目录)
    parent_dir = os.path.dirname(current_dir)
     
    # 创建model目录
    model_dir = os.path.join(parent_dir, name)
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    logging.info(f"模型将直接保存在: {model_dir}")
    return model_dir

# 其他函数保持不变...
class EarlyStopping:
    """早停机制类"""
    
    def __init__(self, patience=10, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.early_stop = False
        self.counter = 0
        self.best_model_state = None
        self.best_epoch = 0
        
    def __call__(self, val_loss, model, epoch):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
            self.best_epoch = epoch
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            logging.info(f'早停计数器: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(model)
            self.best_epoch = epoch
            self.counter = 0
    
    def save_checkpoint(self, model):
        """保存最佳模型状态"""
        if self.restore_best_weights:
            self.best_model_state = model.state_dict().copy()
    
    def restore_model(self, model):
        """恢复最佳模型"""
        if self.restore_best_weights and self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
            logging.info(f'恢复最佳模型 (epoch {self.best_epoch})')

def plot_training_history(history, output_dir):
    """绘制训练历史图表"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('训练过程可视化', fontsize=16)
    
    # 损失曲线
    axes[0, 0].plot(history['train_loss'], label='训练损失', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='验证损失', linewidth=2)
    axes[0, 0].set_title('损失曲线')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[0, 1].plot(history['train_acc'], label='训练准确率', linewidth=2)
    axes[0, 1].plot(history['val_acc'], label='验证准确率', linewidth=2)
    axes[0, 1].set_title('准确率曲线')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 学习率曲线
    axes[1, 0].plot(history['learning_rate'], label='学习率', color='green', linewidth=2)
    axes[1, 0].set_title('学习率变化')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 训练/验证准确率对比
    epochs = range(1, len(history['train_acc']) + 1)
    axes[1, 1].plot(epochs, history['train_acc'], 'b-', label='训练准确率', alpha=0.7)
    axes[1, 1].plot(epochs, history['val_acc'], 'r-', label='验证准确率', alpha=0.7)
    axes[1, 1].fill_between(epochs, history['train_acc'], history['val_acc'], 
                           alpha=0.2, color='gray')
    axes[1, 1].set_title('训练 vs 验证准确率')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 保存历史数据
    with open(os.path.join(output_dir, 'training_history.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=4, ensure_ascii=False)
    
    logging.info(f"训练历史图表已保存到: {output_dir}")

def plot_confusion_matrix(y_true, y_pred, classes, output_dir, normalize=True):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title = '归一化混淆矩阵'
    else:
        fmt = 'd'
        title = '混淆矩阵'
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'shrink': 0.8})
    plt.title(title, fontsize=16)
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    filename = 'confusion_matrix_normalized.png' if normalize else 'confusion_matrix.png'
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info(f"混淆矩阵已保存到: {os.path.join(output_dir, filename)}")

def plot_roc_curve(y_true, y_prob, classes, output_dir, n_classes=None):
    """绘制ROC曲线"""
    if n_classes is None:
        n_classes = len(classes)
    
    # 确保 y_true 是整数数组
    y_true = np.array(y_true, dtype=int)
    y_prob = np.array(y_prob)
    
    # 检查数据有效性
    if len(y_true) == 0 or len(y_prob) == 0:
        logging.warning("无法绘制ROC曲线：标签或概率数据为空")
        return
    
    if y_prob.shape[1] != n_classes:
        logging.warning(f"无法绘制ROC曲线：概率维度 {y_prob.shape[1]} 与类别数 {n_classes} 不匹配")
        return
    
    # 为每个类别计算ROC曲线和AUC
    fpr = {}
    tpr = {}
    roc_auc = {}
    
    plt.figure(figsize=(10, 8))
    
    for i in range(n_classes):
        try:
            # 确保标签是二值化的
            y_true_binary = (y_true == i).astype(int)
            fpr[i], tpr[i], _ = roc_curve(y_true_binary, y_prob[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
            
            plt.plot(fpr[i], tpr[i], lw=2,
                    label=f'类别 {classes[i]} (AUC = {roc_auc[i]:.2f})')
        except Exception as e:
            logging.warning(f"计算类别 {classes[i]} 的ROC曲线时出错: {e}")
            continue
    
    # 如果没有成功计算任何ROC曲线，直接返回
    if not fpr:
        logging.warning("无法计算任何类别的ROC曲线")
        plt.close()
        return
    
    # 绘制对角线
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='随机分类器')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假正率 (False Positive Rate)')
    plt.ylabel('真正率 (True Positive Rate)')
    plt.title('多分类ROC曲线')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 计算并保存宏观平均AUC
    try:
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes) if i in fpr]))
        mean_tpr = np.zeros_like(all_fpr)
        count = 0
        
        for i in range(n_classes):
            if i in fpr:
                mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
                count += 1
        
        if count > 0:
            mean_tpr /= count
            macro_auc = auc(all_fpr, mean_tpr)
            
            logging.info(f"宏观平均AUC: {macro_auc:.4f}")
            
            # 保存AUC数据
            auc_data = {
                'macro_auc': macro_auc,
                'class_auc': {classes[i]: roc_auc[i] for i in range(n_classes) if i in roc_auc}
            }
            
            with open(os.path.join(output_dir, 'auc_scores.json'), 'w', encoding='utf-8') as f:
                json.dump(auc_data, f, indent=4, ensure_ascii=False)
        else:
            logging.warning("无法计算宏观平均AUC")
    except Exception as e:
        logging.warning(f"计算宏观平均AUC时出错: {e}")
    
    logging.info(f"ROC曲线和AUC数据已保存到: {output_dir}")

def plot_class_distribution(labels, class_names, output_dir):
    """绘制类别分布图"""
    unique, counts = np.unique(labels, return_counts=True)
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(unique)), counts, color='skyblue', alpha=0.7)
    plt.xlabel('类别')
    plt.ylabel('样本数量')
    plt.title('类别分布')
    plt.xticks(range(len(unique)), [class_names[i] for i in unique], rotation=45)
    
    # 在柱状图上显示数量
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'class_distribution.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info("类别分布图已保存")

def save_classification_report(y_true, y_pred, classes, output_dir):
    """保存分类报告"""
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    
    # 保存为JSON
    with open(os.path.join(output_dir, 'classification_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
    
    # 保存为CSV
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(os.path.join(output_dir, 'classification_report.csv'), 
                     encoding='utf-8-sig')
    
    # 打印主要指标
    accuracy = report['accuracy']
    macro_avg = report['macro avg']
    weighted_avg = report['weighted avg']
    
    logging.info(f"分类准确率: {accuracy:.4f}")
    logging.info(f"宏平均 F1-score: {macro_avg['f1-score']:.4f}")
    logging.info(f"加权平均 F1-score: {weighted_avg['f1-score']:.4f}")
    
    return report

def visualize_predictions(model, dataloader, classes, device, output_dir, num_images=8):
    """可视化模型预测结果"""
    model.eval()
    images_shown = 0
    
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    axes = axes.ravel()
    
    with torch.no_grad():
        for images, labels in dataloader:
            if images_shown >= num_images:
                break
                
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            probabilities = F.softmax(outputs, dim=1)
            
            for i in range(min(images.size(0), num_images - images_shown)):
                # 反标准化图像
                img = images[i].cpu().numpy().transpose((1, 2, 0))
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = std * img + mean
                img = np.clip(img, 0, 1)
                
                true_label = classes[labels[i].item()]
                pred_label = classes[preds[i].item()]
                confidence = probabilities[i][preds[i]].item()
                
                # 显示图像
                axes[images_shown].imshow(img)
                axes[images_shown].set_title(f'真实: {true_label}\n预测: {pred_label}\n置信度: {confidence:.2f}',
                                           color='green' if true_label == pred_label else 'red')
                axes[images_shown].axis('off')
                
                images_shown += 1
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'prediction_examples.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info(f"预测示例图已保存，展示了 {images_shown} 张图像")

def save_checkpoint(state, filename, is_best=False, best_filename=None):
    """保存模型检查点"""
    torch.save(state, filename)
    if is_best and best_filename:
        torch.save(state, best_filename)
        logging.info(f"最佳模型已保存: {best_filename}")

def load_checkpoint(filename, model, optimizer=None, scheduler=None):
    """加载模型检查点"""
    checkpoint = torch.load(filename, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    logging.info(f"检查点已加载: {filename}")
    return checkpoint

def count_parameters(model):
    """计算模型参数数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logging.info(f"总参数数量: {total_params:,}")
    logging.info(f"可训练参数数量: {trainable_params:,}")
    
    return total_params, trainable_params

def check_image_integrity(image_paths):
    """检查图像完整性"""
    valid_paths = []
    corrupted_paths = []
    
    for img_path in tqdm(image_paths, desc="检查图像完整性"):
        if not os.path.exists(img_path):
            logging.warning(f"图像不存在: {img_path}")
            corrupted_paths.append(img_path)
            continue
        
        try:
            with Image.open(img_path) as img:
                img.verify()
            # 再次打开并尝试转换
            with Image.open(img_path) as img:
                img = img.convert('RGB')
            valid_paths.append(img_path)
        except (IOError, SyntaxError, Exception) as e:
            logging.warning(f"损坏的图像: {img_path}, 错误: {str(e)}")
            corrupted_paths.append(img_path)
    
    logging.info(f"有效图像: {len(valid_paths)}, 损坏图像: {len(corrupted_paths)}")
    
    # 保存损坏图像列表到diy_baseline/logs目录
    if corrupted_paths:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)
        log_dir = os.path.join(parent_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        
        with open(os.path.join(log_dir, 'corrupted_images.txt'), 'w', encoding='utf-8') as f:
            for img in corrupted_paths:
                f.write(f"{img}\n")
        logging.info(f"损坏图像列表已保存到: {os.path.join(log_dir, 'corrupted_images.txt')}")
    
    return valid_paths, corrupted_paths
# utils.py 中添加/修改以下函数

def setup_environment(seed=42, deterministic=True):
    """
    设置训练环境以确保可复现性
    
    参数:
        seed: 随机种子
        deterministic: 是否使用确定性算法（可能会影响性能）
    """
    # 设置Python、NumPy、PyTorch的随机种子
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        # 使用确定性算法
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # 允许使用非确定性算法以获得更好的性能
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    
    # 设置环境变量（可选）
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    logging.info(f"环境设置完成 - 种子: {seed}, 确定性: {deterministic}")


def worker_init_fn(worker_id):
    """数据加载器工作进程初始化函数"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def get_worker_init_fn(seed=42):
    """获取数据加载器工作进程初始化函数"""
    # 在外部设置全局种子，worker_init_fn内部使用torch.initial_seed()
    return worker_init_fn
def mixup_data(x, y, alpha=1.0, use_cuda=True):
    """MixUp数据增强"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam
def cutmix_data(x, y, alpha=1.0):
    """CutMix数据增强"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).cuda() if torch.cuda.is_available() else torch.randperm(batch_size)
    # 生成裁剪区域
    W, H = x.size()[2], x.size()[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    mixed_x = x.clone()
    mixed_x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam
def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
def monitor_gradients(model, epoch):
    """监控梯度流动"""
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    logging.info(f'Epoch {epoch}: 梯度范数: {total_norm:.6f}')
    return total_norm
def load_checkpoint_for_resume(checkpoint_path, model, optimizer=None, scheduler=None):
    """
    加载检查点以恢复训练
    """
    logger = logging.getLogger(__name__)
    
    if not os.path.exists(checkpoint_path):
        logger.error(f"检查点文件不存在: {checkpoint_path}")
        return None
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        logger.info(f"成功加载检查点: {checkpoint_path}")
        
        # 恢复模型状态
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("模型状态已恢复")
        
        # 恢复优化器状态
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logger.info("优化器状态已恢复")
        
        # 恢复学习率调度器状态
        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            logger.info("学习率调度器状态已恢复")
        
        # 返回训练状态信息
        resume_info = {
            'start_epoch': checkpoint['epoch'] + 1,  # 从下一轮开始
            'best_val_acc': checkpoint.get('best_val_acc', 0.0),
            'history': checkpoint.get('history', {}),
            'config': checkpoint.get('config', {})
        }
        
        logger.info(f"将从第 {resume_info['start_epoch']} 轮继续训练")
        logger.info(f"之前最佳验证准确率: {resume_info['best_val_acc']:.4f}")
        
        return resume_info
        
    except Exception as e:
        logger.error(f"加载检查点失败: {e}")
        return None

def find_latest_checkpoint(output_dir):
    """
    自动查找最新的检查点文件
    """
    checkpoint_files = []
    
    # 查找所有检查点文件
    for file in os.listdir(output_dir):
        if file.startswith('checkpoint_epoch_') and file.endswith('.pth'):
            checkpoint_files.append(file)
    
    if not checkpoint_files:
        return None
    
    # 按epoch编号排序
    checkpoint_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
    
    # 返回最新的检查点
    latest_checkpoint = os.path.join(output_dir, checkpoint_files[-1])
    return latest_checkpoint

