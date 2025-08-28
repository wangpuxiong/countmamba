import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torch.utils.tensorboard.writer import SummaryWriter
import torch.optim.lr_scheduler as lr_scheduler
from torch.amp.grad_scaler import GradScaler
from torch.utils.checkpoint import checkpoint

import os
import json
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import logging
from datetime import datetime
from typing import Optional, Dict, Union, Tuple, Any, cast
import io
import random
import gc
import re
import yaml
from pathlib import Path

# 导入HLNet模型
from hlnet import CountingModels
from data_utils import SynchronizedTransform

def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config(config_path: str = "hlnet_config_mtc.yaml") -> Any:
    """
    加载配置文件，支持环境变量解析
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        解析后的配置字典
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    # 环境变量解析函数
    def resolve_env_vars(path_str):
        """解析路径中的环境变量"""
        if not isinstance(path_str, str):
            return path_str
            
        def replace_env_var(match):
            var_content = match.group(1)
            if ':' in var_content:
                var_name, default_value = var_content.split(':', 1)
                return os.getenv(var_name, default_value)
            else:
                return os.getenv(var_content, match.group(0))
        
        return re.sub(r'\$\{([^}]+)\}', replace_env_var, path_str)
    
    # 递归解析配置中的所有环境变量
    def resolve_config_env_vars(config_dict):
        if isinstance(config_dict, dict):
            return {k: resolve_config_env_vars(v) for k, v in config_dict.items()}
        elif isinstance(config_dict, list):
            return [resolve_config_env_vars(item) for item in config_dict]
        elif isinstance(config_dict, str):
            return resolve_env_vars(config_dict)
        else:
            return config_dict
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return resolve_config_env_vars(config)

class OptimizedDataTypeManager:
    """
    🔧 核心修复1: 统一数据类型管理器
    解决预测值格式不一致的问题，确保所有数据流的一致性
    """
    
    @staticmethod
    def ensure_tensor(data: Union[torch.Tensor, np.ndarray, float, int, None], 
                     device: Optional[torch.device] = None, 
                     dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        确保数据为tensor格式
        
        Args:
            data: 输入数据
            device: 目标设备
            dtype: 数据类型
            
        Returns:
            转换后的tensor
        """
        if data is None:
            return torch.tensor(0.0, device=device, dtype=dtype)
        
        if isinstance(data, torch.Tensor):
            result = data.to(device=device, dtype=dtype) if device else data.to(dtype=dtype)
        elif isinstance(data, np.ndarray):
            result = torch.from_numpy(data).to(device=device, dtype=dtype)
        elif isinstance(data, (int, float)):
            result = torch.tensor(data, device=device, dtype=dtype)
        else:
            result = torch.tensor(float(data), device=device, dtype=dtype)
        
        return result
    
    @staticmethod
    def compute_count_from_density(density_map: Union[torch.Tensor, np.ndarray, None], 
                                  device: Optional[torch.device] = None) -> torch.Tensor:
        """
        从密度图计算计数值，统一处理逻辑
        
        Args:
            density_map: 密度图
            device: 目标设备
            
        Returns:
            计数值tensor
        """
        if density_map is None:
            return torch.tensor(0.0, device=device, dtype=torch.float32)
        
        # 转换为tensor
        if isinstance(density_map, np.ndarray):
            density_tensor = torch.from_numpy(density_map).to(device=device, dtype=torch.float32)
        else:
            density_tensor = density_map.to(device=device, dtype=torch.float32)
        
        # 根据维度计算总和
        if density_tensor.dim() == 4:  # [B, C, H, W]
            count = torch.sum(density_tensor, dim=[1, 2, 3])
        elif density_tensor.dim() == 3:  # [B, H, W]
            count = torch.sum(density_tensor, dim=[1, 2])
        elif density_tensor.dim() == 2:  # [H, W]
            count = torch.sum(density_tensor)
            if count.dim() == 0:
                count = count.unsqueeze(0)
        else:
            count = torch.sum(density_tensor)
            if count.dim() == 0:
                count = count.unsqueeze(0)
        
        return count

class RobustGradientManager:
    """
    🔧 核心修复2: 鲁棒梯度管理器
    解决梯度监控死循环风险，简化梯度处理逻辑
    """
    
    def __init__(self, config: Dict):
        self.config = config.get('training', {}).get('gradient_clipping', {})
        
        # 从配置读取参数，避免硬编码
        self.global_max_norm = self.config.get('global_max_norm', 5.0)
        self.log_frequency = self.config.get('log_frequency', 50)
        self.warmup_steps = self.config.get('warmup_steps', 1000)
        
        # 模块特定配置
        self.module_configs = self.config.get('module_clip_ranges', {})
        
        # 内部状态
        self.step_count = 0
        self.gradient_history = []
        self.max_history_length = 100
        
        logging.info(f"🔧 鲁棒梯度管理器初始化完成:")
        logging.info(f"   - 全局最大范数: {self.global_max_norm}")
        logging.info(f"   - 日志频率: {self.log_frequency}")
        logging.info(f"   - 预热步数: {self.warmup_steps}")
    
    def process_gradients(self, model: nn.Module, 
                         logger: Optional[SummaryWriter] = None, 
                         step: Optional[int] = None) -> Tuple[bool, float]:
        """
        处理模型梯度，统一管理所有梯度相关操作
        
        Args:
            model: 模型
            logger: 日志记录器
            step: 当前步数
            
        Returns:
            (梯度是否健康, 梯度范数)
        """
        self.step_count += 1
        
        # 1. 收集有梯度的参数
        params_with_grad = [p for p in model.parameters() if p.grad is not None]
        if not params_with_grad:
            return True, 0.0
        
        # 2. 异常梯度检测
        gradient_health = self._check_gradient_health(params_with_grad)
        if not gradient_health['is_healthy']:
            self._handle_unhealthy_gradients(params_with_grad, gradient_health)
            return False, 0.0
        
        # 3. 计算梯度范数
        total_norm = self._compute_gradient_norm(params_with_grad)
        
        # 4. 动态梯度裁剪
        clipped_norm = self._apply_gradient_clipping(params_with_grad, total_norm)
        
        # 5. 模块特定梯度处理
        self._apply_module_specific_clipping(model)
        
        # 6. 记录梯度信息
        self._record_gradient_metrics(total_norm, clipped_norm, logger, step)
        
        return True, clipped_norm
    
    def _check_gradient_health(self, params_with_grad) -> Dict[str, Any]:
        """检查梯度健康状态"""
        health_report = {
            'is_healthy': True,
            'issues': [],
            'nan_count': 0,
            'inf_count': 0,
            'zero_count': 0
        }
        
        for param in params_with_grad:
            if torch.isnan(param.grad).any():
                health_report['nan_count'] += 1
                health_report['issues'].append('nan_gradient')
            
            if torch.isinf(param.grad).any():
                health_report['inf_count'] += 1
                health_report['issues'].append('inf_gradient')
            
            if torch.norm(param.grad) == 0:
                health_report['zero_count'] += 1
        
        # 判断是否健康
        if health_report['nan_count'] > 0 or health_report['inf_count'] > 0:
            health_report['is_healthy'] = False
        
        return health_report
    
    def _handle_unhealthy_gradients(self, params_with_grad, health_report):
        """处理不健康的梯度"""
        logging.warning(f"🚨 检测到不健康梯度: {health_report['issues']}")
        logging.warning(f"   NaN数量: {health_report['nan_count']}")
        logging.warning(f"   Inf数量: {health_report['inf_count']}")
        
        # 清零异常梯度
        for param in params_with_grad:
            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                param.grad.zero_()
    
    def _compute_gradient_norm(self, params_with_grad) -> float:
        """计算梯度范数"""
        total_norm = torch.norm(
            torch.stack([torch.norm(p.grad.detach(), 2) for p in params_with_grad]), 2
        )
        return total_norm.item()
    
    def _apply_gradient_clipping(self, params_with_grad, total_norm: float) -> float:
        """应用梯度裁剪"""
        # 动态调整裁剪阈值
        if self.step_count < self.warmup_steps:
            clip_threshold = self.global_max_norm * 0.5
        else:
            clip_threshold = self.global_max_norm
        
        if total_norm > clip_threshold:
            clip_coef = clip_threshold / (total_norm + 1e-6)
            for param in params_with_grad:
                param.grad.data.mul_(clip_coef)
            return clip_threshold
        else:
            return total_norm
    
    def _apply_module_specific_clipping(self, model: nn.Module):
        """应用模块特定的梯度裁剪"""
        if not self.module_configs:
            return
        
        for name, module in model.named_modules():
            for module_pattern, clip_range in self.module_configs.items():
                if module_pattern in name and hasattr(module, 'parameters'):
                    for param in module.parameters():
                        if param.grad is not None and isinstance(clip_range, list) and len(clip_range) == 2:
                            param.grad.data.clamp_(clip_range[0], clip_range[1])
    
    def _record_gradient_metrics(self, original_norm: float, clipped_norm: float, 
                                logger: Optional[SummaryWriter], step: Optional[int]):
        """记录梯度指标"""
        # 更新历史记录
        self.gradient_history.append(clipped_norm)
        if len(self.gradient_history) > self.max_history_length:
            self.gradient_history.pop(0)
        
        # 记录到tensorboard
        if logger and step and step % self.log_frequency == 0:
            logger.add_scalar('Gradients/Original_Norm', original_norm, step)
            logger.add_scalar('Gradients/Clipped_Norm', clipped_norm, step)
            logger.add_scalar('Gradients/Clip_Threshold', self.global_max_norm, step)
        
        # 定期日志输出
        if step and step % self.log_frequency == 0:
            avg_norm = np.mean(self.gradient_history[-10:]) if len(self.gradient_history) >= 10 else clipped_norm
            logging.info(f"🔍 步骤 {step}: 梯度范数={original_norm:.6f}, "
                        f"裁剪后={clipped_norm:.6f}, 10步平均={avg_norm:.6f}")

class MemoryOptimizedHLNet(CountingModels):
    """
    🔧 核心修复3: 内存优化HLNet
    简化内存管理，避免过度优化导致的复杂性
    """
    
    def __init__(self, config: Dict, **kwargs):
        # 🔧 配置化修复：确保config正确传递给父类CountingModels
        super().__init__(config=config, **kwargs)
        self.config = config
        self.use_checkpoint = config.get('model', {}).get('use_checkpoint', False)
        
        # 🔧 读取细粒度checkpoint配置
        checkpoint_config = config.get('model', {}).get('checkpoint_config', {})
        self.use_fusion_checkpoint = checkpoint_config.get('use_fusion_checkpoint', False)
        self.preserve_rng_state = checkpoint_config.get('preserve_rng_state', True)
        self.use_reentrant = checkpoint_config.get('use_reentrant', False)
        
        if self.use_checkpoint:
            logging.info("✅ 启用梯度检查点进行内存优化")
            logging.info(f"   融合模块检查点: {'启用' if self.use_fusion_checkpoint else '禁用'}")
            logging.info(f"   RNG状态保持: {'启用' if self.preserve_rng_state else '禁用'}")
            logging.info(f"   重入式模式: {'启用' if self.use_reentrant else '禁用'}")
    
    def forward(self, x, is_normalize=True):
        """优化的前向传播"""
        if self.use_checkpoint and self.training:
            # 使用梯度检查点节省内存
            return self._forward_with_checkpoint(x, is_normalize)
        else:
            return super().forward(x, is_normalize)
    
    def _forward_with_checkpoint(self, x, is_normalize=True):
        """带检查点的前向传播"""
        try:
            # 🔧 关键修复：检查MSSG模块是否被禁用
            if self.mssg_encoder is None:
                logging.info("🚫 MSSG模块已禁用，跳过检查点，使用标准前向传播")
                return super().forward(x, is_normalize)
            
            # 分阶段检查点
            def mssg_forward(x_input):
                # 双重安全检查
                if self.mssg_encoder is None:
                    logging.warning("🚨 MSSG模块在检查点中为None，返回空特征")
                    B, C, H, W = x_input.shape
                    device, dtype = x_input.device, x_input.dtype
                    # 返回符合接口的空特征
                    empty_feat = torch.zeros((B, H//8, W//8, 128), device=device, dtype=dtype)
                    return empty_feat, empty_feat, empty_feat, empty_feat
                return self.mssg_encoder(x_input)
            
            def cnn_forward(x_input):
                return self.encoder_local(x_input)
            
            def fusion_forward(*args):
                # 更安全的参数解包方式
                if len(args) == 2:
                    global_feats, local_feats = args
                else:
                    # 处理参数解包异常情况
                    logging.warning("🔧 Checkpoint参数异常，使用备用解包方式")
                    return self.fusion(args[0], args[1])
                return self.fusion(global_feats, local_feats)
            
            # 🔧 修复检查点使用方式
            try:
                mssg_result = checkpoint(mssg_forward, x, 
                                       use_reentrant=self.use_reentrant, 
                                       preserve_rng_state=self.preserve_rng_state)
                FH, FV, FD, FA = mssg_result if mssg_result is not None else (None, None, None, None)
                
                Flocal = checkpoint(cnn_forward, x, 
                                  use_reentrant=self.use_reentrant, 
                                  preserve_rng_state=self.preserve_rng_state)
                
                global_features = [FH, FV, FD, FA]
                # ⚠️ 关键修复：根据配置决定是否对融合模块使用checkpoint
                if self.use_fusion_checkpoint:
                    logging.debug("🔧 对融合模块使用检查点")
                    Ffused = checkpoint(fusion_forward, global_features, Flocal, 
                                      use_reentrant=self.use_reentrant, 
                                      preserve_rng_state=self.preserve_rng_state)
                else:
                    logging.debug("🔧 融合模块跳过检查点（避免_StopRecomputationError）")
                    Ffused = self.fusion(global_features, Flocal)
            except Exception as checkpoint_error:
                logging.warning(f"🔧 检查点执行失败，回退到标准前向传播: {checkpoint_error}")
                # 🔧 安全的回退逻辑：检查模块状态
                if self.mssg_encoder is not None:
                    mssg_result = self.mssg_encoder(x)
                    FH, FV, FD, FA = mssg_result if mssg_result is not None else (None, None, None, None)
                else:
                    logging.info("🚫 MSSG模块已禁用，使用空特征")
                    FH, FV, FD, FA = (None, None, None, None)
                
                Flocal = self.encoder_local(x)
                global_features = [FH, FV, FD, FA]
                Ffused = self.fusion(global_features, Flocal)
            
            # 后续步骤不使用检查点，避免过度复杂化
            seg_map = self.segmentation(Ffused)
            reduc_density_map = Ffused * seg_map
            density_map = self.counter(reduc_density_map)
            
            if is_normalize:
                B, C, H, W = x.shape
                density_map = self.normalizer(density_map, H, W, self.input_size, self.output_stride)
            
            return density_map, seg_map
            
        except Exception as e:
            logging.warning(f"梯度检查点失败，回退到标准前向传播: {e}")
            return super().forward(x, is_normalize)

class UnifiedHLNetLoss(nn.Module):
    """
    🔧 核心修复4: 统一HLNet损失函数
    解决损失计算中的数据类型不一致问题
    """
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config.get('loss', {})
        
        # 从配置读取权重，避免硬编码
        self.count_loss_weight = self.config.get('count_loss_weight', 1.0)
        self.density_loss_weight = self.config.get('density_loss_weight', 0.5)
        self.seg_loss_weight = self.config.get('seg_loss_weight', 0.1)
        
        # 损失类型配置
        self.count_loss_type = self.config.get('count_loss_type', 'l1')
        self.use_robust_loss = self.config.get('use_robust_loss', True)
        self.debug_mode = self.config.get('debug_mode', False)
        
        # 数据类型管理器
        self.dtype_manager = OptimizedDataTypeManager()
        
        logging.info(f"🔧 统一HLNet损失函数初始化:")
        logging.info(f"   - 计数损失权重: {self.count_loss_weight}")
        logging.info(f"   - 密度损失权重: {self.density_loss_weight}")
        logging.info(f"   - 分割损失权重: {self.seg_loss_weight}")
        logging.info(f"   - 损失类型: {self.count_loss_type}")
        logging.info(f"   - 使用鲁棒损失: {self.use_robust_loss}")
    
    def forward(self, predictions: Union[Tuple, Dict], targets: Dict, **kwargs) -> Tuple[torch.Tensor, Dict]:
        """
        统一的损失计算逻辑
        
        Args:
            predictions: 模型预测结果
            targets: 真实标签
            
        Returns:
            (总损失, 损失详情字典)
        """
        # 🔧 修复：从预测或目标中获取设备信息，而不是从损失函数参数
        if isinstance(predictions, tuple) and predictions[0] is not None:
            device = predictions[0].device
        elif isinstance(predictions, dict) and 'density_map' in predictions:
            device = predictions['density_map'].device
        elif isinstance(targets['count'], torch.Tensor):
            device = targets['count'].device
        else:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 1. 统一解析预测结果
        pred_density, pred_seg = self._parse_predictions(predictions, device)
        
        # 2. 统一解析目标
        gt_count = self.dtype_manager.ensure_tensor(targets['count'], device)
        gt_density = targets.get('density_map')
        if gt_density is not None:
            gt_density = self.dtype_manager.ensure_tensor(gt_density, device)
        
        # 3. 计算预测计数
        pred_count = self.dtype_manager.compute_count_from_density(pred_density, device)
        
        # 4. 确保形状匹配
        pred_count, gt_count = self._ensure_shape_compatibility(pred_count, gt_count)
        
        # 5. 计算各项损失
        count_loss = self._compute_count_loss(pred_count, gt_count)
        density_loss = self._compute_density_loss(pred_density, gt_density)
        seg_loss = self._compute_segmentation_loss(pred_seg)
        
        # 6. 组合总损失
        # total_loss = (self.count_loss_weight * count_loss + 
        #              self.density_loss_weight * density_loss + 
        #              self.seg_loss_weight * seg_loss)
        total_loss = (self.density_loss_weight * density_loss + 
                    self.seg_loss_weight * seg_loss)             
        loss_dict = {
            'count_loss': count_loss,
            'density_loss': density_loss,
            'seg_loss': seg_loss,
            'total_loss': total_loss
        }
        
        if self.debug_mode:
            self._debug_log_losses(pred_count, gt_count, loss_dict)
        
        return total_loss, loss_dict
    
    def _parse_predictions(self, predictions: Union[Tuple, Dict], device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """解析预测结果"""
        if isinstance(predictions, tuple):
            pred_density = self.dtype_manager.ensure_tensor(predictions[0], device) if predictions[0] is not None else None
            pred_seg = self.dtype_manager.ensure_tensor(predictions[1], device) if len(predictions) > 1 and predictions[1] is not None else None
        elif isinstance(predictions, dict):
            pred_density = self.dtype_manager.ensure_tensor(predictions.get('density_map'), device)
            pred_seg = self.dtype_manager.ensure_tensor(predictions.get('seg_map'), device)
        else:
            raise ValueError(f"不支持的预测格式: {type(predictions)}")
        
        return pred_density, pred_seg
    
    def _ensure_shape_compatibility(self, pred_count: torch.Tensor, gt_count: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """确保预测和真实计数的形状兼容"""
        # 展平为1D
        pred_flat = pred_count.view(-1)
        gt_flat = gt_count.view(-1)
        
        # 确保长度一致
        min_len = min(pred_flat.size(0), gt_flat.size(0))
        if min_len > 0:
            pred_flat = pred_flat[:min_len]
            gt_flat = gt_flat[:min_len]
        else:
            # 如果长度为0，创建默认张量
            device = pred_count.device if pred_count.numel() > 0 else gt_count.device
            pred_flat = torch.tensor([0.0], device=device, dtype=torch.float32)
            gt_flat = torch.tensor([0.0], device=device, dtype=torch.float32)
        
        return pred_flat, gt_flat
    
    def _compute_count_loss(self, pred_count: torch.Tensor, gt_count: torch.Tensor) -> torch.Tensor:
        """计算计数损失"""
        if pred_count.numel() == 0 or gt_count.numel() == 0:
            return torch.tensor(0.0, device=pred_count.device, requires_grad=True)
        
        if self.count_loss_type == 'l1':
            return nn.functional.l1_loss(pred_count, gt_count)
        elif self.count_loss_type == 'l2':
            return nn.functional.mse_loss(pred_count, gt_count)
        elif self.count_loss_type == 'smooth_l1':
            return nn.functional.smooth_l1_loss(pred_count, gt_count)
        elif self.count_loss_type == 'huber':
            delta = self.config.get('huber_delta', 1.0)
            return nn.functional.huber_loss(pred_count, gt_count, delta=delta)
        else:
            # 默认使用L1损失
            return nn.functional.l1_loss(pred_count, gt_count)
    
    def _compute_density_loss(self, pred_density: Optional[torch.Tensor], gt_density: Optional[torch.Tensor]) -> torch.Tensor:
        """计算密度损失"""
        if pred_density is None or gt_density is None:
            return torch.tensor(0.0, device=pred_density.device if pred_density is not None else torch.device('cpu'))
        
        # 类型断言 - 此时gt_density已确保不为None
        assert gt_density is not None
        
        # 形状匹配
        if pred_density.shape != gt_density.shape:
            if pred_density.dim() > gt_density.dim():
                pred_density = torch.mean(pred_density, dim=1, keepdim=True)
            
            if pred_density.shape[2:] != gt_density.shape[2:]:
                gt_density = nn.functional.interpolate(
                    gt_density, 
                    size=pred_density.shape[2:], 
                    mode='bilinear', 
                    align_corners=False
                )
        
        return nn.functional.mse_loss(pred_density, cast(torch.Tensor, gt_density))
    
    def _compute_segmentation_loss(self, pred_seg: Optional[torch.Tensor]) -> torch.Tensor:
        """计算分割损失"""
        if pred_seg is None or self.seg_loss_weight == 0:
            return torch.tensor(0.0, device=pred_seg.device if pred_seg is not None else torch.device('cpu'))
        
        # 简单的分割一致性损失
        seg_mean = torch.mean(pred_seg)
        target_mean = torch.tensor(0.5, device=pred_seg.device)
        return nn.functional.mse_loss(seg_mean, target_mean)
    
    def _debug_log_losses(self, pred_count: torch.Tensor, gt_count: torch.Tensor, loss_dict: Dict):
        """调试日志"""
        logging.debug(f"损失调试信息:")
        logging.debug(f"  预测计数: {pred_count.detach().cpu().numpy()}")
        logging.debug(f"  真实计数: {gt_count.detach().cpu().numpy()}")
        for key, value in loss_dict.items():
            if isinstance(value, torch.Tensor):
                logging.debug(f"  {key}: {value.item():.6f}")

class SimplifiedTrainingMonitor:
    """
    🔧 核心修复5: 简化训练监控器
    解决过度复杂的诊断系统导致的性能问题
    """
    
    def __init__(self, config: Dict):
        self.config = config.get('diagnostics', {})
        self.enabled = self.config.get('enabled', True)
        
        if not self.enabled:
            return
        
        # 从配置读取参数
        self.window_size = self.config.get('window_size', 10)
        self.stagnation_threshold = self.config.get('stagnation_threshold', 0.001)
        self.oscillation_threshold = self.config.get('oscillation_threshold', 0.1)
        
        # 简化状态跟踪
        self.val_losses = []
        self.train_losses = []
        self.learning_rates = []
        
        logging.info(f"🔧 简化训练监控器初始化: 启用={self.enabled}")
    
    def update(self, train_loss: float, val_loss: float, lr: float):
        """更新监控指标"""
        if not self.enabled:
            return
        
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.learning_rates.append(lr)
        
        # 保持窗口大小
        max_length = self.window_size * 2
        if len(self.val_losses) > max_length:
            self.val_losses = self.val_losses[-max_length:]
            self.train_losses = self.train_losses[-max_length:]
            self.learning_rates = self.learning_rates[-max_length:]
    
    def get_simple_diagnosis(self, epoch: int) -> Dict[str, Any]:
        """获取简化的诊断结果"""
        if not self.enabled or len(self.val_losses) < self.window_size:
            return {"status": "insufficient_data", "recommendations": []}
        
        recent_val_losses = self.val_losses[-self.window_size:]
        recent_train_losses = self.train_losses[-self.window_size:]
        
        diagnosis = {
            "epoch": epoch,
            "status": "healthy",
            "issues": [],
            "recommendations": []
        }
        
        # 简单的停滞检测
        val_loss_change = abs(recent_val_losses[-1] - recent_val_losses[0])
        if val_loss_change < self.stagnation_threshold:
            diagnosis["issues"].append("potential_stagnation")
            diagnosis["recommendations"].append("考虑调整学习率或检查数据质量")
        
        # 简单的过拟合检测
        if len(recent_val_losses) >= 3:
            train_trend = np.mean(recent_train_losses[-3:]) - np.mean(recent_train_losses[:3])
            val_trend = np.mean(recent_val_losses[-3:]) - np.mean(recent_val_losses[:3])
            
            if train_trend < -0.01 and val_trend > 0.01:
                diagnosis["issues"].append("potential_overfitting")
                diagnosis["recommendations"].append("考虑增加正则化")
        
        if diagnosis["issues"]:
            diagnosis["status"] = "needs_attention"
        
        return diagnosis

class PlantCountingDataset(Dataset):
    """
    🔧 优化的植物计数数据集
    简化数据加载逻辑，提高稳定性
    """
    
    def __init__(self, image_dir: str, annotation_file: str, transform: SynchronizedTransform, 
                 load_density_map: bool = False):
        self.image_dir = Path(image_dir)
        self.annotation_file = Path(annotation_file)
        self.transform = transform
        self.load_density_map = load_density_map
        
        # 加载标注
        self.annotations = self._load_annotations()
        self.image_names = list(self.annotations.keys())
        
        logging.info(f"📚 数据集加载完成: {len(self.image_names)} 个样本")
    
    def _load_annotations(self) -> Dict:
        """加载标注文件"""
        if not self.annotation_file.exists():
            raise FileNotFoundError(f"标注文件不存在: {self.annotation_file}")
        
        file_extension = self.annotation_file.suffix.lower()
        
        if file_extension == '.json':
            return self._load_json_annotations()
        elif file_extension == '.txt':
            return self._load_txt_annotations()
        else:
            raise ValueError(f"不支持的标注文件格式: {file_extension}")
    
    def _load_json_annotations(self) -> Dict:
        """加载JSON标注"""
        with open(self.annotation_file, 'r', encoding='utf-8') as f:
            annotations = json.load(f)
        
        if not isinstance(annotations, dict):
            raise ValueError("JSON标注必须是字典格式")
        
        return annotations
    
    def _load_txt_annotations(self) -> Dict:
        """加载TXT标注"""
        annotations = {}
        
        with open(self.annotation_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                # 处理WEC2格式：/train/images/xxx.JPG    /train/labels/xxx.xml
                parts = line.split('\t')
                if len(parts) >= 2:
                    image_path = parts[0].strip()
                    label_path = parts[1].strip()
                    
                    # 🔧 修复：提取文件名而不是使用完整路径
                    image_name = Path(image_path).name
                    
                    # 🔧 修复：解析XML文件获取真实计数
                    actual_xml_path = self._resolve_xml_path(label_path)
                    count = self._parse_xml_count(actual_xml_path)
                    
                    annotations[image_name] = {
                        'count': count,
                        'points': [],
                        'crop_type': 'wheat'
                    }
                else:
                    # 简单处理：假设每行是一个图像文件名，计数为1
                    image_name = Path(parts[0]).name
                    count = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
                    
                    annotations[image_name] = {
                        'count': count,
                        'points': [],
                        'crop_type': 'wheat'
                    }
        
        return annotations
    
    def _resolve_xml_path(self, relative_xml_path: str) -> str:
        """解析XML文件的实际路径"""
        # 将相对路径转换为基于数据集根目录的绝对路径
        xml_filename = Path(relative_xml_path).name
        
        # 根据图像目录推断标签目录
        if 'train' in str(self.image_dir):
            xml_dir = self.image_dir.parent / 'labels'
        elif 'val' in str(self.image_dir):
            xml_dir = self.image_dir.parent / 'labels'
        else:
            # 尝试在同级labels目录查找
            xml_dir = self.image_dir.parent / 'labels'
        
        return str(xml_dir / xml_filename)
    
    def _parse_xml_count(self, xml_path: str) -> int:
        """解析XML文件获取对象计数"""
        try:
            if not Path(xml_path).exists():
                logging.warning(f"XML文件不存在: {xml_path}，使用默认计数1")
                return 1
            
            import xml.etree.ElementTree as ET
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # 计算所有名为"ear"的对象数量
            count = len(root.findall('.//object[name="ear"]'))
            
            # 如果没有找到"ear"对象，尝试计算所有对象
            if count == 0:
                count = len(root.findall('.//object'))
            
            return max(count, 1)  # 至少为1
            
        except Exception as e:
            logging.warning(f"解析XML文件失败 {xml_path}: {e}，使用默认计数1")
            return 1
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        image_name = self.image_names[idx]
        
        # 查找图像文件
        image_path = self._find_image_file(image_name)
        if not image_path.exists():
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        
        # 获取标注
        annotation = self.annotations[image_name]
        count = annotation['count']
        
        # 加载密度图（如果需要）
        density_map = None
        if self.load_density_map and 'density_map_path' in annotation:
            density_map_path = Path(annotation['density_map_path'])
            if density_map_path.exists():
                density_map = np.load(density_map_path)
        
        # 应用变换
        image_tensor, density_map_tensor = self.transform(image, density_map)
        
        sample = {
            'image': image_tensor,
            'count': torch.tensor(count, dtype=torch.float32),
            'image_name': image_name
        }
        
        if density_map_tensor is not None:
            sample['density_map'] = density_map_tensor
        
        return sample
    
    def _find_image_file(self, image_name: str) -> Path:
        """查找图像文件，支持多种扩展名"""
        base_path = self.image_dir / image_name
        
        if base_path.exists():
            return base_path
        
        # 尝试不同扩展名
        base_name = Path(image_name).stem
        for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            candidate = self.image_dir / f"{base_name}{ext}"
            if candidate.exists():
                return candidate
        
        return base_path  # 返回原始路径，让调用者处理错误

class CountingMetrics:
    """
    🔧 优化的计数指标计算器
    简化指标计算逻辑，提高计算稳定性
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """重置指标"""
        self.predictions = []
        self.targets = []
        self.num_samples = 0
    
    def update(self, pred: Union[torch.Tensor, np.ndarray, float], 
               target: Union[torch.Tensor, np.ndarray, float], **kwargs):
        """
        更新指标
        
        Args:
            pred: 预测值
            target: 真实值
        """
        # 统一转换为numpy数组
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        
        # 确保是数组
        pred = np.atleast_1d(np.array(pred, dtype=np.float32))
        target = np.atleast_1d(np.array(target, dtype=np.float32))
        
        # 确保长度一致
        min_len = min(len(pred), len(target))
        if min_len > 0:
            pred = pred[:min_len]
            target = target[:min_len]
            
            self.predictions.extend(pred.tolist())
            self.targets.extend(target.tolist())
            self.num_samples += min_len
    
    def compute(self) -> Dict[str, float]:
        """计算所有指标"""
        if self.num_samples == 0:
            return self._get_zero_metrics()
        
        pred_array = np.array(self.predictions, dtype=np.float32)
        target_array = np.array(self.targets, dtype=np.float32)
        
        # 基础指标
        mae = np.mean(np.abs(pred_array - target_array))
        mse = np.mean((pred_array - target_array) ** 2)
        rmse = np.sqrt(mse)
        
        # 相对指标
        mean_target = np.mean(target_array)
        rmae = mae / (mean_target + 1e-6)
        rrmse = rmse / (mean_target + 1e-6)
        
        # R²指标
        r2 = self._compute_r2(pred_array, target_array)
        
        # 其他指标
        bias = np.mean(pred_array - target_array)
        mape = np.mean(np.abs((pred_array - target_array) / (target_array + 1e-6)))
        
        return {
            'mae': float(mae),
            'mse': float(mse), 
            'rmse': float(rmse),
            'rmae': float(rmae),
            'rrmse': float(rrmse),
            'r2': float(r2),
            'bias': float(bias),
            'mape': float(mape)
        }
    
    def _compute_r2(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算R²指标"""
        if len(target) == 0:
            return 0.0
        
        mean_target = np.mean(target)
        tss = np.sum((target - mean_target) ** 2)
        rss = np.sum((target - pred) ** 2)
        
        if tss == 0:
            return 1.0 if rss == 0 else 0.0
        
        r2 = 1 - (rss / tss)
        return float(r2)
    
    def _get_zero_metrics(self) -> Dict[str, float]:
        """返回零值指标"""
        return {
            'mae': 0.0, 'mse': 0.0, 'rmse': 0.0, 'rmae': 0.0, 
            'rrmse': 0.0, 'r2': 0.0, 'bias': 0.0, 'mape': 0.0
        }

class StreamlinedHLNetTrainer:
    """
    🔧 核心修复6: 流线型HLNet训练器
    简化训练流程，消除硬编码，提高稳定性
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化组件
        self._setup_logging()
        self._setup_directories()
        self._initialize_components()
        
        logging.info("✅ 流线型HLNet训练器初始化完成")
    
    def _setup_logging(self):
        """设置日志系统"""
        log_config = self.config.get('training', {})
        self.log_dir = Path(log_config.get('log_dir', './hlnet_logs'))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.writer = SummaryWriter(log_dir=self.log_dir / f'hlnet_{timestamp}')
        
        log_file = self.log_dir / f'hlnet_training_log_{timestamp}.log'
        logging.basicConfig(
            level=getattr(logging, log_config.get('log_level', 'INFO').upper()),
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ],
            force=True
        )
    
    def _setup_directories(self):
        """设置目录结构"""
        training_config = self.config.get('training', {})
        
        self.save_dir = Path(training_config.get('save_dir', './hlnet_checkpoints'))
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        viz_config = training_config.get('visualization', {})
        if viz_config.get('enabled', True):
            self.visual_dir = Path(viz_config.get('visual_dir', 'hlnet_visualizations'))
            self.visual_dir.mkdir(parents=True, exist_ok=True)
    
    def _initialize_components(self):
        """初始化训练组件"""
        # 模型
        self.model = self._create_model()
        
        # 数据加载器
        self.train_loader, self.val_loader = self._create_data_loaders()
        
        # 优化器和调度器
        self.optimizer, self.scheduler = self._create_optimizer_and_scheduler()
        
        # 损失函数
        self.criterion = UnifiedHLNetLoss(self.config).to(self.device)
        
        # 管理器
        self.dtype_manager = OptimizedDataTypeManager()
        self.gradient_manager = RobustGradientManager(self.config)
        self.monitor = SimplifiedTrainingMonitor(self.config)
        
        # 训练状态
        self.epoch = 1
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        # 早停机制 - 🔧 修复：确保早停参数类型转换
        early_stop_config = self.config.get('training', {}).get('early_stopping', {})
        self.patience = int(early_stop_config.get('patience', 20))
        self.min_delta = float(early_stop_config.get('min_delta', 1e-4))
        self.patience_counter = 0
        self.best_model_state = None
    
    def _create_model(self) -> nn.Module:
        """创建模型"""
        model_config = self.config.get('model', {})
        
        model = MemoryOptimizedHLNet(
            config=self.config,
            arc=model_config.get('arc', 'tasselnetv2plus'),
            input_size=model_config.get('input_size', 64),
            output_stride=model_config.get('output_stride', 8),
            patch_size=model_config.get('patch_size', 2),
            ablation_mode=model_config.get('ablation_mode', 'baseline')  # 🔧 消融实验支持
        )
        
        return model.to(self.device)
    
    def _create_data_loaders(self) -> Tuple[DataLoader, DataLoader]:
        """创建数据加载器"""
        # 获取数据集配置
        datasets_config = self.config.get('datasets', {})
        
        # 选择第一个可用数据集
        selected_dataset = None
        for name, dataset_config in datasets_config.items():
            if name in ['root_dir', 'bbox_to_point_strategy']:
                continue
            if isinstance(dataset_config, dict) and 'train' in dataset_config and 'val' in dataset_config:
                selected_dataset = dataset_config
                break
        
        if selected_dataset is None:
            raise ValueError("未找到有效的数据集配置")
        
        # 创建变换
        preprocess_config = self.config.get('preprocessing', {})
        image_size = preprocess_config.get('synchronized_transform', {}).get('image_size', [256, 256])
        
        train_transform = SynchronizedTransform(
            image_size=image_size,
            is_training=True,
            augmentation_config=self.config.get('augmentation', {})
        )
        
        val_transform = SynchronizedTransform(
            image_size=image_size,
            is_training=False
        )
        
        # 🔧 修复：使用数据集工厂自动选择合适的数据集类
        from dataset_factory_mtc import create_train_val_datasets_auto
        
        # 获取数据集根目录
        datasets_config = self.config.get('datasets', {})
        root_dir = datasets_config.get('root_dir', '')
        
        # 解析环境变量
        import os
        import re
        def resolve_env_vars(path_str):
            if not isinstance(path_str, str) or '${' not in path_str:
                return path_str
            def replace_env_var(match):
                var_content = match.group(1)
                if ':' in var_content:
                    var_name, default_value = var_content.split(':', 1)
                    return os.getenv(var_name, default_value)
                else:
                    return os.getenv(var_content, match.group(0))
            return re.sub(r'\$\{([^}]+)\}', replace_env_var, path_str)
        
        resolved_root_dir = resolve_env_vars(root_dir)
        train_annotations = resolve_env_vars(selected_dataset['train']['annotations_file'])
        val_annotations = resolve_env_vars(selected_dataset['val']['annotations_file'])
        
        # 使用数据集工厂创建数据集
        train_dataset, val_dataset = create_train_val_datasets_auto(
            train_data_source=train_annotations,
            val_data_source=val_annotations,
            transform=train_transform,  # 训练集使用训练变换
            load_density_map=self.config.get('model', {}).get('use_density_map', True),
            bbox_to_point_strategy=datasets_config.get('bbox_to_point_strategy', 'center'),
            base_path=resolved_root_dir,
            dataset_name='MTC2'  # 明确指定数据集类型
        )
        
        # 为验证集单独创建数据集（使用验证变换）
        from dataset_factory_mtc import create_dataset_auto
        val_dataset = create_dataset_auto(
            data_source=val_annotations,
            transform=val_transform,  # 验证集使用验证变换
            load_density_map=self.config.get('model', {}).get('use_density_map', True),
            bbox_to_point_strategy=datasets_config.get('bbox_to_point_strategy', 'center'),
            base_path=resolved_root_dir,
            dataset_name='MTC2'
        )
        
        # 创建数据加载器
        training_config = self.config.get('training', {})
        batch_size = int(training_config.get('batch_size', 8))
        num_workers = int(training_config.get('num_workers', 4))
        
        # 🔧 添加自定义collate函数处理变长keypoints
        def custom_collate_fn(batch):
            """自定义批处理函数，处理变长的keypoints"""
            # 分离各个字段
            images = torch.stack([item['image'] for item in batch])
            counts = torch.stack([item['count'] for item in batch])
            image_names = [item['image_name'] for item in batch]
            crop_types = [item['crop_type'] for item in batch]
            original_sizes = [item['original_size'] for item in batch]
            transformed_sizes = [item['transformed_size'] for item in batch]
            
            # 处理变长的keypoints - 不堆叠，保持为列表
            keypoints = [item['keypoints'] for item in batch]
            
            # 构建批次字典
            batch_dict = {
                'image': images,
                'count': counts,
                'keypoints': keypoints,  # 保持为列表
                'image_name': image_names,
                'crop_type': crop_types,
                'original_size': original_sizes,
                'transformed_size': transformed_sizes
            }
            
            # 处理密度图（如果存在）
            if 'density_map' in batch[0]:
                density_maps = torch.stack([item['density_map'] for item in batch])
                batch_dict['density_map'] = density_maps
            
            return batch_dict
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=training_config.get('pin_memory', True),
            collate_fn=custom_collate_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=training_config.get('pin_memory', True),
            collate_fn=custom_collate_fn
        )
        
        return train_loader, val_loader
    
    def _create_optimizer_and_scheduler(self) -> Tuple[optim.Optimizer, Any]:
        """创建优化器和调度器"""
        training_config = self.config.get('training', {})
        
        # 基础参数 - 🔧 修复：确保类型转换，避免字符串乘法错误
        base_lr = float(training_config.get('learning_rate', 3e-4))
        weight_decay = float(training_config.get('weight_decay', 1e-4))
        
        # 分层学习率
        layer_lr_multipliers = training_config.get('layer_lr_multipliers', {})
        
        # 分组参数
        param_groups = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            
            # 确定学习率倍数
            lr_multiplier = 1.0
            for layer_name, multiplier in layer_lr_multipliers.items():
                if layer_name in name:
                    lr_multiplier = float(multiplier)  # 🔧 修复：确保倍数是浮点数
                    break
            
            param_groups.append({
                'params': [param],
                'lr': base_lr * lr_multiplier,
                'weight_decay': weight_decay
            })
        
        # 创建优化器 - 🔧 修复：确保所有参数类型转换
        optimizer_type = training_config.get('optimizer', 'adamw').lower()
        if optimizer_type == 'adamw':
            optimizer = optim.AdamW(
                param_groups,
                betas=(float(training_config.get('adamw_beta1', 0.9)), 
                       float(training_config.get('adamw_beta2', 0.999))),
                eps=float(training_config.get('adamw_eps', 1e-8))
            )
        elif optimizer_type == 'adam':
            optimizer = optim.Adam(param_groups)
        else:
            optimizer = optim.SGD(param_groups, momentum=0.9)
        
        # 创建调度器 - 🔧 修复：确保调度器参数类型转换
        scheduler_type = training_config.get('scheduler', 'cosine_restart')
        if scheduler_type == 'cosine_restart':
            scheduler = lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=int(training_config.get('T_0', 20)),
                T_mult=int(training_config.get('T_mult', 2)),
                eta_min=float(training_config.get('eta_min', 1e-6))
            )
        else:
            scheduler = lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=0.5,
                patience=int(training_config.get('patience', 10)),
                min_lr=float(training_config.get('eta_min', 1e-6))
            )
        
        return optimizer, scheduler
    
    def train_epoch(self) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.epoch} [Train]", leave=False)
        
        for batch_idx, batch in enumerate(progress_bar):
            try:
                # 数据准备
                images = batch['image'].to(self.device, non_blocking=True)
                targets = {
                    'count': batch['count'].to(self.device, non_blocking=True),
                    'density_map': batch.get('density_map')
                }
                if targets['density_map'] is not None:
                    targets['density_map'] = targets['density_map'].to(self.device, non_blocking=True)
                
                # 前向传播
                predictions = self.model(images, is_normalize=self.config.get('model', {}).get('normalize_output', False))
                
                # 损失计算
                loss, loss_dict = self.criterion(predictions, targets)
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                
                # 梯度处理
                grad_ok, grad_norm = self.gradient_manager.process_gradients(
                    self.model, self.writer, self.global_step
                )
                
                if grad_ok:
                    self.optimizer.step()
                    total_loss += loss.item()
                    num_batches += 1
                
                self.global_step += 1
                progress_bar.set_postfix(loss=loss.item())
                
                # 记录日志
                if self.global_step % 50 == 0:
                    self.writer.add_scalar('Loss/Train_Step', loss.item(), self.global_step)
                    self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], self.global_step)
                
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    logging.warning(f"CUDA OOM at batch {batch_idx}, skipping...")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate_epoch(self) -> Tuple[float, Dict[str, float]]:
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        metrics_calculator = CountingMetrics()
        progress_bar = tqdm(self.val_loader, desc=f"Epoch {self.epoch} [Val]", leave=False)
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(progress_bar):
                try:
                    # 数据准备
                    images = batch['image'].to(self.device, non_blocking=True)
                    targets = {
                        'count': batch['count'].to(self.device, non_blocking=True),
                        'density_map': batch.get('density_map')
                    }
                    if targets['density_map'] is not None:
                        targets['density_map'] = targets['density_map'].to(self.device, non_blocking=True)
                    
                    # 前向传播
                    predictions = self.model(images, is_normalize=self.config.get('model', {}).get('normalize_output', False))
                    
                    # 损失计算
                    loss, loss_dict = self.criterion(predictions, targets)
                    
                    total_loss += loss.item()
                    num_batches += 1
                    
                    # 计算预测计数
                    if isinstance(predictions, tuple):
                        density_map = predictions[0]
                        pred_count = self.dtype_manager.compute_count_from_density(density_map, self.device)
                    else:
                        pred_count = predictions.get('final_count', torch.zeros_like(targets['count']))
                    
                    # 更新指标
                    metrics_calculator.update(pred_count, targets['count'])
                    
                    progress_bar.set_postfix(loss=loss.item())
                    
                except RuntimeError as e:
                    if 'out of memory' in str(e).lower():
                        logging.warning(f"CUDA OOM at validation batch {batch_idx}, skipping...")
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise e
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        self.val_losses.append(avg_loss)
        
        metrics = metrics_calculator.compute()
        
        return avg_loss, metrics
    
    def save_checkpoint(self, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'config': self.config
        }
        
        # 保存最新检查点
        torch.save(checkpoint, self.save_dir / 'last_checkpoint.pth')
        
        # 保存最佳检查点
        if is_best:
            torch.save(checkpoint, self.save_dir / 'best_model.pth')
            self.best_model_state = checkpoint['model_state_dict'].copy()
            logging.info(f"💾 新的最佳模型已保存 (验证损失: {self.best_val_loss:.4f})")
    
    def train(self, num_epochs: int):
        """执行训练循环"""
        logging.info(f"🚀 开始HLNet训练，总共 {num_epochs} 轮")
        
        for epoch in range(self.epoch, num_epochs + 1):
            self.epoch = epoch
            
            # 训练阶段
            train_loss = self.train_epoch()
            
            # 验证阶段
            val_loss, val_metrics = self.validate_epoch()
            
            # 学习率调度
            if isinstance(self.scheduler, lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()
            
            # 更新监控
            current_lr = self.optimizer.param_groups[0]['lr']
            self.monitor.update(train_loss, val_loss, current_lr)
            
            # 检查是否是最佳模型
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # 保存检查点
            self.save_checkpoint(is_best)
            
            # 记录指标
            self.writer.add_scalar('Loss/Train_Epoch', train_loss, epoch)
            self.writer.add_scalar('Loss/Validation_Epoch', val_loss, epoch)
            for key, value in val_metrics.items():
                self.writer.add_scalar(f'Metrics/{key}', value, epoch)
            
            # 输出信息
            logging.info(f"轮次 {epoch}/{num_epochs}:")
            logging.info(f"  训练损失: {train_loss:.4f}")
            logging.info(f"  验证损失: {val_loss:.4f}")
            logging.info(f"  验证MAE: {val_metrics.get('mae', 0):.2f}")
            logging.info(f"  验证MSE: {val_metrics.get('mse', 0):.4f}")
            logging.info(f"  验证RMSE: {val_metrics.get('rmse', 0):.2f}")
            logging.info(f"  验证MAPE: {val_metrics.get('mape', 0):.4f}")
            logging.info(f"  验证rMAE: {val_metrics.get('rmae', 0):.4f}")
            logging.info(f"  验证rRMSE: {val_metrics.get('rrmse', 0):.4f}")
            logging.info(f"  验证R²: {val_metrics.get('r2', 0):.4f}")
            logging.info(f"  学习率: {current_lr:.6f}")
            
            # 早停检查
            if self.patience_counter >= self.patience:
                logging.info(f"🛑 早停触发于第 {epoch} 轮")
                if self.best_model_state is not None:
                    self.model.load_state_dict(self.best_model_state)
                    logging.info("✅ 已恢复最佳模型权重")
                break
            
            # 诊断
            if epoch % 5 == 0:
                diagnosis = self.monitor.get_simple_diagnosis(epoch)
                if diagnosis["status"] == "needs_attention":
                    logging.warning(f"🚨 训练状态需要关注: {diagnosis['issues']}")
                    for rec in diagnosis["recommendations"]:
                        logging.info(f"   建议: {rec}")
        
        logging.info("✅ HLNet训练完成")
        self.writer.close()

def main():
    """主函数"""
    # 加载配置
    config = load_config("hlnet_config_mtc.yaml")
    
    # 设置随机种子
    seed = config.get('system', {}).get('seed', 42)
    set_seed(seed)
    
    # 创建训练器并开始训练
    trainer = StreamlinedHLNetTrainer(config)
    
    num_epochs = config.get('training', {}).get('num_epochs', 120)
    trainer.train(num_epochs)

if __name__ == "__main__":
    main() 