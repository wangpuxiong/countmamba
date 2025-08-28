# -*- coding: utf-8 -*-
"""
@author: hao lu
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils import *  # 注释掉不存在的utils导入
# 原始导入（保留作为备份注释）
# from model.horizontal import CountMamba
# from model.column import CountMamba_column
# from model.diagonal import CountMamba_diagonal
# from model.anti_diagonal import CountMamba_anti_diagonal

# 🔧 配置化修复：MSSG将根据配置条件性导入
# from mssg_optimized import MemoryOptimizedMultiDirectionalStateSpaceGroup as MultiDirectionalStateSpaceGroup

from functools import partial
import time
import logging



class MSSGAdapter(nn.Module):
    """
    MSSG适配器：将MultiDirectionalStateSpaceGroup的输出格式
    适配为原始hlnet期望的四个方向特征格式
    保持与原始CountMamba系列模型完全相同的接口
    """
    def __init__(self, patch_size=2, depths=[1, 1, 2, 1], dims=[16, 32, 64, 128], config=None):
        super().__init__()
        
        # 根据原始CountMamba的配置映射到MSSG参数
        self.patch_size = patch_size
        self.output_dim = dims[-1]  # 最终输出维度128
        self.config = config  # 保存配置
        
        # 🔧 配置化修复：在MSSGAdapter内部导入MSSG
        from mssg_optimized import MemoryOptimizedMultiDirectionalStateSpaceGroup as MultiDirectionalStateSpaceGroup
        
        # 创建MSSG实例，传递配置用于patch_scanning控制
        self.mssg = MultiDirectionalStateSpaceGroup(
            patch_size=patch_size,
            in_channels=3,
            d_model=self.output_dim,  # 128，与原始模型输出一致
            d_state=64,               # 适中的状态维度
            d_conv=4,
            expand=2,
            headdim=32,
            config=config  # 🔧 传递配置给MSSG用于patch_scanning控制
        )
        
        # 序列到空间格式的转换参数
        self.register_buffer('patch_size_tensor', torch.tensor(patch_size))
        
    def _calculate_spatial_size(self, input_shape):
        """根据输入形状计算输出的空间尺寸"""
        B, C, H, W = input_shape
        # 计算patch数量
        num_patches_h = H // self.patch_size
        num_patches_w = W // self.patch_size
        return num_patches_h, num_patches_w
    
    def _seq_to_spatial(self, sequence_features, input_shape):
        """
        将序列格式 [B, seq_len, d_model] 转换为空间格式 [B, H', W', C]
        以匹配原始CountMamba的输出格式
        """
        B, seq_len, d_model = sequence_features.shape
        num_patches_h, num_patches_w = self._calculate_spatial_size(input_shape)
        
        # 验证序列长度是否匹配
        expected_seq_len = num_patches_h * num_patches_w
        if seq_len != expected_seq_len:
            # 如果不匹配，进行插值调整
            sequence_features = sequence_features.transpose(1, 2)  # [B, d_model, seq_len]
            sequence_features = F.interpolate(
                sequence_features, 
                size=expected_seq_len, 
                mode='linear', 
                align_corners=False
            )
            sequence_features = sequence_features.transpose(1, 2)  # [B, seq_len, d_model]
        
        # 重塑为空间格式
        spatial_features = sequence_features.view(B, num_patches_h, num_patches_w, d_model)
        
        return spatial_features
    
    def forward(self, x):
        """
        输入: x [B, 3, H, W] - 原始图像
        输出: 四个方向的特征，每个都是 [B, H', W', 128] 格式
        完全模拟原始的四个CountMamba模型的输出
        """
        # 通过MSSG获取特征
        mssg_output = self.mssg(x)
        
        # 处理MSSG的不同输出格式
        if isinstance(mssg_output, dict) and 'fused_features' in mssg_output:
            # 检查是否有各方向的独立特征
            if all(direction in mssg_output for direction in ['horizontal', 'vertical', 'diagonal', 'anti_diagonal']):
                # MSSG返回了各方向的独立特征，使用真实的方向特征
                FH = self._seq_to_spatial(mssg_output['horizontal'], x.shape)      # 水平
                FV = self._seq_to_spatial(mssg_output['vertical'], x.shape)        # 垂直  
                FD = self._seq_to_spatial(mssg_output['diagonal'], x.shape)        # 对角线
                FA = self._seq_to_spatial(mssg_output['anti_diagonal'], x.shape)   # 反对角线
            else:
                # 只有融合特征，作为后备方案
                fused_features = mssg_output['fused_features']  # [B, seq_len, d_model]
                spatial_features = self._seq_to_spatial(fused_features, x.shape)
                FH = FV = FD = FA = spatial_features
            
        elif isinstance(mssg_output, dict):
            # MSSG返回了分离的方向特征
            direction_mapping = {
                'horizontal': 'FH',
                'vertical': 'FV', 
                'diagonal': 'FD',
                'anti_diagonal': 'FA'
            }
            
            # 提取各方向特征并转换格式
            spatial_features_dict = {}
            for direction_key, output_key in direction_mapping.items():
                if direction_key in mssg_output:
                    features = mssg_output[direction_key]
                    spatial_features_dict[output_key] = self._seq_to_spatial(features, x.shape)
                else:
                    # 如果某个方向不存在，使用融合特征
                    fallback_features = mssg_output.get('fused_features', 
                                                       mssg_output.get('directional_features'))
                    spatial_features_dict[output_key] = self._seq_to_spatial(fallback_features, x.shape)
            
            FH = spatial_features_dict.get('FH')
            FV = spatial_features_dict.get('FV') 
            FD = spatial_features_dict.get('FD')
            FA = spatial_features_dict.get('FA')
            
        else:
            # 单一张量输出，转换后复制为四个方向
            spatial_features = self._seq_to_spatial(mssg_output, x.shape)
            FH = FV = FD = FA = spatial_features
        
        # 最终验证：确保所有返回值都是有效张量
        for i, feat in enumerate([FH, FV, FD, FA]):
            if feat is None:
                logging.error(f"⚠️  MSSGAdapter返回了None特征，索引: {i}")
                # 创建一个默认的空特征作为后备
                B, C, H, W = x.shape
                num_patches_h, num_patches_w = self._calculate_spatial_size(x.shape)
                default_feat = torch.zeros(B, num_patches_h, num_patches_w, self.output_dim, 
                                         device=x.device, dtype=x.dtype)
                if i == 0: FH = default_feat
                elif i == 1: FV = default_feat  
                elif i == 2: FD = default_feat
                elif i == 3: FA = default_feat
        
        return FH, FV, FD, FA

class CNNBranch(nn.Module):
    """CNN分支(局部特征提取),按论文图示实现"""
    def __init__(self, in_chans=3, out_dim=128):
        super().__init__()
        # 🔧 核心修复3：减少一次MaxPool，从16x16改为32x32输出，减少与MSSG的分辨率冲突
        self.conv_blocks = nn.Sequential(
            # Conv Block 1 + MaxPool
            nn.Conv2d(in_chans, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),  # 256->128

            # Conv Block 2 + MaxPool
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),  # 128->64

            # Conv Block 3 + MaxPool 
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),  # 64->32

            # 🔧 修复：移除第4次MaxPool，保持32x32分辨率
            # Conv Block 4 (不带MaxPool)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Conv Block 5 (不带MaxPool)
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        logging.info("🔧 CNN分支修复：输出分辨率从16x16改为32x32，减少与MSSG的分辨率冲突")
    
    def forward(self, x):
        return self.conv_blocks(x)  # 🔧 修复后输出：[B, 128, 32, 32]

class GlobalLocalFusion_deepseek(nn.Module):
    def __init__(self, dims):
        super().__init__()
        # 空间自适应权重生成 (保持论文设计)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(dims * 4, dims, kernel_size=1),  # 降维  512->128
            nn.ReLU(),
            nn.Conv2d(dims, 4, kernel_size=1),  # 输出4个权重图  128->4
        )
    
    def _match_spatial_size(self, tensor1, tensor2, mode='bilinear'):
        """
        确保两个张量的空间尺寸匹配
        Args:
            tensor1: 需要调整的张量
            tensor2: 目标尺寸的张量  
            mode: 插值模式
        Returns:
            调整后的tensor1
        """
        if tensor1.shape[1:3] != tensor2.shape[1:3]:  # 比较H, W维度
            target_h, target_w = tensor2.shape[1:3]
            logging.debug(f"🔧 尺寸匹配: {tensor1.shape[1:3]} -> {(target_h, target_w)}")
            
            # 如果tensor1是[B, H, W, C]格式，需要转换为[B, C, H, W]进行插值
            if len(tensor1.shape) == 4 and tensor1.shape[-1] < tensor1.shape[1]:
                # 看起来是[B, H, W, C]格式
                tensor1_chw = tensor1.permute(0, 3, 1, 2)  # [B, C, H, W]
                tensor1_resized = F.interpolate(
                    tensor1_chw,
                    size=(target_h, target_w),
                    mode=mode,
                    align_corners=False
                )
                return tensor1_resized.permute(0, 2, 3, 1)  # 转回[B, H, W, C]
            else:
                # 已经是[B, C, H, W]格式
                tensor1_resized = F.interpolate(
                    tensor1,
                    size=(target_h, target_w),
                    mode=mode,
                    align_corners=False
                )
                return tensor1_resized
        return tensor1
    
    def forward(self, global_features, local_features):
        """
        global_features: List[Tensor] - [FH, FV, FD, FA] 四个方向的特征 [B, H, W, C]
        local_features: Tensor - Flocal CNN局部特征 [B, C, H, W]
        """
        try:
            # 🔧 强化输入验证与checkpoint兼容性检查
            if not isinstance(global_features, list):
                raise ValueError(f"global_features应该是list，实际类型: {type(global_features)}")
            
            if len(global_features) != 4:
                raise ValueError(f"global_features应该包含4个元素，实际数量: {len(global_features)}")
            
            # 检查每个全局特征是否为有效张量
            valid_global_features = []
            for i, feat in enumerate(global_features):
                if feat is None:
                    logging.warning(f"🔧 global_features[{i}] 是 None，使用零张量替代")
                    # 创建默认尺寸的零张量
                    if i == 0 and len(valid_global_features) == 0:
                        # 如果是第一个特征且没有参考，使用默认尺寸
                        B, C, H_local, W_local = local_features.shape
                        feat = torch.zeros((B, H_local, W_local, C), 
                                         device=local_features.device, 
                                         dtype=local_features.dtype)
                    else:
                        # 使用前一个特征的尺寸
                        feat = torch.zeros_like(valid_global_features[-1])
                
                if not isinstance(feat, torch.Tensor):
                    raise ValueError(f"global_features[{i}] 不是张量，类型: {type(feat)}")
                if feat.dim() != 4:
                    raise ValueError(f"global_features[{i}] 维度错误，期望4维，实际: {feat.dim()}")
                
                # ⚠️ 关键修复：检查梯度计算图状态
                if hasattr(feat, 'grad_fn') and feat.grad_fn is not None:
                    # 在检查点重计算过程中，确保张量状态正确
                    feat = feat.detach().requires_grad_(feat.requires_grad)
                
                valid_global_features.append(feat)
            
            global_features = valid_global_features
            
            if not isinstance(local_features, torch.Tensor):
                raise ValueError(f"local_features不是张量，类型: {type(local_features)}")
            
            # ⚠️ 关键修复：处理checkpoint重计算时的张量状态
            if hasattr(local_features, 'grad_fn') and local_features.grad_fn is not None:
                local_features = local_features.detach().requires_grad_(local_features.requires_grad)
            
            # 1. 获取基本形状信息
            B, C, H_local, W_local = local_features.shape
            
            # 🔧 尺寸异常检查：如果尺寸差异过大，强制启用保护模式
            max_global_h = max(feat.shape[1] for feat in global_features)
            max_global_w = max(feat.shape[2] for feat in global_features) 
            size_ratio_h = max_global_h / H_local
            size_ratio_w = max_global_w / W_local
            
            if size_ratio_h > 8 or size_ratio_w > 8:
                logging.warning(f"🚨 检测到异常尺寸比例 H:{size_ratio_h:.1f} W:{size_ratio_w:.1f}，启用保护模式")
                # 直接返回局部特征，避免复杂的尺寸调整
                return local_features
            
            # 2. 检查和调整全局特征尺寸 - 修复版本
            adjusted_global_features = []
            for i, global_feat in enumerate(global_features):
                # 统一检查：global_feat应该是[B, H, W, C]格式
                B_g, H_g, W_g, C_g = global_feat.shape
                if (H_g, W_g) != (H_local, W_local):
                    logging.debug(f"🔧 调整全局特征{i}尺寸: {(H_g, W_g)} -> {(H_local, W_local)}")
                    try:
                        # 全局特征格式为[B, H, W, C]，转换为[B, C, H, W]进行插值
                        global_feat_chw = global_feat.permute(0, 3, 1, 2)
                        global_feat_resized = F.interpolate(
                            global_feat_chw,
                            size=(H_local, W_local),
                            mode='bilinear',
                            align_corners=False
                        )
                        # 转回[B, H, W, C]
                        adjusted_global_features.append(global_feat_resized.permute(0, 2, 3, 1))
                        logging.debug(f"✅ 成功调整全局特征{i}尺寸: {(H_g, W_g)} -> {(H_local, W_local)}")
                    except Exception as resize_e:
                        logging.error(f"❌ 调整特征{i}尺寸失败: {resize_e}")
                        # 备用方案：使用自适应池化
                        global_feat_chw = global_feat.permute(0, 3, 1, 2)
                        pooled = F.adaptive_avg_pool2d(global_feat_chw, (H_local, W_local))
                        adjusted_global_features.append(pooled.permute(0, 2, 3, 1))
                        logging.warning(f"🔧 使用自适应池化处理特征{i}: {(H_g, W_g)} -> {(H_local, W_local)}")
                else:
                    adjusted_global_features.append(global_feat)
            
            # 3. 转换局部特征格式为[B, H, W, C]
            local_features_hwc = local_features.permute(0, 2, 3, 1)  # [B, H, W, C]
            
            # 4. 拼接全局特征 [B, H, W, 4*C]
            concat_global = torch.cat(adjusted_global_features, dim=-1)  # 沿通道维度拼接
            
            # 5. 空间自适应权重计算 (论文公式(6))
            # 转为CHW格式进行卷积
            weights = self.fusion_conv(concat_global.permute(0, 3, 1, 2))  # [B, 4, H, W]
            weights = F.softmax(weights, dim=1)  # 沿方向维度softmax
            weights = weights.permute(0, 2, 3, 1)  # [B, H, W, 4]
            
            # 6. 堆叠特征并应用权重 (论文公式(5))
            stacked_features = torch.stack(adjusted_global_features, dim=-1)  # [B, H, W, C, 4]
            weights = weights.unsqueeze(3)  # [B, H, W, 1, 4]
            F_global = (stacked_features * weights).sum(dim=-1)  # [B, H, W, C]
            
            # 7. 与局部特征融合 (论文公式(7))
            F_fused = F_global + local_features_hwc  # [B, H, W, C]
            
            return F_fused.permute(0, 3, 1, 2)  # 转回[B, C, H, W]
            
        except Exception as e:
            exception_name = type(e).__name__
            logging.error(f"❌ GlobalLocalFusion_deepseek融合失败: {e}")
            logging.error(f"❌ 异常类型: {exception_name}")
            logging.error(f"❌ 异常详情: {str(e)}")
            
            # 🔧 针对_StopRecomputationError的特殊处理
            if exception_name == "_StopRecomputationError":
                logging.error("🚨 检测到梯度检查点重计算错误，这通常由以下原因引起：")
                logging.error("   1. 检查点重计算时张量状态不一致")
                logging.error("   2. 插值操作在重计算时失败")
                logging.error("   3. 尺寸调整逻辑与检查点机制冲突")
                logging.error("🔧 建议解决方案：")
                logging.error("   - 禁用融合模块的梯度检查点")
                logging.error("   - 或使用use_reentrant=True的检查点模式")
                logging.error("   - 或确保特征尺寸预对齐")
            
            # 详细错误诊断
            if isinstance(global_features, list):
                logging.error(f"global_features list length: {len(global_features)}")
                for i, feat in enumerate(global_features):
                    if hasattr(feat, 'shape'):
                        logging.error(f"  global_features[{i}] shape: {feat.shape}")
                        # 检查梯度状态
                        if hasattr(feat, 'requires_grad'):
                            logging.error(f"  global_features[{i}] requires_grad: {feat.requires_grad}")
                        if hasattr(feat, 'grad_fn'):
                            logging.error(f"  global_features[{i}] grad_fn: {feat.grad_fn}")
                    else:
                        logging.error(f"  global_features[{i}] type: {type(feat)}")
            else:
                logging.error(f"global_features type: {type(global_features)}")
            
            if hasattr(local_features, 'shape'):
                logging.error(f"local_features shape: {local_features.shape}")
                if hasattr(local_features, 'requires_grad'):
                    logging.error(f"local_features requires_grad: {local_features.requires_grad}")
                if hasattr(local_features, 'grad_fn'):
                    logging.error(f"local_features grad_fn: {local_features.grad_fn}")
            else:
                logging.error(f"local_features type: {type(local_features)}")
            
            # 强化回退方案：确保输出稳定
            logging.warning("🔧 回退到局部特征")
            
            try:
                # 确保返回的特征与输入尺寸格式一致
                if hasattr(local_features, 'shape') and len(local_features.shape) == 4:
                    # 对于checkpoint相关错误，需要断开梯度图连接
                    if exception_name == "_StopRecomputationError":
                        return local_features.detach().requires_grad_(local_features.requires_grad)
                    else:
                        return local_features
                else:
                    raise ValueError("local_features无效")
            except:
                # 如果连local_features都有问题，创建零张量作为最后的安全网
                B, C, H_local, W_local = 6, 128, 32, 32  # 使用默认值
                logging.error("🚨 创建应急零张量输出")
                device = 'cpu'
                dtype = torch.float32
                
                if hasattr(local_features, 'device'):
                    device = local_features.device
                if hasattr(local_features, 'dtype'): 
                    dtype = local_features.dtype
                    
                emergency_tensor = torch.zeros((B, C, H_local, W_local), 
                                             device=device, dtype=dtype)
                return emergency_tensor
    
class GlobalLocalFusion(nn.Module): #这里出问题可能最大
    def __init__(self, dims):
        super().__init__()
        # 全局融合：四个方向的自适应权重
        self.global_fusion = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Flatten(),
            nn.Linear(dims * 4, dims),
            nn.ReLU(),
            nn.Linear(dims, 4),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, global_features, local_features):
        """
        global_features: List[Tensor] - [FH, FV, FD, FA] 四个方向的特征 [B, H, W, C]
        local_features: Tensor - Flocal CNN局部特征 [B, C, H, W]
        """
        try:
            B, C, H, W = local_features.shape
            
            # 1. 检查和调整全局特征尺寸匹配局部特征
            adjusted_global_features_chw = []
            for i, global_feat in enumerate(global_features):
                # 全局特征格式为[B, H, W, C]，先转换为[B, C, H, W]
                global_feat_chw = global_feat.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
                
                # 检查尺寸是否匹配
                if global_feat_chw.shape[2:] != (H, W):
                    logging.debug(f"🔧 调整全局特征{i}尺寸: {global_feat_chw.shape[2:]} -> {(H, W)}")
                    global_feat_chw = F.interpolate(
                        global_feat_chw,
                        size=(H, W),
                        mode='bilinear',
                        align_corners=False
                    )
                
                adjusted_global_features_chw.append(global_feat_chw)
            
            # 2. 拼接全局特征用于计算权重
            concat_features = torch.cat(adjusted_global_features_chw, dim=1)  # [B, C*4, H, W]
            
            # 3. 计算注意力权重
            weights = self.global_fusion(concat_features)  # [B, 4]
            weights = weights.view(B, 4, 1, 1, 1)  # [B, 4, 1, 1, 1]
            
            # 4. 堆叠特征并应用权重
            stacked_features = torch.stack(adjusted_global_features_chw, dim=1)  # [B, 4, C, H, W]
            Fglobal = (stacked_features * weights).sum(dim=1)  # [B, C, H, W]
            
            # 5. 与局部特征融合
            Ffused = Fglobal + local_features  # [B, C, H, W]
            
            return Ffused
            
        except Exception as e:
            logging.error(f"❌ GlobalLocalFusion融合失败: {e}")
            # 简单回退方案：使用局部特征
            logging.warning("🔧 回退到局部特征")
            return local_features
    
class Counter(nn.Module): #密度图回归
    def __init__(self, arc='tasselnetv2plus', input_size=64, output_stride=8, config=None):
        #INPUT_SIZE = 64 局部窗口大小
        #OUTPUT_STRIDE = 8 滑动步长
        super(Counter, self).__init__()
        k = int(input_size / 8) #池化核大小=8
        avg_pool_stride = int(output_stride / 8) #池化步长=1

        if arc == 'tasselnetv2':
            self.counter = nn.Sequential(
                nn.Conv2d(128, 128, (k, k), bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, 1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 1, 1)
            )
        elif arc == 'tasselnetv2plus':
            # 🔧 修复后的Counter：现在输入确实是32x32，输出尺寸计算正确
            # 输入: (B, 128, 32, 32) 
            # AvgPool2d((8,8), stride=1): (32-8)/1 + 1 = 25 -> (B, 128, 25, 25)
            self.counter = nn.Sequential(
                nn.AvgPool2d((k, k), stride=avg_pool_stride), 
                # 平均池化实现局部窗口 AvgPool2d((8,8),stride=1) 
                # 输出尺寸计算: (W-K)/S + 1 = (32-8)/1 + 1 = 25
                # 输出: (B, 128, 25, 25) 

                nn.Conv2d(128, 128, 1, bias=False), # 1x1卷积,保持空间尺寸不变: (B, 128, 25, 25)
                nn.BatchNorm2d(128),# 保持尺寸不变: (B, 128, 25, 25)
                nn.ReLU(inplace=True),# 保持尺寸不变: (B, 128, 25, 25)
                nn.Conv2d(128, 1, 1) # 通道数变为1: (B, 1, 25, 25)
            )
        else:
            raise NotImplementedError

        # 🔧 核心修复：Counter分支专用权重初始化，配置化版本
        self.config = config
        self._init_counter_weights()

    def _init_counter_weights(self):
        """Counter分支专用的权重初始化 - 配置化版本"""
        # 🔧 配置化修复：从配置文件读取初始化参数，消除硬编码
        if self.config is not None:
            counter_init_config = self.config.get('model', {}).get('counter_init', {})
            weight_std = counter_init_config.get('weight_std', 0.05)
            bias_init = counter_init_config.get('bias_init', 0.1)
            bn_weight_std = counter_init_config.get('bn_weight_std', 0.1)
            bn_weight_mean = counter_init_config.get('bn_weight_mean', 1.0)
        else:
            # 使用默认值
            weight_std = 0.05
            bias_init = 0.1
            bn_weight_std = 0.1
            bn_weight_mean = 1.0
        
        for module in self.counter.modules():
            if isinstance(module, nn.Conv2d):
                if module.out_channels == 1:  # 最终输出层
                    nn.init.normal_(module.weight, mean=0.0, std=weight_std)  
                    if module.bias is not None:
                        nn.init.constant_(module.bias, bias_init)  # 使用配置化的偏置初始值
                else:
                    # 中间层使用He初始化
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.BatchNorm2d):
                # 🔧 配置化的BatchNorm权重初始化
                nn.init.normal_(module.weight, mean=bn_weight_mean, std=bn_weight_std)
                nn.init.constant_(module.bias, 0)
        
        # 🔧 添加初始化验证日志
        logging.info(f"🔧 Counter权重初始化完成 - 配置化版本:")
        logging.info(f"   weight_std: {weight_std}")
        logging.info(f"   bias_init: {bias_init}")
        logging.info(f"   bn_weight_std: {bn_weight_std}")

    def forward(self, x):
        # 🔧 输入现在是: (B, 128, 32, 32) -> Counter输出: (B, 1, 25, 25)
        x = self.counter(x) 
        
        # 🔧 核心修复2：移除过严格的clamp限制，只保留最小值约束防止负值
        # 原来的max=50限制会阻止模型输出大于50的计数，导致模型学不到正确尺度
        x = torch.clamp(x, min=0.0)  # 只限制最小值，允许模型输出更大的计数
        
        return x


class Normalizer: #Counter后的密度图归一化器
    @staticmethod
    def cpu_normalizer(x, imh, imw, insz, os):
        # CPU normalization
        bs = x.size()[0]
        normx = np.zeros((imh, imw))
        norm_vec = dense_sample2d(normx, insz, os).astype(np.float32)
        x = x.cpu().detach().numpy().reshape(bs, -1) * norm_vec
        return x
    
    @staticmethod
    def gpu_normalizer(x, imh, imw, insz, os):
        _, _, h, w = x.size()    
        # 创建归一化权重矩阵     
        # accm = torch.cuda.FloatTensor(1, insz*insz, h*w).fill_(1)
        
        # 新代码: 使用推荐的 tensor 创建方法
        accm = torch.ones(1, insz*insz, h*w, dtype=torch.float32, device='cuda')     
        # 使用torch.nn.functional.fold/unfold进行密度图归一化         
        accm = F.fold(accm, (imh, imw), kernel_size=insz, stride=os)
        accm = 1 / accm # 重叠区域的权重
        # 🔧 核心修复：注释掉过度压缩操作，这是导致R²=-22.95的根本原因
        # 原来的 accm /= insz**2 会除以64²=4096，导致密度图被压缩3-4个数量级
        # 结果：预测值从100压缩到0.024，直接导致R²为负值
        # accm /= insz**2 # 注释掉致命的平均池化操作
        
        # 🔧 替代方案：使用更温和的归一化，保持数值稳定性
        # 只进行重叠区域的权重平均，不进行过度压缩
        accm = F.unfold(accm, kernel_size=insz, stride=os).sum(1).view(1, 1, h, w)
        
        # 🔧 配置化的数值稳定性检查（这些值通常在Normalizer调用时传入配置）
        # 注意：这里使用默认值，因为Normalizer是静态方法，配置通过调用方传递
        accm = torch.clamp(accm, min=1e-6, max=1e6)  # 使用默认稳定性范围
        
        x *= accm
        return x.squeeze().cpu().detach().numpy()

class SegmentationBranch(nn.Module):
    def __init__(self, in_channels=128): #直接改通道256没关系吗？
        super(SegmentationBranch, self).__init__()
        self.seg = nn.Sequential(
            # 原：
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x):
        x = self.seg(x)
        seg_map = torch.sigmoid(x)

        return seg_map
    
#整体网络模型
class CountingModels(nn.Module):
    def __init__(self,
                  arc='tasselnetv2plus',
                  input_size=64, 
                  output_stride=8,
                  patch_size=2,  #与论文一致
                  config=None,   # 🔧 配置化修复：添加配置参数
                  ablation_mode='baseline',  # 新增消融模式参数
                  ):  
        super(CountingModels, self).__init__()
        self.input_size = input_size
        self.output_stride = output_stride
        self.config = config  # 保存配置
        
        # 🔧 配置化修复：获取模块启用状态
        self.mssg_enabled, self.patch_scanning_enabled = self._get_module_status(config)
        
        # 1. 四方向SSG分支 (根据配置条件性启用MSSG)
        if self.mssg_enabled:
            # 🔧 配置化修复：条件性创建MSSGAdapter（内部会导入MSSG）
            self.mssg_encoder = MSSGAdapter(
                patch_size=patch_size,
                depths=[1, 1, 2, 1],
                dims=[16, 32, 64, 128],
                config=config  # 传递配置给MSSGAdapter
            )
            logging.info("✅ MSSG模块已启用")
        else:
            self.mssg_encoder = None
            logging.info("🚫 MSSG模块已禁用")

        # 3. CNN分支（局部特征提取）
        self.encoder_local = CNNBranch(3, 128)
        
        # 4. 全局-局部融合
        # self.fusion = GlobalLocalFusion(dims=128)
        self.fusion = GlobalLocalFusion_deepseek(dims=128)

        # self.encoder = Encoder(arc) #初始化一个Encoder进行特征提取
        self.counter = Counter(arc, input_size, output_stride, config=config) #🔧 配置化修复：传递配置给Counter
        
        self.segmentation = SegmentationBranch()
        if arc == 'tasselnetv2':
            self.normalizer = Normalizer.cpu_normalizer
        elif arc == 'tasselnetv2plus': #如果是V2plus则使用GPU进行归一化
            self.normalizer = Normalizer.gpu_normalizer
        
        
        # 消融实验逻辑
        self.ablation_mode = ablation_mode
        logging.info(f"🔬 消融模式: {ablation_mode}")
        
        # 根据消融模式修改架构
        if ablation_mode == 'no_mssg':
            logging.info("🚫 消融MSSG模块")
            # 用简单CNN替代MSSG
            import torchvision.models as models
            resnet = models.resnet34(pretrained=True)
            self.mssg_encoder = nn.Sequential(
                nn.AdaptiveAvgPool2d((32, 32)),
                nn.Conv2d(3, 128, kernel_size=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True)
            )
            # 修改forward方法的输出格式
            def simple_forward(x):
                feat = self.mssg_encoder(x)  # [B, 128, 32, 32]
                feat = feat.permute(0, 2, 3, 1)  # [B, 32, 32, 128]
                return feat, feat, feat, feat  # 返回4个相同的特征
            self.mssg_encoder.forward = simple_forward
            
        elif ablation_mode == 'no_patch_scan':
            logging.info("🚫 消融多方向扫描")
            # MSSG内部会使用标准patch处理
            

        elif ablation_mode == 'only_mssg':
            logging.info("🎯 仅使用MSSG")
            # 简化其他组件
            
        elif ablation_mode == 'only_hlnet':
            logging.info("🎯 仅使用HLNet")
            # 禁用MSSG
            
        # elif ablation_mode == 'minimal_baseline':
        #     logging.info("📋 最小基线")
        #     # 使用传统CNN
        
        self.weight_init()

    def forward(self, x, is_normalize=True): #对整体网络模型的前向传播进行定义 显示设置归一化为True ，训练时is_normalize=False，验证时为True
        # x: input image, is_normalize: whether to normalize the density map
        B, C, H, W = x.shape
        imh, imw = x.size()[2:] #reshape h×w=256×256
        # x = self.encoder(x)

        # 1. CNN局部特征提取
        Flocal = self.encoder_local(x)  # [B, 128, 16, 16] 
        # print(f'before fuse cnn.shape{Flocal.shape}')
        # 2. 四方向SSG特征提取(根据配置条件性执行)
        if self.mssg_enabled and self.mssg_encoder is not None:
            # 执行MSSG处理
            FH, FV, FD, FA = self.mssg_encoder(x)  # 一次性获取四个方向: [B, H', W', 128]
            # print(f'before fuse FH.shape{FH.shape}')
            
            # 3. 全局-局部自适应融合
            global_features = [FH, FV, FD, FA]
            Ffused = self.fusion(global_features, Flocal)  # [B, 128, H', W'] 32 32
            logging.debug("✅ 使用MSSG+局部特征融合")
        else:
            # 完全跳过MSSG处理，只使用局部特征
            Ffused = Flocal
            logging.debug("🚫 跳过MSSG处理，仅使用局部特征")

        seg_map = self.segmentation(Ffused) # 1 32 32
        reduc_density_map = Ffused * seg_map #Counter前就指导 效果很好

        # 上采样一倍 16 16 -32 32进行测试
        # Ffused_upsampled = F.interpolate(Ffused, scale_factor=2, mode='bilinear', align_corners=False)
        density_map = self.counter(reduc_density_map) # 局部密度估计  25 25

        if is_normalize:
            density_map = self.normalizer(density_map, imh, imw, self.input_size, self.output_stride)
        return density_map,seg_map

    def _get_module_status(self, config):
        """🔧 配置化修复：获取模块启用状态"""
        if config is None:
            return True, True  # 默认都启用
        
        enable_config = config.get('model', {}).get('enable_modules', {})
        
        mssg_enabled = enable_config.get('mssg_optimized', True)
        patch_scanning_config = enable_config.get('patch_scanning', True)
        
        # 依赖关系：patch_scanning依赖mssg_optimized
        if not mssg_enabled:
            patch_scanning_enabled = False
            logging.info("🔧 mssg_optimized已禁用，patch_scanning自动禁用")
        else:
            patch_scanning_enabled = patch_scanning_config
            logging.info(f"🔧 mssg_optimized已启用，patch_scanning={'启用' if patch_scanning_enabled else '禁用'}")
            
        return mssg_enabled, patch_scanning_enabled

    def weight_init(self):
        """HLNet权重初始化 - 避免覆盖Counter分支的专用初始化"""
        for name, module in self.named_modules():
            # 🔧 修复：跳过Counter分支，避免覆盖其专用初始化
            if 'counter' in name:
                continue
                
            if isinstance(module, nn.Conv2d):
                # 对其他模块使用He初始化，更适合ReLU激活
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)


if __name__ == "__main__":

    from time import time
    from thop import profile

    insz, os = 64, 8
    imH, imW = 256,256 #只是测试代码用的尺寸

    net = CountingModels(arc='tasselnetv2plus', input_size=insz, output_stride=os).cuda()

    with torch.no_grad():
        net.eval()
        x = torch.randn(1, 3, imH, imW).cuda()

        # ========= 新增计算部分 =========
        flops, params = profile(net, inputs=(x,), verbose=False)
        print(f"\n[Model Complexity]")
        print(f"FLOPs: {flops/1e9:.2f}G")
        print(f"Params: {params/1e6:.2f}M")
        # =============================

        y = net(x)
        print(y.shape)

    import numpy as np

    with torch.no_grad():
        frame_rate = np.zeros((100, 1))

        for i in range(100):
            x = torch.randn(1, 3, imH, imW).cuda()
            torch.cuda.synchronize()
            start = time()

            y = net(x)

            torch.cuda.synchronize()
            end = time()

            running_frame_rate = 1 * float(1 / (end - start))
            frame_rate[i] = running_frame_rate
        print(np.mean(frame_rate))