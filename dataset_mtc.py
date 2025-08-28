#!/usr/bin/env python3
"""
增强版MTC2数据集类
支持.mat格式标注文件的玉米雄穗计数数据集
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from typing import List, Tuple, Optional, Dict, Any, Union
from pathlib import Path
import logging

from data_utils import SynchronizedTransform
from mat_annotation_parser import MATAnnotationParser


class EnhancedMTC2Dataset(Dataset):
    """
    增强版MTC2数据集类
    支持.mat格式标注文件的玉米雄穗计数数据集
    """
    
    def __init__(self, 
                 data_source: str,
                 transform: SynchronizedTransform,
                 load_density_map: bool = False,
                 bbox_to_point_strategy: str = 'center',
                 base_path: str = "",
                 image_dir: Optional[str] = None):
        """
        初始化增强版MTC2数据集
        
        Args:
            data_source: 数据源路径，应该是.txt文件路径
            transform: 同步变换对象
            load_density_map: 是否加载密度图
            bbox_to_point_strategy: 边界框到关键点的转换策略
            base_path: 数据集根目录路径
            image_dir: 图像目录路径
        """
        self.data_source = data_source
        self.transform = transform
        self.load_density_map = load_density_map
        self.bbox_to_point_strategy = bbox_to_point_strategy
        self.base_path = Path(base_path) if base_path else Path(".")
        self.image_dir = image_dir
        
        # 初始化高斯核缓存
        self._gaussian_kernel_cache = {}
        
        # 检测数据源格式并加载标注
        self.annotation_format = self._detect_annotation_format(data_source)
        self.annotations = self._load_annotations()
        
        # 获取图像名称列表
        self.image_names = list(self.annotations.keys())
        
        logging.info(f"🌽 增强版MTC2数据集加载完成:")
        logging.info(f"   - 数据源: {data_source}")
        logging.info(f"   - 标注格式: {self.annotation_format}")
        logging.info(f"   - 样本数量: {len(self.image_names)}")
        logging.info(f"   - 转换策略: {bbox_to_point_strategy}")
        logging.info(f"   - 作物类型: maize (玉米雄穗计数)")
        
    def _detect_annotation_format(self, data_source: str) -> str:
        """
        检测标注文件格式
        
        Args:
            data_source: 数据源路径
            
        Returns:
            标注格式类型：'file_list_mat'
        """
        if not os.path.exists(data_source):
            raise FileNotFoundError(f"数据源文件不存在: {data_source}")
        
        file_extension = os.path.splitext(data_source)[1].lower()
        
        if file_extension == '.txt':
            # 检查是否为文件列表格式
            with open(data_source, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
                if '\t' in first_line or ' ' in first_line:
                    if first_line.split()[-1].endswith('.mat'):
                        return 'file_list_mat'
                    else:
                        raise ValueError(f"不支持的.txt文件格式: {data_source}")
            raise ValueError(f"不支持的.txt文件内容格式: {data_source}")
        
        else:
            raise ValueError(f"不支持的文件格式: {file_extension}")
    
    def _load_annotations(self) -> Dict[str, Dict]:
        """
        根据检测到的格式加载标注
        
        Returns:
            标注信息字典
        """
        if self.annotation_format == 'file_list_mat':
            return self._load_file_list_mat_annotations()
        else:
            raise ValueError(f"未知的标注格式: {self.annotation_format}")
    
    def _load_file_list_mat_annotations(self) -> Dict[str, Dict]:
        """
        加载文件列表+MAT格式的标注
        
        Returns:
            标注信息字典
        """
        logging.info("🌽 加载文件列表+MAT格式标注...")
        
        # 创建MAT解析器
        parser = MATAnnotationParser(base_path=str(self.base_path))
        
        # 解析文件列表
        annotations = parser.parse_file_list(
            self.data_source, 
            bbox_to_point_strategy=self.bbox_to_point_strategy
        )
        
        # 验证数据
        validation_report = parser.validate_annotations(annotations)
        
        if validation_report['errors']:
            logging.warning(f"发现 {len(validation_report['errors'])} 个数据错误")
            for error in validation_report['errors'][:5]:  # 只显示前5个错误
                logging.warning(f"  - {error}")
        
        logging.info(f"✅ MAT格式标注加载完成: {len(annotations)} 个样本")
        return annotations
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        image_name = self.image_names[idx]
        annotation = self.annotations[image_name]
        
        # 根据标注格式确定图像路径
        if self.annotation_format == 'file_list_mat':
            image_path = self._get_image_path_from_mat_format(image_name)
        else:
            # 其他格式使用传统方式
            if self.image_dir is None:
                raise ValueError("需要指定image_dir参数")
            image_path = os.path.join(self.image_dir, image_name)
        
        # 加载图像
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        image = Image.open(image_path).convert('RGB')
        
        # 获取标注信息
        count = annotation['count']
        points = annotation.get('points', [])
        
        # 转换points格式（如果需要）
        keypoints = self._convert_points_to_keypoints(points)
        
        # 🔧 修复数据链路：先应用几何变换，再生成密度图
        # 首先应用几何变换（不包含密度图）
        image_tensor, _ = self.transform(image, None)
        
        # 获取变换后的图像尺寸
        if isinstance(image_tensor, torch.Tensor):
            _, H, W = image_tensor.shape  # [C, H, W]
            transformed_image_size = (W, H)  # PIL格式 (width, height)
        else:
            transformed_image_size = image_tensor.size
        
        # 计算变换后的keypoints
        transformed_keypoints = self._transform_keypoints(keypoints, image.size, transformed_image_size)
        
        # 根据变换后的keypoints生成密度图
        density_map_tensor = None
        if self.load_density_map:
            density_map = self._generate_density_map(transformed_keypoints, transformed_image_size)
            # 🔧 **关键修复：确保密度图格式为3D张量 [1, H, W]**
            density_map_tensor = torch.tensor(density_map, dtype=torch.float32)
            
            # 检查密度图维度并修复
            if density_map_tensor.dim() == 2:
                # 2D -> 3D: [H, W] -> [1, H, W]
                density_map_tensor = density_map_tensor.unsqueeze(0)
            elif density_map_tensor.dim() == 1:
                # 1D -> 3D: [H*W] -> [1, H, W]
                H, W = transformed_image_size[1], transformed_image_size[0]  # (width, height) -> (height, width)
                if density_map_tensor.shape[0] == H * W:
                    density_map_tensor = density_map_tensor.view(1, H, W)
                else:
                    logging.error(f"❌ 无法修复1D密度图: {density_map_tensor.shape}, 期望: {H*W}")
                    density_map_tensor = torch.zeros(1, H, W)
            elif density_map_tensor.dim() > 3:
                # 过多维度，取前三个维度
                density_map_tensor = density_map_tensor.view(1, density_map_tensor.shape[-2], density_map_tensor.shape[-1])
            
            # 确保格式为[1, H, W]
            if density_map_tensor.dim() != 3 or density_map_tensor.shape[0] != 1:
                logging.error(f"❌ 密度图格式修复失败: {density_map_tensor.shape}")
                H, W = transformed_image_size[1], transformed_image_size[0]
                density_map_tensor = torch.zeros(1, H, W)
            
            # 数值稳定性检查
            if torch.isnan(density_map_tensor).any() or torch.isinf(density_map_tensor).any():
                logging.error(f"❌ 密度图包含NaN或Inf，重置为零")
                density_map_tensor = torch.zeros_like(density_map_tensor)
            
            # 确保密度图积分守恒
            if count > 0:
                actual_sum = density_map_tensor.sum().item()
                if actual_sum > 0:
                    scale_factor = count / actual_sum
                    density_map_tensor *= scale_factor
                    
                    # 验证积分守恒
                    final_sum = density_map_tensor.sum().item()
                    logging.debug(f"   🔧 密度图积分守恒: 原始={count}, 缩放前={actual_sum:.4f}, 缩放后={final_sum:.4f}")
        
        # 创建返回样本
        sample = {
            'image': image_tensor,
            'count': torch.tensor(count, dtype=torch.float32),
            'keypoints': torch.tensor(transformed_keypoints, dtype=torch.float32) if transformed_keypoints else torch.zeros((0, 2)),
            'image_name': image_name,
            'crop_type': annotation.get('crop_type', 'maize'),
            'original_size': image.size,
            'transformed_size': transformed_image_size
        }
        
        if density_map_tensor is not None:
            sample['density_map'] = density_map_tensor
        
        return sample
    
    def _get_image_path_from_mat_format(self, image_name: str) -> str:
        """
        从MAT格式中获取图像路径
        
        Args:
            image_name: 图像文件名
            
        Returns:
            图像文件的完整路径
        """
        # 🔧 修复核心问题：使用配置的image_dir作为主要路径源
        if self.image_dir and os.path.exists(self.image_dir):
            img_path = os.path.join(self.image_dir, image_name)
            if os.path.exists(img_path):
                return img_path
        
        # 根据数据源路径推断图像目录
        data_dir = os.path.dirname(self.data_source)
        
        # 检查可能的图像目录（按优先级排序）
        possible_image_dirs = [
            # 🔧 优先使用base_path + train/images的组合
            os.path.join(str(self.base_path), 'train', 'images'),
            os.path.join(str(self.base_path), 'val', 'images'),
            os.path.join(str(self.base_path), 'test', 'images'),
            os.path.join(str(self.base_path), 'images'),
            os.path.join(data_dir, 'images'),
            os.path.join(os.path.dirname(data_dir), 'images')
        ]
        
        for img_dir in possible_image_dirs:
            if img_dir and os.path.exists(img_dir):
                img_path = os.path.join(img_dir, image_name)
                if os.path.exists(img_path):
                    return img_path
        
        # 🔧 修复：如果都找不到，优先使用train子目录而非默认images目录
        fallback_paths = [
            os.path.join(str(self.base_path), 'train', 'images', image_name),
            os.path.join(str(self.base_path), 'val', 'images', image_name),
            os.path.join(str(self.base_path), 'test', 'images', image_name),
            os.path.join(data_dir, 'images', image_name)
        ]
        
        # 返回第一个可能的路径（即使不存在，让错误信息更准确）
        return fallback_paths[0]
    
    def _convert_points_to_keypoints(self, points: List[Dict]) -> List[List[float]]:
        """
        将点格式转换为关键点格式
        
        Args:
            points: 点列表 [{'x': x, 'y': y}, ...]
            
        Returns:
            关键点列表 [[x, y], ...]
        """
        keypoints = []
        for point in points:
            if isinstance(point, dict) and 'x' in point and 'y' in point:
                keypoints.append([float(point['x']), float(point['y'])])
            elif isinstance(point, (list, tuple)) and len(point) >= 2:
                keypoints.append([float(point[0]), float(point[1])])
        return keypoints
    
    def _transform_keypoints(self, keypoints: List[List[float]], 
                           original_size: Tuple[int, int],
                           transformed_size: Tuple[int, int]) -> List[List[float]]:
        """
        根据图像变换调整关键点坐标
        
        Args:
            keypoints: 原始关键点
            original_size: 原始图像尺寸 (width, height)
            transformed_size: 变换后图像尺寸 (width, height)
            
        Returns:
            调整后的关键点
        """
        if not keypoints:
            return []
        
        # 计算缩放比例
        scale_x = transformed_size[0] / original_size[0]
        scale_y = transformed_size[1] / original_size[1]
        
        # 应用缩放
        transformed_keypoints = []
        for kp in keypoints:
            transformed_kp = [kp[0] * scale_x, kp[1] * scale_y]
            transformed_keypoints.append(transformed_kp)
        
        return transformed_keypoints
    
    def _generate_density_map(self, keypoints: List[List[float]], 
                            image_size: Tuple[int, int], 
                            sigma: float = 15.0) -> np.ndarray:
        """
        生成密度图
        
        Args:
            keypoints: 关键点列表
            image_size: 图像尺寸 (width, height)
            sigma: 高斯核标准差
            
        Returns:
            密度图数组
        """
        width, height = image_size
        density_map = np.zeros((height, width), dtype=np.float32)
        
        if not keypoints:
            return density_map
        
        # 获取高斯核
        kernel = self._get_gaussian_kernel(sigma)
        kernel_size = kernel.shape[0]
        kernel_radius = kernel_size // 2
        
        for kp in keypoints:
            x, y = int(round(kp[0])), int(round(kp[1]))
            
            # 确保坐标在图像范围内
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            
            # 计算高斯核的有效区域
            y_min = max(0, y - kernel_radius)
            y_max = min(height, y + kernel_radius + 1)
            x_min = max(0, x - kernel_radius)
            x_max = min(width, x + kernel_radius + 1)
            
            # 计算在高斯核中的对应区域
            kernel_y_min = max(0, kernel_radius - y)
            kernel_y_max = kernel_y_min + (y_max - y_min)
            kernel_x_min = max(0, kernel_radius - x)
            kernel_x_max = kernel_x_min + (x_max - x_min)
            
            # 应用高斯核
            density_map[y_min:y_max, x_min:x_max] += kernel[kernel_y_min:kernel_y_max, kernel_x_min:kernel_x_max]
        
        return density_map
    
    def _get_gaussian_kernel(self, sigma: float) -> np.ndarray:
        """
        获取高斯核（带缓存）
        
        Args:
            sigma: 高斯核标准差
            
        Returns:
            高斯核数组
        """
        if sigma not in self._gaussian_kernel_cache:
            # 计算高斯核大小
            kernel_size = int(2 * np.ceil(3 * sigma) + 1)
            
            # 创建高斯核
            kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
            center = kernel_size // 2
            
            for i in range(kernel_size):
                for j in range(kernel_size):
                    x, y = i - center, j - center
                    kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
            
            # 归一化
            kernel = kernel / np.sum(kernel)
            self._gaussian_kernel_cache[sigma] = kernel
        
        return self._gaussian_kernel_cache[sigma]
    
    def get_statistics(self) -> Dict:
        """
        获取数据集统计信息
        
        Returns:
            统计信息字典
        """
        counts = [ann['count'] for ann in self.annotations.values()]
        
        stats = {
            'total_samples': len(self.annotations),
            'total_objects': sum(counts),
            'avg_objects_per_image': np.mean(counts),
            'min_objects': np.min(counts),
            'max_objects': np.max(counts),
            'std_objects': np.std(counts),
            'crop_type': 'maize',
            'annotation_format': self.annotation_format
        }
        
        return stats


def create_mtc2_dataset(data_source: str,
                       transform: SynchronizedTransform,
                       load_density_map: bool = False,
                       bbox_to_point_strategy: str = 'center',
                       base_path: str = "",
                       image_dir: Optional[str] = None) -> EnhancedMTC2Dataset:
    """
    创建MTC2数据集的便捷函数
    
    Args:
        data_source: 数据源路径
        transform: 同步变换对象
        load_density_map: 是否加载密度图
        bbox_to_point_strategy: 边界框到关键点的转换策略
        base_path: 数据集根目录路径
        image_dir: 图像目录路径
        
    Returns:
        MTC2数据集实例
    """
    return EnhancedMTC2Dataset(
        data_source=data_source,
        transform=transform,
        load_density_map=load_density_map,
        bbox_to_point_strategy=bbox_to_point_strategy,
        base_path=base_path,
        image_dir=image_dir
    )


def main():
    """测试MTC2数据集"""
    from data_utils import SynchronizedTransform
    import torchvision.transforms as transforms
    
    # 创建变换
    transform = SynchronizedTransform(
        image_size=(256, 256)
    )
    
    # 创建数据集
    dataset = create_mtc2_dataset(
        data_source="/root/autodl-tmp/MTC2/train.txt",
        transform=transform,
        load_density_map=True,
        bbox_to_point_strategy='center',
        base_path="/root/autodl-tmp/MTC2"
    )
    
    print(f"🌽 MTC2数据集创建成功:")
    print(f"   - 样本数量: {len(dataset)}")
    
    # 获取统计信息
    stats = dataset.get_statistics()
    print(f"   - 统计信息: {stats}")
    
    # 测试获取样本
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"   - 第一个样本:")
        print(f"     - 图像形状: {sample['image'].shape}")
        print(f"     - 计数: {sample['count']}")
        print(f"     - 关键点数量: {sample['keypoints'].shape[0]}")
        if 'density_map' in sample:
            print(f"     - 密度图形状: {sample['density_map'].shape}")
    
    print("✅ MTC2数据集测试完成!")


if __name__ == "__main__":
    main() 