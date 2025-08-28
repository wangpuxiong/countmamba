import torch
from torch.utils.data import Dataset
import os
import json
import numpy as np
from PIL import Image
import logging
from typing import Dict, List, Optional, Union, Tuple
from pathlib import Path

from json_annotation_parser import JSONAnnotationParser
from data_utils import SynchronizedTransform


class EnhancedSHCDataset(Dataset):
    """
    增强版SHC数据集类
    支持多种标注格式：
    1. 新格式：文件列表(.txt) + XML标注文件
    2. 旧格式：JSON标注文件（向后兼容）
    """
    
    def __init__(self, 
                 data_source: str,
                 transform: SynchronizedTransform,
                 load_density_map: bool = False,
                 bbox_to_point_strategy: str = 'center',
                 base_path: str = "",
                 image_dir: Optional[str] = None):
        """
        初始化增强版WEC数据集
        
        Args:
            data_source: 数据源路径，可以是：
                        - .txt文件路径（新格式）
                        - .json文件路径（旧格式）
            transform: 同步变换对象
            load_density_map: 是否加载密度图
            bbox_to_point_strategy: 边界框到关键点的转换策略
            base_path: 数据集根目录路径
            image_dir: 图像目录路径（旧格式兼容）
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
        
        logging.info(f"🌾 增强版SHC数据集加载完成:")
        logging.info(f"   - 数据源: {data_source}")
        logging.info(f"   - 标注格式: {self.annotation_format}")
        logging.info(f"   - 样本数量: {len(self.image_names)}")
        logging.info(f"   - 转换策略: {bbox_to_point_strategy}")
        logging.info(f"   - 作物类型: sorghum (高粱穗计数计数)")
        
    def _detect_annotation_format(self, data_source: str) -> str:
        """
        检测标注文件格式
        
        Args:
            data_source: 数据源路径
            
        Returns:
            标注格式类型：'file_list_xml' 或 'json'
        """
        if not os.path.exists(data_source):
            raise FileNotFoundError(f"数据源文件不存在: {data_source}")
        
        file_extension = os.path.splitext(data_source)[1].lower()
        
        if file_extension == '.txt':
            # 检查是否为文件列表格式
            with open(data_source, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
                if '\t' in first_line and first_line.endswith('.xml'):
                    return 'file_list_xml'
                else:
                    raise ValueError(f"不支持的.txt文件格式: {data_source}")
        
        elif file_extension == '.json':
            return 'json'
        
        else:
            raise ValueError(f"不支持的文件格式: {file_extension}")
    
    def _load_annotations(self) -> Dict[str, Dict]:
        """
        根据检测到的格式加载标注
        
        Returns:
            标注信息字典
        """
        if self.annotation_format == 'file_list_xml':
            return self._load_file_list_xml_annotations()
        elif self.annotation_format == 'json':
            return self._load_json_annotations()
        else:
            raise ValueError(f"未知的标注格式: {self.annotation_format}")
    
    def _load_file_list_xml_annotations(self) -> Dict[str, Dict]:
        """
        加载文件列表+XML格式的标注
        
        Returns:
            标注信息字典
        """
        logging.info("📄 加载文件列表+XML格式标注...")
        
        # 创建XML解析器
        parser = JSONAnnotationParser(base_path=str(self.base_path))
        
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
        
        logging.info(f"✅ JSON格式标注加载完成: {len(annotations)} 个样本")
        return annotations
    
    def _load_json_annotations(self) -> Dict[str, Dict]:
        """
        加载JSON格式的标注（向后兼容）
        
        Returns:
            标注信息字典
        """
        logging.info("📄 加载JSON格式标注（向后兼容）...")
        
        with open(self.data_source, 'r', encoding='utf-8') as f:
            annotations = json.load(f)
        
        # 验证JSON格式
        if not isinstance(annotations, dict):
            raise ValueError(f"JSON标注格式错误：期望字典格式，实际为 {type(annotations)}")
        
        # 为JSON格式添加兼容性字段
        for image_name, annotation in annotations.items():
            if 'source_format' not in annotation:
                annotation['source_format'] = 'json'
            if 'crop_type' not in annotation:
                annotation['crop_type'] = 'wheat'
        
        logging.info(f"✅ JSON格式标注加载完成: {len(annotations)} 个样本")
        return annotations
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        image_name = self.image_names[idx]
        annotation = self.annotations[image_name]
        
        # 根据标注格式确定图像路径
        if self.annotation_format == 'file_list_json':
            image_path = self._get_image_path_from_json_format(image_name)
        else:
            # JSON格式使用传统方式
            if self.image_dir is None:
                raise ValueError("JSON格式需要指定image_dir参数")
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
            if 'density_map_path' in annotation:
                # 如果标注中有预生成的密度图路径，仍然需要应用变换
                density_map_path = annotation['density_map_path']
                if not os.path.isabs(density_map_path):
                    density_map_path = os.path.join(os.path.dirname(self.image_dir or ""), density_map_path)
                if os.path.exists(density_map_path):
                    density_map = np.load(density_map_path)
                    # 对预生成的密度图也应用变换
                    _, density_map_tensor = self.transform(image, density_map)
                else:
                    logging.warning(f"找不到密度图文件: {density_map_path}")
            
            # 如果没有预生成密度图或加载失败，从变换后的keypoints生成
            if density_map_tensor is None:
                density_map = self._generate_density_map(transformed_keypoints, transformed_image_size)
                density_map_tensor = torch.tensor(density_map, dtype=torch.float32).unsqueeze(0)
                
                # 确保密度图积分守恒
                if count > 0:
                    actual_sum = density_map_tensor.sum().item()
                    if actual_sum > 0:
                        # 🔧 修复潜在的就地操作：使用.clone()确保不破坏计算图
                        density_map_tensor = density_map_tensor.clone() * (count / actual_sum)
        
        # 🌾 SHC数据集专门为sorghum头准备数据格式
        crop_type = annotation.get('crop_type', 'sorghum')
        
        sample = {
            'image': image_tensor,
            'count': torch.tensor(count, dtype=torch.float32),
            'image_name': image_name,
            'crop_type': crop_type,
            'annotation_format': self.annotation_format,  # 添加格式信息
        }
        
        # 只有在有密度图时才添加该键，避免None值
        if density_map_tensor is not None:
            sample['density_map'] = density_map_tensor
        
        return sample
    
    def _get_image_path_from_json_format(self, image_name: str) -> str:
        """
        从XML格式的标注中获取图像路径
        
        Args:
            image_name: 图像文件名
            
        Returns:
            图像文件的完整路径
        """
        # 从文件列表中查找对应的图像路径
        with open(self.data_source, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split('\t')
                if len(parts) == 2:
                    image_path, xml_path = parts
                    if os.path.basename(image_path) == image_name:
                        # 构建完整的图像路径
                        full_image_path = self.base_path / image_path.lstrip('/')
                        return str(full_image_path)
        
        raise FileNotFoundError(f"在文件列表中找不到图像: {image_name}")
    
    def _convert_points_to_keypoints(self, points: List[Dict]) -> List[Tuple[int, int]]:
        """
        将points格式转换为keypoints格式
        
        Args:
            points: 点列表，格式为 [{'x': x, 'y': y}, ...]
            
        Returns:
            关键点列表，格式为 [(x, y), ...]
        """
        if not points:
            return []
        
        # 检查points的格式
        if isinstance(points[0], dict):
            # 字典格式：{'x': x, 'y': y}
            return [(int(p['x']), int(p['y'])) for p in points]
        elif isinstance(points[0], (list, tuple)):
            # 列表/元组格式：[x, y] 或 (x, y)
            return [(int(p[0]), int(p[1])) for p in points]
        else:
            logging.warning(f"未知的points格式: {type(points[0])}")
            return []
    
    def _transform_keypoints(self, keypoints: List[Tuple[int, int]], 
                           original_size: Tuple[int, int], 
                           transformed_size: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        根据图像变换计算变换后的keypoints坐标
        注意：这是一个简化版本，假设只有resize变换
        
        Args:
            keypoints: 原始关键点列表
            original_size: 原始图像尺寸 (width, height)
            transformed_size: 变换后图像尺寸 (width, height)
            
        Returns:
            变换后的关键点列表
        """
        if not keypoints:
            return []
        
        orig_w, orig_h = original_size
        trans_w, trans_h = transformed_size
        
        # 计算缩放比例
        scale_x = trans_w / orig_w
        scale_y = trans_h / orig_h
        
        # 应用缩放变换
        transformed_keypoints = []
        for x, y in keypoints:
            new_x = int(x * scale_x)
            new_y = int(y * scale_y)
            # 确保坐标在有效范围内
            new_x = max(0, min(new_x, trans_w - 1))
            new_y = max(0, min(new_y, trans_h - 1))
            transformed_keypoints.append((new_x, new_y))
        
        return transformed_keypoints
    
    def _generate_density_map(self, keypoints: List[Tuple[int, int]], 
                            image_size: Tuple[int, int]) -> np.ndarray:
        """
        从关键点生成密度图
        
        Args:
            keypoints: 关键点列表
            image_size: 图像尺寸 (width, height)
            
        Returns:
            密度图数组
        """
        import cv2
        
        w, h = image_size  # PIL Image.size returns (width, height)
        density_map = np.zeros((h, w), dtype=np.float32)
        
        if not keypoints:
            return density_map
        
        # 自适应高斯核大小
        num_points = len(keypoints)
        if num_points > 50:
            kernel_size = 15
        elif num_points > 20:
            kernel_size = 25
        else:
            kernel_size = 35
        
        # 使用缓存的高斯核
        if kernel_size not in self._gaussian_kernel_cache:
            sigma = kernel_size / 6.0
            kernel = cv2.getGaussianKernel(kernel_size, sigma)
            kernel = kernel @ kernel.T
            self._gaussian_kernel_cache[kernel_size] = kernel
        
        kernel = self._gaussian_kernel_cache[kernel_size]
        half_kernel = kernel_size // 2
        
        # 在每个关键点位置添加高斯核
        for x, y in keypoints:
            # 确保坐标在有效范围内
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            
            # 计算高斯核在密度图中的位置
            y_min = max(0, y - half_kernel)
            y_max = min(h, y + half_kernel + 1)
            x_min = max(0, x - half_kernel)
            x_max = min(w, x + half_kernel + 1)
            
            # 计算高斯核的对应区域
            ky_min = max(0, half_kernel - y)
            ky_max = ky_min + (y_max - y_min)
            kx_min = max(0, half_kernel - x)
            kx_max = kx_min + (x_max - x_min)
            
            # 添加高斯核到密度图
            density_map[y_min:y_max, x_min:x_max] += kernel[ky_min:ky_max, kx_min:kx_max]
        
        return density_map
    
    def get_dataset_statistics(self) -> Dict:
        """
        获取数据集统计信息
        
        Returns:
            统计信息字典
        """
        stats = {
            'total_images': len(self.image_names),
            'total_objects': 0,
            'annotation_format': self.annotation_format,
            'crop_types': {},
            'count_distribution': {},
            'class_distribution': {},
            'image_sizes': {}
        }
        
        for image_name in self.image_names:
            annotation = self.annotations[image_name]
            
            # 统计对象数量
            count = annotation['count']
            stats['total_objects'] += count
            
            # 统计作物类型
            crop_type = annotation.get('crop_type', 'sorghum')
            stats['crop_types'][crop_type] = stats['crop_types'].get(crop_type, 0) + 1
            
            # 统计计数分布
            count_range = f"{count//10*10}-{count//10*10+9}"
            stats['count_distribution'][count_range] = stats['count_distribution'].get(count_range, 0) + 1
            
            # 统计类别分布
            if 'class_counts' in annotation:
                for class_name, class_count in annotation['class_counts'].items():
                    stats['class_distribution'][class_name] = \
                        stats['class_distribution'].get(class_name, 0) + class_count
            
            # 统计图像尺寸
            if 'image_size' in annotation:
                size = annotation['image_size']
                size_key = f"{size['width']}x{size['height']}"
                stats['image_sizes'][size_key] = stats['image_sizes'].get(size_key, 0) + 1
        
        # 计算平均值
        if stats['total_images'] > 0:
            stats['avg_objects_per_image'] = stats['total_objects'] / stats['total_images']
        
        return stats
    
    def print_dataset_info(self):
        """打印数据集信息"""
        stats = self.get_dataset_statistics()
        
        print(f"📊 {self.__class__.__name__} 数据集信息")
        print("=" * 50)
        print(f"数据源: {self.data_source}")
        print(f"标注格式: {stats['annotation_format']}")
        print(f"总图像数: {stats['total_images']}")
        print(f"总对象数: {stats['total_objects']}")
        print(f"平均每图对象数: {stats.get('avg_objects_per_image', 0):.2f}")
        
        print("\n🌾 作物类型分布:")
        for crop_type, count in stats['crop_types'].items():
            print(f"  {crop_type}: {count} 张图像")
        
        print("\n📊 计数分布:")
        for count_range, count in sorted(stats['count_distribution'].items()):
            print(f"  {count_range}: {count} 张图像")
        
        if stats['class_distribution']:
            print("\n📏 类别分布:")
            for class_name, count in stats['class_distribution'].items():
                print(f"  {class_name}: {count} 个对象")
        
        if stats['image_sizes']:
            print("\n📐 图像尺寸分布:")
            for size, count in stats['image_sizes'].items():
                print(f"  {size}: {count} 张图像")


def create_shc_dataset(data_source: str, 
                      transform: SynchronizedTransform,
                      load_density_map: bool = False,
                      bbox_to_point_strategy: str = 'center',
                      base_path: str = "",
                      image_dir: Optional[str] = None) -> EnhancedSHCDataset:
    """
    创建SHC数据集的工厂函数
    
    Args:
        data_source: 数据源路径
        transform: 同步变换对象
        load_density_map: 是否加载密度图
        bbox_to_point_strategy: 边界框到关键点的转换策略
        base_path: 数据集根目录路径
        image_dir: 图像目录路径（JSON格式需要）
        
    Returns:
        EnhancedSHCDataset实例
    """
    return EnhancedSHCDataset(
        data_source=data_source,
        transform=transform,
        load_density_map=load_density_map,
        bbox_to_point_strategy=bbox_to_point_strategy,
        base_path=base_path,
        image_dir=image_dir
    )


# 向后兼容性别名
SHCDataset = EnhancedSHCDataset


if __name__ == "__main__":
    # 示例用法
    print("EnhancedSHCDataset模块加载成功") 