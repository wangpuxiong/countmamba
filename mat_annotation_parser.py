#!/usr/bin/env python3
"""
MAT标注文件解析器
支持MTC2数据集的.mat格式标注文件解析
用于玉米雄穗计数（MTC）数据集

扩展功能：
- 支持多任务标注格式
- 支持集合预测任务的点标注
- 支持分布回归任务的分布标注
- 支持密度图任务的密度图标注
"""

import os
import json
import numpy as np
from scipy.io import loadmat
from typing import Dict, List, Tuple, Optional, Union
import logging
from pathlib import Path
import random
from scipy.ndimage import gaussian_filter

class MultiTaskMATAnnotationParser:
    """
    多任务MAT标注文件解析器
    支持MTC2数据集的.mat格式标注文件解析，并为多任务学习提供不同格式的标注
    
    支持的任务：
    1. 密度图回归 (Density Map Regression)
    2. 集合预测 (Set Prediction)
    3. 分布回归 (Distribution Regression)
    """
    
    def __init__(self, base_path: str = "", 
                 enable_density_map: bool = False,  # 🔧 默认关闭密度图以提高性能
                 enable_set_prediction: bool = True,  # 🔧 确保集合预测开启
                 enable_distribution_regression: bool = False,  # 🔧 默认关闭分布回归
                 density_map_sigma: float = 3.0,
                 max_count_bins: int = 100):
        """
        初始化多任务MAT解析器
        
        Args:
            base_path: 数据集根目录路径
            enable_density_map: 是否启用密度图标注
            enable_set_prediction: 是否启用集合预测标注
            enable_distribution_regression: 是否启用分布回归标注
            density_map_sigma: 密度图高斯核标准差
            max_count_bins: 分布回归最大计数区间数
        """
        self.base_path = Path(base_path) if base_path else Path(".")
        self.supported_formats = ['mat', 'MAT']
        
        # 多任务配置
        self.enable_density_map = enable_density_map
        self.enable_set_prediction = enable_set_prediction
        self.enable_distribution_regression = enable_distribution_regression
        self.density_map_sigma = density_map_sigma
        self.max_count_bins = max_count_bins
        
        # 边界框到关键点的转换策略
        self.bbox_to_point_strategies = {
            'center': self._bbox_to_center_point,
            'top_left': self._bbox_to_top_left_point,
            'bottom_center': self._bbox_to_bottom_center_point,
            'random': self._bbox_to_random_point
        }
        
        logging.info(f"🌽 多任务MAT标注解析器初始化完成 (MTC2-玉米雄穗计数)")
        logging.info(f"   - 基础路径: {self.base_path}")
        logging.info(f"   - 支持格式: {self.supported_formats}")
        logging.info(f"   - 启用密度图: {enable_density_map}")
        logging.info(f"   - 启用集合预测: {enable_set_prediction}")
        logging.info(f"   - 启用分布回归: {enable_distribution_regression}")
        logging.info(f"   - 密度图高斯核σ: {density_map_sigma}")
        logging.info(f"   - 最大计数区间: {max_count_bins}")
    
    def parse_mat_file(self, mat_path: Union[str, Path]) -> Dict:
        """
        解析单个MAT文件，生成多任务标注
        
        Args:
            mat_path: MAT文件路径
            
        Returns:
            包含多任务标注的字典
        """
        mat_path = Path(mat_path)
            
        if not mat_path.exists():
                raise FileNotFoundError(f"MAT文件不存在: {mat_path}")
            
        try:
            # 读取MAT文件
            mat_data = loadmat(str(mat_path))
            
            # 获取文件信息
            filename = mat_path.stem
            
            # 解析标注数据
            annotation = {
                'filename': filename,
                'file_path': str(mat_path),
                'objects': []
            }
            
            # 查找对象标注 - 🔧 修复：处理MTC2的复杂嵌套结构
            parsing_successful = False
            objects = []
            
            for key in mat_data.keys():
                if key.startswith('__'):
                    continue
                
                data = mat_data[key]
                if isinstance(data, np.ndarray) and data.size > 0:
                    # 🔧 处理MTC2的嵌套结构：annotation[0,0][0][1] 包含边界框数据
                    objects, parsing_successful = self._parse_mtc2_annotation_structure_enhanced(data)
                    if parsing_successful:
                        annotation['objects'] = objects
                        if objects:
                            logging.debug(f"   ✅ 找到 {len(objects)} 个对象")
                        else:
                            logging.debug(f"   📊 零计数样本（负样本）: {os.path.basename(mat_path)}")
                        break
            
            if not parsing_successful:
                logging.warning(f"   ⚠️  MAT文件解析失败: {mat_path}")
                annotation['objects'] = []
            
            # 🔧 确保objects字段被正确设置
            if 'objects' not in annotation or not annotation['objects']:
                annotation['objects'] = []
            
            # 生成多任务标注
            multi_task_annotation = self._generate_multi_task_annotations(annotation)
            
            logging.debug(f"   ✅ 解析MAT文件成功: {filename}")
            logging.debug(f"      - 对象数量: {len(annotation['objects'])}")
            logging.debug(f"      - 总计数: {multi_task_annotation['count']}")
            
            return multi_task_annotation
            
        except Exception as e:
            logging.error(f"   ❌ 解析MAT文件失败: {mat_path}")
            logging.error(f"      错误: {e}")
            raise
    
    def _parse_mtc2_annotation_structure_enhanced(self, data: np.ndarray) -> Tuple[List[Dict], bool]:
        """
        解析MTC2特有的嵌套标注结构（增强版）
        
        Returns:
            Tuple[List[Dict], bool]: (对象列表, 解析是否成功)
        """
        objects = []
        parsing_successful = False
        
        try:
            # MTC2结构：annotation[0,0] -> 结构化数组 -> [0] -> (filename, bbox_array)
            if data.ndim >= 2 and data.size > 0:
                # 获取第一个元素
                first_element = data[0, 0] if data.ndim == 2 else data[0]
                
                # 检查是否是结构化数组
                if hasattr(first_element, 'dtype') and first_element.dtype.names:
                    # 🔧 MTC2结构化数组：查找 'bndbox' 字段
                    if 'bndbox' in first_element.dtype.names:
                        bbox_field = first_element['bndbox'][0]  # 获取bndbox字段
                        parsing_successful = True  # 找到了bndbox字段，解析成功
                        
                        # bbox_field是一个包含数组的容器，需要进一步解包
                        if isinstance(bbox_field, np.ndarray) and bbox_field.size > 0:
                            # 获取实际的边界框数据
                            actual_bbox_data = bbox_field[0] if bbox_field.ndim > 0 else bbox_field
                            if isinstance(actual_bbox_data, np.ndarray):
                                # 即使actual_bbox_data为空，也算解析成功（零计数样本）
                                if actual_bbox_data.size > 0:
                                    objects.extend(self._parse_objects_from_array(actual_bbox_data))
                    else:
                        # 通用处理：遍历所有字段
                        for field_name in first_element.dtype.names:
                            field_data = first_element[field_name]
                            if isinstance(field_data, np.ndarray) and field_data.size > 0:
                                objects.extend(self._parse_objects_from_array(field_data))
                                parsing_successful = True
                
                elif isinstance(first_element, np.ndarray) and first_element.size > 0:
                    # 普通数组，检查是否包含元组
                    if first_element.ndim >= 1:
                        for item in first_element.flat:
                            if isinstance(item, (tuple, list, np.ndarray)) and len(item) >= 2:
                                # 假设第二个元素是边界框数据
                                if len(item) > 1:
                                    bbox_data = item[1]
                                    if isinstance(bbox_data, np.ndarray) and bbox_data.size > 0:
                                        objects.extend(self._parse_objects_from_array(bbox_data))
                                        parsing_successful = True
                                        break
                
        except Exception as e:
            logging.debug(f"   MTC2结构解析异常: {e}")
            parsing_successful = False
        
        return objects, parsing_successful

    def _parse_mtc2_annotation_structure(self, data: np.ndarray) -> List[Dict]:
        """解析MTC2特有的嵌套标注结构"""
        objects = []
        
        try:
            # MTC2结构：annotation[0,0] -> 结构化数组 -> [0] -> (filename, bbox_array)
            if data.ndim >= 2 and data.size > 0:
                # 获取第一个元素
                first_element = data[0, 0] if data.ndim == 2 else data[0]
                
                # 检查是否是结构化数组
                if hasattr(first_element, 'dtype') and first_element.dtype.names:
                    # 🔧 MTC2结构化数组：查找 'bndbox' 字段
                    if 'bndbox' in first_element.dtype.names:
                        bbox_field = first_element['bndbox'][0]  # 获取bndbox字段
                        # bbox_field是一个包含数组的容器，需要进一步解包
                        if isinstance(bbox_field, np.ndarray) and bbox_field.size > 0:
                            # 获取实际的边界框数据
                            actual_bbox_data = bbox_field[0] if bbox_field.ndim > 0 else bbox_field
                            if isinstance(actual_bbox_data, np.ndarray) and actual_bbox_data.size > 0:
                                objects.extend(self._parse_objects_from_array(actual_bbox_data))
                    else:
                        # 通用处理：遍历所有字段
                        for field_name in first_element.dtype.names:
                            field_data = first_element[field_name]
                            if isinstance(field_data, np.ndarray) and field_data.size > 0:
                                objects.extend(self._parse_objects_from_array(field_data))
                
                elif isinstance(first_element, np.ndarray) and first_element.size > 0:
                    # 普通数组，检查是否包含元组
                    if first_element.ndim >= 1:
                        for item in first_element.flat:
                            if isinstance(item, (tuple, list, np.ndarray)) and len(item) >= 2:
                                # 假设第二个元素是边界框数据
                                if len(item) > 1:
                                    bbox_data = item[1]
                                    if isinstance(bbox_data, np.ndarray) and bbox_data.size > 0:
                                        objects.extend(self._parse_objects_from_array(bbox_data))
                                        break
            
            # 如果上述方法都没找到，回退到原始方法
            if not objects:
                objects = self._parse_objects_from_array(data)
                
        except Exception as e:
            logging.debug(f"   MTC2结构解析失败，回退到通用解析: {e}")
            objects = self._parse_objects_from_array(data)
        
        return objects
    
    def _parse_objects_from_array(self, data: np.ndarray) -> List[Dict]:
        """从MAT数组中解析对象"""
        objects = []
        
        try:
            if data.ndim == 2:
                # 假设每行是一个对象，列为 [x, y, width, height] 或 [x, y] 或其他格式
                for row in data:
                    if len(row) >= 2:
                        if len(row) >= 4:
                            # 边界框格式
                            x, y, w, h = row[0], row[1], row[2], row[3]
                            obj = {
                                'type': 'bbox',
                                'x': float(x),
                                'y': float(y),
                                'width': float(w),
                                'height': float(h),
                                'center_x': float(x + w / 2),
                                'center_y': float(y + h / 2)
                            }
                        else:
                            # 点格式
                            x, y = row[0], row[1]
                            obj = {
                                'type': 'point',
                                'x': float(x),
                                'y': float(y),
                                'center_x': float(x),
                                'center_y': float(y)
                            }
                        objects.append(obj)
            
            elif data.ndim == 1:
                # 单个对象
                if len(data) >= 2:
                    if len(data) >= 4:
                        x, y, w, h = data[0], data[1], data[2], data[3]
                        obj = {
                            'type': 'bbox',
                            'x': float(x),
                            'y': float(y),
                            'width': float(w),
                            'height': float(h),
                            'center_x': float(x + w / 2),
                            'center_y': float(y + h / 2)
                        }
                    else:
                        x, y = data[0], data[1]
                        obj = {
                            'type': 'point',
                            'x': float(x),
                            'y': float(y),
                            'center_x': float(x),
                            'center_y': float(y)
                        }
                    objects.append(obj)
        
        except Exception as e:
            logging.warning(f"   ⚠️  解析对象数组失败: {e}")
        
        return objects
    
    def _generate_multi_task_annotations(self, annotation: Dict) -> Dict:
        """
        生成多任务标注
        
        Args:
            annotation: 基础标注信息
            
        Returns:
            多任务标注字典
        """
        objects = annotation['objects']
        count = len(objects)
        
        # 基础标注
        multi_task_annotation = {
            'filename': annotation['filename'],
            'count': count,
            'crop_type': self._infer_crop_type(objects)
        }
        
        # 1. 集合预测标注
        if self.enable_set_prediction:
            points = []
            for obj in objects:
                points.append({
                    'x': obj['center_x'],
                    'y': obj['center_y'],
                    'class': 1  # 玉米雄穗类别
                })
            
            multi_task_annotation['set_prediction'] = {
                'points': points,
                'num_objects': len(points)
            }
        
        # 2. 分布回归标注
        if self.enable_distribution_regression:
            # 创建计数分布
            distribution = self._create_count_distribution(count)
            
            multi_task_annotation['distribution_regression'] = {
                'count_distribution': distribution,
                'expected_count': count,
                'max_count': self.max_count_bins
            }
            
        # 3. 密度图标注 (需要图像尺寸信息)
        if self.enable_density_map:
            # 估算图像尺寸（如果没有提供）
            image_size = self._estimate_image_size(annotation['filename'])
            
            density_map = self._create_density_map(objects, image_size)
            
            multi_task_annotation['density_map'] = {
                'density_map': density_map.tolist(),
                'image_size': image_size,
                'sigma': self.density_map_sigma
            }
        
        return multi_task_annotation
    
    def _create_count_distribution(self, count: int) -> List[float]:
        """
        创建计数分布标注
        
        Args:
            count: 真实计数
            
        Returns:
            计数分布概率数组
        """
        distribution = np.zeros(self.max_count_bins + 1)
        
        # 使用高斯分布围绕真实计数
        sigma = 2.0  # 分布的标准差
        
        for i in range(len(distribution)):
            distribution[i] = np.exp(-((i - count) ** 2) / (2 * sigma ** 2))
        
        # 归一化
        distribution = distribution / np.sum(distribution)
        
        return distribution.tolist()
    
    def _create_density_map(self, objects: List[Dict], image_size: Tuple[int, int]) -> np.ndarray:
        """
        创建密度图标注
        
        Args:
            objects: 对象列表
            image_size: 图像尺寸 (height, width)
            
        Returns:
            密度图数组
        """
        height, width = image_size
        density_map = np.zeros((height, width), dtype=np.float32)
        
        # 为每个对象添加高斯核
        for obj in objects:
            x, y = int(obj['center_x']), int(obj['center_y'])
            
            # 确保坐标在图像范围内
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            
            # 在对象位置放置单位点
            density_map[y, x] = 1.0
        
        # 应用高斯滤波
        density_map = gaussian_filter(density_map, sigma=self.density_map_sigma)
        
        return density_map
    
    def _estimate_image_size(self, filename: str) -> Tuple[int, int]:
        """
        估算图像尺寸
        
        Args:
            filename: 文件名
            
        Returns:
            图像尺寸 (height, width)
        """
        # 尝试从文件名推断
        # 这里可以根据实际数据集的命名规则来优化
        
        # 默认尺寸（可以根据MTC2数据集的实际情况调整）
        default_size = (1080, 1920)  # MTC2数据集的常见尺寸
        
        # 如果有对应的图像文件，可以尝试读取实际尺寸
        possible_image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        for ext in possible_image_extensions:
            image_path = self.base_path / f"{filename}{ext}"
            if image_path.exists():
                try:
                    from PIL import Image
                    with Image.open(image_path) as img:
                        width, height = img.size
                        return (height, width)
                except Exception as e:
                    logging.debug(f"   无法读取图像尺寸: {e}")
        
        return default_size
    
    def _infer_crop_type(self, objects: List[Dict]) -> str:
        """
        推断作物类型
        
        Args:
            objects: 对象列表
            
        Returns:
            作物类型字符串
        """
        return 'maize'  # MTC2数据集专门用于玉米雄穗计数
    
    # 边界框到关键点的转换方法（为了兼容性保留）
    def _bbox_to_center_point(self, bbox: Dict) -> Dict[str, float]:
        """边界框中心点"""
        return {
            'x': bbox['x'] + bbox.get('width', bbox.get('w', 0)) / 2,
            'y': bbox['y'] + bbox.get('height', bbox.get('h', 0)) / 2
        }
    
    def _bbox_to_top_left_point(self, bbox: Dict) -> Dict[str, float]:
        """边界框左上角点"""
        return {
            'x': bbox['x'],
            'y': bbox['y']
        }
    
    def _bbox_to_bottom_center_point(self, bbox: Dict) -> Dict[str, float]:
        """边界框底部中心点"""
        return {
            'x': bbox['x'] + bbox.get('width', bbox.get('w', 0)) / 2,
            'y': bbox['y'] + bbox.get('height', bbox.get('h', 0))
        }
    
    def _bbox_to_random_point(self, bbox: Dict) -> Dict[str, float]:
        """边界框内随机点"""
        w = bbox.get('width', bbox.get('w', 0))
        h = bbox.get('height', bbox.get('h', 0))
        return {
            'x': bbox['x'] + random.uniform(0, w),
            'y': bbox['y'] + random.uniform(0, h)
        }


# 为了兼容性，保留原有的MATAnnotationParser类
class MATAnnotationParser(MultiTaskMATAnnotationParser):
    """
    兼容性包装器，保持原有的MATAnnotationParser接口
    """
    
    def __init__(self, base_path: str = ""):
        super().__init__(base_path=base_path, 
                       enable_density_map=False, 
                       enable_set_prediction=True,  # 🔧 启用集合预测以生成points
                       enable_distribution_regression=False)
    
    def parse_file_list(self, file_list_path: str, 
                       bbox_to_point_strategy: str = 'center') -> Dict[str, Dict]:
        """
        解析文件列表，返回所有图像的标注信息
        
        Args:
            file_list_path: 文件列表路径 (train.txt/val.txt格式)
            bbox_to_point_strategy: 边界框到点的转换策略
        
        Returns:
            Dict[str, Dict]: 图像文件名到标注字典的映射
        """
        logging.info(f"📋 开始解析MTC文件列表: {file_list_path}")
        
        all_annotations = {}
        
        try:
            with open(file_list_path, 'r') as f:
                lines = f.readlines()
            
            for i, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue
                
                # 解析格式: "image_path annotation_path"
                parts = line.split()
                if len(parts) != 2:
                    logging.warning(f"   ⚠️  跳过格式错误的行 {i+1}: {line}")
                    continue
                
                image_path, mat_path = parts
                
                # 提取图像文件名
                image_filename = os.path.basename(image_path)
                
                # 构造完整的MAT文件路径
                # 🔧 修复：正确处理相对路径，确保Path对象转换为字符串
                if mat_path.startswith('/'):
                    # 绝对路径，转换为相对于base_path的路径
                    full_mat_path = os.path.join(str(self.base_path), mat_path.lstrip('/'))
                else:
                    # 相对路径，直接拼接
                    full_mat_path = os.path.join(str(self.base_path), mat_path)
                
                # 解析MAT文件
                try:
                    mat_annotation = self.parse_mat_file(full_mat_path)
                    
                    # 转换为兼容格式
                    compatible_annotation = self._convert_to_compatible_format(
                        mat_annotation, 
                        bbox_to_point_strategy
                    )
                    
                    all_annotations[image_filename] = compatible_annotation
                    
                except Exception as e:
                    logging.warning(f"   ⚠️  跳过无效的MAT文件 {full_mat_path}: {e}")
                    # 对于无效文件，创建空标注
                    all_annotations[image_filename] = {
                        'count': 0,
                        'points': [],
                        'objects': [],
                        'crop_type': 'unknown',
                        'filename': image_filename,
                        'width': 1024,  # 默认尺寸
                        'height': 1024
                    }
        
        except Exception as e:
            logging.error(f"   ❌ 解析文件列表失败: {e}")
            raise
        
        logging.info(f"✅ 解析完成，共 {len(all_annotations)} 个图像")
        return all_annotations
    
    def validate_annotations(self, annotations: Dict[str, Dict]) -> Dict:
        """
        验证标注数据的有效性
        
        Args:
            annotations: 标注数据字典
            
        Returns:
            Dict: 验证报告，包含错误和警告信息
        """
        logging.info(f"🔍 开始验证标注数据，共 {len(annotations)} 个样本")
        
        report = {
            'errors': [],
            'warnings': [],
            'stats': {
                'total_samples': len(annotations),
                'valid_samples': 0,
                'empty_samples': 0,
                'invalid_samples': 0,
                'total_objects': 0,
                'min_count': float('inf'),
                'max_count': 0,
                'avg_count': 0.0
            }
        }
        
        total_count = 0
        
        for image_name, annotation in annotations.items():
            try:
                # 基本字段检查
                if 'count' not in annotation:
                    report['errors'].append(f"{image_name}: 缺少count字段")
                    report['stats']['invalid_samples'] += 1
                    continue
                
                count = annotation['count']
                if not isinstance(count, (int, float)):
                    report['errors'].append(f"{image_name}: count字段类型错误 ({type(count)})")
                    report['stats']['invalid_samples'] += 1
                    continue
                
                # 统计信息
                total_count += count
                report['stats']['total_objects'] += count
                
                if count == 0:
                    report['stats']['empty_samples'] += 1
                else:
                    report['stats']['valid_samples'] += 1
                
                # 更新最小/最大计数
                if count < report['stats']['min_count']:
                    report['stats']['min_count'] = count
                if count > report['stats']['max_count']:
                    report['stats']['max_count'] = count
                
                # 检查点坐标
                if 'points' in annotation:
                    points = annotation['points']
                    if len(points) != count:
                        report['warnings'].append(f"{image_name}: 点数量({len(points)})与count({count})不匹配")
                
                # 检查对象
                if 'objects' in annotation:
                    objects = annotation['objects']
                    if len(objects) != count:
                        report['warnings'].append(f"{image_name}: 对象数量({len(objects)})与count({count})不匹配")
                
                # 检查图像尺寸
                if 'width' not in annotation or 'height' not in annotation:
                    report['warnings'].append(f"{image_name}: 缺少图像尺寸信息")
                
            except Exception as e:
                report['errors'].append(f"{image_name}: 验证过程中发生错误 - {e}")
                report['stats']['invalid_samples'] += 1
        
        # 计算平均值
        if report['stats']['total_samples'] > 0:
            report['stats']['avg_count'] = total_count / report['stats']['total_samples']
        
        # 处理min_count为inf的情况
        if report['stats']['min_count'] == float('inf'):
            report['stats']['min_count'] = 0
        
        # 打印验证报告
        logging.info(f"📊 验证报告:")
        logging.info(f"   - 总样本数: {report['stats']['total_samples']}")
        logging.info(f"   - 有效样本: {report['stats']['valid_samples']}")
        logging.info(f"   - 空样本: {report['stats']['empty_samples']}")
        logging.info(f"   - 无效样本: {report['stats']['invalid_samples']}")
        logging.info(f"   - 总对象数: {report['stats']['total_objects']}")
        logging.info(f"   - 平均计数: {report['stats']['avg_count']:.2f}")
        logging.info(f"   - 计数范围: {report['stats']['min_count']} - {report['stats']['max_count']}")
        logging.info(f"   - 错误数: {len(report['errors'])}")
        logging.info(f"   - 警告数: {len(report['warnings'])}")
        
        return report
    
    def _convert_to_compatible_format(self, mat_annotation: Dict, 
                                    bbox_to_point_strategy: str) -> Dict:
        """
        将MAT标注转换为兼容现有系统的格式
        
        Args:
            mat_annotation: 解析后的MAT标注
            bbox_to_point_strategy: 边界框到关键点的转换策略
            
        Returns:
            兼容格式的标注信息
        """
        # 从多任务标注中提取点信息
        if 'set_prediction' in mat_annotation:
            points = mat_annotation['set_prediction']['points']
        else:
            # 如果没有集合预测标注，从对象生成点
            points = []
            for obj in mat_annotation.get('objects', []):
                if bbox_to_point_strategy in self.bbox_to_point_strategies:
                    point = self.bbox_to_point_strategies[bbox_to_point_strategy](obj)
                points.append(point)
        
        # 构建兼容格式
        compatible = {
            'count': mat_annotation['count'],
            'points': points,
            'crop_type': mat_annotation.get('crop_type', 'maize'),
            'image_size': {
                'width': 1920,
                'height': 1080,
                'depth': 3
            }
        }
        
        return compatible


def main():
    """示例用法"""
    # 创建多任务解析器
    multi_task_parser = MultiTaskMATAnnotationParser(
        base_path="/root/autodl-tmp/MTC2",
        enable_density_map=True,
        enable_set_prediction=True,
        enable_distribution_regression=True
    )
    
    # 解析单个MAT文件
    mat_file = "/root/autodl-tmp/MTC2/annotations/sample.mat"
    if os.path.exists(mat_file):
        multi_task_annotation = multi_task_parser.parse_mat_file(mat_file)
        print(f"🌽 多任务标注示例:")
        print(f"   - 计数: {multi_task_annotation['count']}")
        print(f"   - 作物类型: {multi_task_annotation['crop_type']}")
        
        if 'set_prediction' in multi_task_annotation:
            print(f"   - 集合预测点数: {len(multi_task_annotation['set_prediction']['points'])}")
        
        if 'distribution_regression' in multi_task_annotation:
            print(f"   - 分布回归bins: {len(multi_task_annotation['distribution_regression']['count_distribution'])}")
        
        if 'density_map' in multi_task_annotation:
            print(f"   - 密度图尺寸: {multi_task_annotation['density_map']['image_size']}")
    
    # 兼容性演示
    print("\n🌽 兼容性模式演示:")
    legacy_parser = MATAnnotationParser(base_path="/root/autodl-tmp/MTC2")
    
    # 如果有file list，可以解析
    file_list = "/root/autodl-tmp/MTC2/train.txt"
    if os.path.exists(file_list):
        legacy_annotations = legacy_parser.parse_file_list(file_list)
        print(f"   - 解析的标注数: {len(legacy_annotations)}")
    
    print("\n✅ 多任务MAT标注解析器演示完成！")


if __name__ == "__main__":
    main()