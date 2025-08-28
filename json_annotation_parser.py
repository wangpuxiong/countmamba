import xml.etree.ElementTree as ET
import os
import json
from typing import Dict, List, Tuple, Optional, Union
import logging
from pathlib import Path

class JSONAnnotationParser:
    """
    JSON标注文件解析器
    支持PASCAL VOC格式的JSON标注文件解析
    """
    
    def __init__(self, base_path: str = ""):
        """
        初始化JSON解析器
        
        Args:
            base_path: 数据集根目录路径
        """
        self.base_path = Path(base_path) if base_path else Path(".")
        self.supported_formats = ['json', 'JSON']
        
        # 边界框到关键点的转换策略
        self.bbox_to_point_strategies = {
            'center': self._bbox_to_center_point,
            'top_left': self._bbox_to_top_left_point,
            'bottom_center': self._bbox_to_bottom_center_point,
            'random': self._bbox_to_random_point
        }
        
        logging.info(f"📄 JSON标注解析器初始化完成")
        logging.info(f"   - 基础路径: {self.base_path}")
        logging.info(f"   - 支持格式: {self.supported_formats}")
        logging.info(f"   - 转换策略: {list(self.bbox_to_point_strategies.keys())}")
    
    def parse_json_file(self, json_path: Union[str, Path]) -> Dict:
        """
        解析单个JSON文件
        
        Args:
            json_path: JSON文件路径
            
        Returns:
            解析后的标注信息字典
        """
        try:
            # 确保路径正确
            if not os.path.isabs(json_path):
                json_path = self.base_path / json_path
            
            if not os.path.exists(json_path):
                raise FileNotFoundError(f"JSON文件不存在: {json_path}")
            
            # 解析JSON文件
            tree = ET.parse(json_path)
            root = tree.getroot()
            
            # 提取基本信息
            annotation = {
                'filename': self._get_text_safe(root, 'filename'),
                'path': self._get_text_safe(root, 'path'),
                'size': self._parse_size(root),
                'objects': self._parse_objects(root)
            }
            
            # 计算统计信息
            annotation['count'] = len(annotation['objects'])
            annotation['class_counts'] = self._count_classes(annotation['objects'])
            
            return annotation
            
        except ET.ParseError as e:
            logging.error(f"JSON解析错误 {json_path}: {e}")
            raise
        except Exception as e:
            logging.error(f"解析JSON文件失败 {json_path}: {e}")
            raise
    
    def parse_file_list(self, file_list_path: str, 
                       bbox_to_point_strategy: str = 'center') -> Dict[str, Dict]:
        """
        解析文件列表格式的标注
        
        Args:
            file_list_path: 文件列表路径 (如train.txt, val.txt)
            bbox_to_point_strategy: 边界框到关键点的转换策略
            
        Returns:
            标注信息字典 {image_name: annotation_info}
        """
        if not os.path.exists(file_list_path):
            raise FileNotFoundError(f"文件列表不存在: {file_list_path}")
        
        annotations = {}
        
        with open(file_list_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        logging.info(f"📋 开始解析文件列表: {file_list_path}")
        logging.info(f"   - 总文件数: {len(lines)}")
        logging.info(f"   - 转换策略: {bbox_to_point_strategy}")
        
        for line_idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
                
            try:
                # 解析每行：图像路径\t标注路径
                parts = line.split('\t')
                if len(parts) != 2:
                    logging.warning(f"跳过格式错误的行 {line_idx + 1}: {line}")
                    continue
                
                image_path, json_path = parts
                
                # 获取图像文件名
                image_name = os.path.basename(image_path)
                
                # 解析JSON文件
                full_json_path = self.base_path / json_path.lstrip('/')
                json_annotation = self.parse_json_file(full_json_path)
                
                # 转换为兼容格式
                compatible_annotation = self._convert_to_compatible_format(
                    json_annotation, bbox_to_point_strategy
                )
                
                annotations[image_name] = compatible_annotation
                
            except Exception as e:
                logging.error(f"解析第{line_idx + 1}行失败: {line}, 错误: {e}")
                continue
        
        logging.info(f"✅ 文件列表解析完成: {len(annotations)} 个有效标注")
        return annotations
    
    def _get_text_safe(self, element: ET.Element, tag: str, default: str = "") -> str:
        """安全获取XML元素的文本内容"""
        child = element.find(tag)
        return child.text if child is not None and child.text else default
    
    def _parse_size(self, root: ET.Element) -> Dict[str, int]:
        """解析图像尺寸信息"""
        size_elem = root.find('size')
        if size_elem is None:
            return {'width': 0, 'height': 0, 'depth': 3}
        
        return {
            'width': int(self._get_text_safe(size_elem, 'width', '0')),
            'height': int(self._get_text_safe(size_elem, 'height', '0')),
            'depth': int(self._get_text_safe(size_elem, 'depth', '3'))
        }
    
    def _parse_objects(self, root: ET.Element) -> List[Dict]:
        """解析所有目标对象"""
        objects = []
        
        for obj in root.findall('object'):
            obj_info = {
                'name': self._get_text_safe(obj, 'name'),
                'pose': self._get_text_safe(obj, 'pose', 'Unspecified'),
                'truncated': int(self._get_text_safe(obj, 'truncated', '0')),
                'difficult': int(self._get_text_safe(obj, 'Difficult', '0')),
                'bbox': self._parse_bbox(obj)
            }
            objects.append(obj_info)
        
        return objects
    
    def _parse_bbox(self, obj: ET.Element) -> Dict[str, int]:
        """解析边界框信息"""
        bbox_elem = obj.find('bndbox')
        if bbox_elem is None:
            return {'xmin': 0, 'ymin': 0, 'xmax': 0, 'ymax': 0}
        
        return {
            'xmin': int(self._get_text_safe(bbox_elem, 'xmin', '0')),
            'ymin': int(self._get_text_safe(bbox_elem, 'ymin', '0')),
            'xmax': int(self._get_text_safe(bbox_elem, 'xmax', '0')),
            'ymax': int(self._get_text_safe(bbox_elem, 'ymax', '0'))
        }
    
    def _count_classes(self, objects: List[Dict]) -> Dict[str, int]:
        """统计各类别的数量"""
        class_counts = {}
        for obj in objects:
            class_name = obj['name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        return class_counts
    
    def _convert_to_compatible_format(self, json_annotation: Dict, 
                                    bbox_to_point_strategy: str) -> Dict:
        """
        将JSON标注转换为兼容现有系统的格式
        
        Args:
            json_annotation: 解析后的JSON标注
            bbox_to_point_strategy: 边界框到关键点的转换策略
            
        Returns:
            兼容格式的标注信息
        """
        # 转换边界框到关键点
        points = []
        for obj in json_annotation['objects']:
            point = self._bbox_to_point(obj['bbox'], bbox_to_point_strategy)
            points.append(point)
        
        # 构建兼容格式
        compatible = {
            'count': json_annotation['count'],
            'points': points,
            'crop_type': self._infer_crop_type(json_annotation['objects']),
            'image_size': json_annotation['size'],
            'class_counts': json_annotation['class_counts'],
            # 保留原始信息
            'original_objects': json_annotation['objects'],
            'source_format': 'json'
        }
        
        return compatible
    
    def _bbox_to_point(self, bbox: Dict[str, int], strategy: str) -> Dict[str, int]:
        """
        将边界框转换为关键点
        
        Args:
            bbox: 边界框信息
            strategy: 转换策略
            
        Returns:
            关键点坐标
        """
        if strategy not in self.bbox_to_point_strategies:
            logging.warning(f"未知的转换策略: {strategy}, 使用默认策略: center")
            strategy = 'center'
        
        return self.bbox_to_point_strategies[strategy](bbox)
    
    def _bbox_to_center_point(self, bbox: Dict[str, int]) -> Dict[str, int]:
        """边界框中心点"""
        return {
            'x': (bbox['xmin'] + bbox['xmax']) // 2,
            'y': (bbox['ymin'] + bbox['ymax']) // 2
        }
    
    def _bbox_to_top_left_point(self, bbox: Dict[str, int]) -> Dict[str, int]:
        """边界框左上角点"""
        return {
            'x': bbox['xmin'],
            'y': bbox['ymin']
        }
    
    def _bbox_to_bottom_center_point(self, bbox: Dict[str, int]) -> Dict[str, int]:
        """边界框底部中心点"""
        return {
            'x': (bbox['xmin'] + bbox['xmax']) // 2,
            'y': bbox['ymax']
        }
    
    def _bbox_to_random_point(self, bbox: Dict[str, int]) -> Dict[str, int]:
        """边界框内随机点"""
        import random
        return {
            'x': random.randint(bbox['xmin'], bbox['xmax']),
            'y': random.randint(bbox['ymin'], bbox['ymax'])
        }
    
    def _infer_crop_type(self, objects: List[Dict]) -> str:
        """
        根据对象类别推断作物类型
        
        Args:
            objects: 对象列表
            
        Returns:
            推断的作物类型
        """
        # 类别名称到作物类型的映射
        class_to_crop = {
            'ear': 'wheat',
            'wheat': 'wheat',
            'corn': 'maize',
            'maize': 'maize',
            'sorghum': 'sorghum'
        }
        
        # 统计类别
        class_counts = {}
        for obj in objects:
            class_name = obj['name'].lower()
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # 选择最多的类别
        if class_counts:
            most_common_class = max(class_counts.keys(), key=lambda x: class_counts[x])
            return class_to_crop.get(most_common_class, 'wheat')
        
        return 'wheat'  # 默认值
    
    def save_as_json(self, annotations: Dict[str, Dict], 
                    output_path: str, indent: int = 2) -> None:
        """
        将解析后的标注保存为JSON格式
        
        Args:
            annotations: 标注信息字典
            output_path: 输出JSON文件路径
            indent: JSON缩进
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(annotations, f, indent=indent, ensure_ascii=False)
            
            logging.info(f"💾 标注已保存为JSON: {output_path}")
            logging.info(f"   - 图像数量: {len(annotations)}")
            
        except Exception as e:
            logging.error(f"保存JSON文件失败: {e}")
            raise
    
    def validate_annotations(self, annotations: Dict[str, Dict]) -> Dict:
        """
        验证标注数据的完整性和正确性
        
        Args:
            annotations: 标注信息字典
            
        Returns:
            验证结果报告
        """
        report = {
            'total_images': len(annotations),
            'total_objects': 0,
            'crop_types': {},
            'class_distribution': {},
            'size_distribution': {},
            'errors': []
        }
        
        for image_name, annotation in annotations.items():
            try:
                # 验证必要字段
                required_fields = ['count', 'points', 'crop_type']
                for field in required_fields:
                    if field not in annotation:
                        report['errors'].append(f"{image_name}: 缺少字段 {field}")
                
                # 统计信息
                count = annotation.get('count', 0)
                report['total_objects'] += count
                
                crop_type = annotation.get('crop_type', 'unknown')
                report['crop_types'][crop_type] = report['crop_types'].get(crop_type, 0) + 1
                
                # 类别分布
                if 'class_counts' in annotation:
                    for class_name, class_count in annotation['class_counts'].items():
                        report['class_distribution'][class_name] = \
                            report['class_distribution'].get(class_name, 0) + class_count
                
                # 尺寸分布
                if 'image_size' in annotation:
                    size = annotation['image_size']
                    size_key = f"{size['width']}x{size['height']}"
                    report['size_distribution'][size_key] = \
                        report['size_distribution'].get(size_key, 0) + 1
                
                # 验证点数和计数一致性
                points = annotation.get('points', [])
                if len(points) != count:
                    report['errors'].append(
                        f"{image_name}: 点数({len(points)})与计数({count})不匹配"
                    )
                
            except Exception as e:
                report['errors'].append(f"{image_name}: 验证错误 - {e}")
        
        # 计算平均值
        if report['total_images'] > 0:
            report['avg_objects_per_image'] = report['total_objects'] / report['total_images']
        
        return report
    
    def print_validation_report(self, report: Dict) -> None:
        """打印验证报告"""
        print("📊 数据验证报告")
        print("=" * 50)
        print(f"总图像数量: {report['total_images']}")
        print(f"总对象数量: {report['total_objects']}")
        print(f"平均每图对象数: {report.get('avg_objects_per_image', 0):.2f}")
        
        print("\n🌾 作物类型分布:")
        for crop_type, count in report['crop_types'].items():
            print(f"  {crop_type}: {count} 张图像")
        
        print("\n📏 类别分布:")
        for class_name, count in report['class_distribution'].items():
            print(f"  {class_name}: {count} 个对象")
        
        print("\n📐 图像尺寸分布:")
        for size, count in report['size_distribution'].items():
            print(f"  {size}: {count} 张图像")
        
        if report['errors']:
            print(f"\n❌ 发现 {len(report['errors'])} 个错误:")
            for error in report['errors'][:10]:  # 只显示前10个错误
                print(f"  - {error}")
            if len(report['errors']) > 10:
                print(f"  ... 还有 {len(report['errors']) - 10} 个错误")
        else:
            print("\n✅ 数据验证通过，无错误发现")


def main():
    """示例用法"""
    # 创建解析器
    parser = JSONAnnotationParser(base_path="/root/autodl-tmp/SHC")
    
    # 解析训练集
    train_annotations = parser.parse_file_list(
        "/root/autodl-tmp/SHC/dataset1_train.txt", 
        bbox_to_point_strategy='center'
    )
    
    # 解析验证集
    val_annotations = parser.parse_file_list(
        "/root/autodl-tmp/SHC/dataset1_test.txt", 
        bbox_to_point_strategy='center'
    )
    
    # 验证数据
    train_report = parser.validate_annotations(train_annotations)
    val_report = parser.validate_annotations(val_annotations)
    
    print("训练集验证报告:")
    parser.print_validation_report(train_report)
    
    print("\n验证集验证报告:")
    parser.print_validation_report(val_report)
    
    # 保存为JSON格式
    parser.save_as_json(train_annotations, "/root/autodl-tmp/SHC/train_annotations.json")
    parser.save_as_json(val_annotations, "/root/autodl-tmp/SHC/val_annotations.json")


if __name__ == "__main__":
    main() 