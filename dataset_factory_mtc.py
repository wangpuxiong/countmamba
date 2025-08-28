import os
import json
import logging
from typing import Dict, Optional, Union, Type
from pathlib import Path

from torch.utils.data import Dataset
from dataset_mtc import EnhancedMTC2Dataset
from data_utils import SynchronizedTransform

# 动态导入以避免循环导入
def _import_training_pipeline():
    """动态导入training_pipeline模块"""
    from training_pipeline_wec import PlantCountingDataset
    return PlantCountingDataset


class DatasetFactory:
    """
    数据集工厂类
    自动检测标注格式并选择合适的Dataset类
    """
    
    def __init__(self):
        """初始化数据集工厂"""
        self.supported_formats = {
            'file_list_xml': EnhancedMTC2Dataset,
            'file_list_mat': EnhancedMTC2Dataset,  # 🔧 添加MAT格式支持
            'json': EnhancedMTC2Dataset,  # 使用增强版支持向后兼容
        }
        
        self.dataset_type_mapping = {
            'WEC': 'wheat',
            'WEC2': 'wheat',
            'SHC': 'sorghum',
            'MTC2': 'maize',
            'PLANT': 'maize'  # 通用植物计数默认为wheat
        }
        
        logging.info("🏭 数据集工厂初始化完成")
        logging.info(f"   - 支持格式: {list(self.supported_formats.keys())}")
        logging.info(f"   - 数据集映射: {self.dataset_type_mapping}")
    
    def detect_annotation_format(self, data_source: str) -> str:
        """
        检测标注文件格式
        
        Args:
            data_source: 数据源路径
            
        Returns:
            标注格式类型
        """
        if not os.path.exists(data_source):
            raise FileNotFoundError(f"数据源文件不存在: {data_source}")
        
        file_extension = os.path.splitext(data_source)[1].lower()
        
        if file_extension == '.txt':
            # 检查是否为文件列表格式
            try:
                with open(data_source, 'r', encoding='utf-8') as f:
                    first_line = f.readline().strip()
                    if '\t' in first_line or ' ' in first_line:
                        if first_line.split()[-1].endswith('.xml'):
                            return 'file_list_xml'
                        elif first_line.split()[-1].endswith('.mat'):
                            return 'file_list_mat'  # 🔧 检测MAT格式
                        else:
                            raise ValueError(f"不支持的.txt文件格式: {data_source}")
                    else:
                        raise ValueError(f"不支持的.txt文件内容格式: {data_source}")
            except Exception as e:
                logging.error(f"解析.txt文件失败: {e}")
                raise
        
        elif file_extension == '.json':
            # 检查JSON文件内容格式
            try:
                with open(data_source, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                if isinstance(data, dict):
                    # 检查是否为标准JSON格式
                    sample_key = next(iter(data.keys()))
                    sample_annotation = data[sample_key]
                    
                    if isinstance(sample_annotation, dict):
                        if 'count' in sample_annotation or 'points' in sample_annotation:
                            return 'json'
                        else:
                            return 'legacy_json'
                    else:
                        raise ValueError(f"不支持的JSON格式: {data_source}")
                else:
                    raise ValueError(f"JSON文件应为字典格式: {data_source}")
                    
            except json.JSONDecodeError as e:
                logging.error(f"JSON解析错误: {e}")
                raise
            except Exception as e:
                logging.error(f"解析JSON文件失败: {e}")
                raise
        
        else:
            raise ValueError(f"不支持的文件格式: {file_extension}")
    
    def infer_dataset_type(self, data_source: str, base_path: str = "") -> str:
        """
        根据路径推断数据集类型
        
        Args:
            data_source: 数据源路径
            base_path: 基础路径
            
        Returns:
            数据集类型
        """
        # 从路径中提取数据集名称
        path_parts = Path(data_source).parts
        for part in path_parts:
            part_upper = part.upper()
            for dataset_name in self.dataset_type_mapping:
                if dataset_name in part_upper:
                    return dataset_name
        
        # 从基础路径中提取
        if base_path:
            base_path_parts = Path(base_path).parts
            for part in base_path_parts:
                part_upper = part.upper()
                for dataset_name in self.dataset_type_mapping:
                    if dataset_name in part_upper:
                        return dataset_name
        
        # 默认返回WEC
        return 'WEC'
    
    def create_dataset(self, 
                      data_source: str,
                      transform: SynchronizedTransform,
                      load_density_map: bool = False,
                      bbox_to_point_strategy: str = 'center',
                      base_path: str = "",
                      image_dir: Optional[str] = None,
                      dataset_name: Optional[str] = None,
                      force_format: Optional[str] = None) -> Dataset:
        """
        创建数据集实例
        
        Args:
            data_source: 数据源路径
            transform: 同步变换对象
            load_density_map: 是否加载密度图
            bbox_to_point_strategy: 边界框到关键点的转换策略
            base_path: 数据集根目录路径
            image_dir: 图像目录路径（某些格式需要）
            dataset_name: 数据集名称（用于推断作物类型）
            force_format: 强制使用指定格式
            
        Returns:
            Dataset实例
        """
        # 检测或使用指定的标注格式
        if force_format:
            if force_format not in self.supported_formats:
                raise ValueError(f"不支持的强制格式: {force_format}")
            annotation_format = force_format
        else:
            annotation_format = self.detect_annotation_format(data_source)
        
        # 推断数据集类型
        if dataset_name is None:
            dataset_name = self.infer_dataset_type(data_source, base_path)
        
        # 获取对应的Dataset类
        dataset_class = self.supported_formats[annotation_format]
        
        logging.info(f"🏭 创建数据集:")
        logging.info(f"   - 数据源: {data_source}")
        logging.info(f"   - 标注格式: {annotation_format}")
        logging.info(f"   - 数据集类型: {dataset_name}")
        logging.info(f"   - Dataset类: {dataset_class.__name__}")
        
        # 根据不同的Dataset类创建实例
        if dataset_class == EnhancedMTC2Dataset:
            # 使用增强版WEC数据集
            return EnhancedMTC2Dataset(
                data_source=data_source,
                transform=transform,
                load_density_map=load_density_map,
                bbox_to_point_strategy=bbox_to_point_strategy,
                base_path=base_path,
                image_dir=image_dir
            )
        
        else:
            # 使用动态导入的PlantCountingDataset作为回退
            PlantCountingDataset = _import_training_pipeline()
            
            if image_dir is None:
                raise ValueError("通用植物计数数据集需要指定image_dir参数")
            
            return PlantCountingDataset(
                image_dir=image_dir,
                annotation_file=data_source,
                transform=transform,
                load_density_map=load_density_map
            )
    
    def create_train_val_datasets(self,
                                 train_data_source: str,
                                 val_data_source: str,
                                 transform: SynchronizedTransform,
                                 load_density_map: bool = False,
                                 bbox_to_point_strategy: str = 'center',
                                 base_path: str = "",
                                 train_image_dir: Optional[str] = None,
                                 val_image_dir: Optional[str] = None,
                                 dataset_name: Optional[str] = None) -> tuple:
        """
        创建训练和验证数据集
        
        Args:
            train_data_source: 训练数据源路径
            val_data_source: 验证数据源路径
            transform: 同步变换对象
            load_density_map: 是否加载密度图
            bbox_to_point_strategy: 边界框到关键点的转换策略
            base_path: 数据集根目录路径
            train_image_dir: 训练图像目录路径
            val_image_dir: 验证图像目录路径
            dataset_name: 数据集名称
            
        Returns:
            (train_dataset, val_dataset) 元组
        """
        logging.info("🏭 创建训练和验证数据集...")
        
        # 创建训练数据集
        train_dataset = self.create_dataset(
            data_source=train_data_source,
            transform=transform,
            load_density_map=load_density_map,
            bbox_to_point_strategy=bbox_to_point_strategy,
            base_path=base_path,
            image_dir=train_image_dir,
            dataset_name=dataset_name
        )
        
        # 创建验证数据集
        val_dataset = self.create_dataset(
            data_source=val_data_source,
            transform=transform,
            load_density_map=load_density_map,
            bbox_to_point_strategy=bbox_to_point_strategy,
            base_path=base_path,
            image_dir=val_image_dir,
            dataset_name=dataset_name
        )
        
        logging.info(f"✅ 数据集创建完成:")
        try:
            if hasattr(train_dataset, '__len__') and hasattr(val_dataset, '__len__'):
                logging.info(f"   - 训练集大小: {len(train_dataset)}")  # type: ignore
                logging.info(f"   - 验证集大小: {len(val_dataset)}")  # type: ignore
            else:
                logging.info("   - 数据集大小: 未知")
        except:
            logging.info("   - 数据集大小: 未知")
        
        return train_dataset, val_dataset
    
    def validate_dataset_compatibility(self, dataset: Dataset) -> Dict:
        """
        验证数据集兼容性
        
        Args:
            dataset: 数据集实例
            
        Returns:
            验证结果报告
        """
        report = {
            'dataset_type': type(dataset).__name__,
            'sample_count': len(dataset) if hasattr(dataset, '__len__') else 0,  # type: ignore
            'sample_validation': {'success': True, 'errors': []},
            'format_validation': {'success': True, 'errors': []},
            'compatibility_score': 1.0
        }
        
        try:
            # 测试加载第一个样本
            dataset_len = len(dataset) if hasattr(dataset, '__len__') else 0  # type: ignore
            if dataset_len > 0:
                sample = dataset[0]
                
                # 验证必要字段
                required_fields = ['image', 'count', 'crop_type']
                for field in required_fields:
                    if field not in sample:
                        report['sample_validation']['errors'].append(f"缺少必要字段: {field}")
                        report['sample_validation']['success'] = False
                
                # 验证数据类型
                if 'image' in sample:
                    import torch
                    if not isinstance(sample['image'], torch.Tensor):
                        report['format_validation']['errors'].append("图像不是torch.Tensor类型")
                        report['format_validation']['success'] = False
                
                if 'count' in sample:
                    if not isinstance(sample['count'], torch.Tensor):
                        report['format_validation']['errors'].append("计数不是torch.Tensor类型")
                        report['format_validation']['success'] = False
                
                # 验证作物类型
                if 'crop_type' in sample:
                    valid_crop_types = ['wheat', 'maize', 'sorghum']
                    if sample['crop_type'] not in valid_crop_types:
                        report['format_validation']['errors'].append(
                            f"未知的作物类型: {sample['crop_type']}"
                        )
                        report['format_validation']['success'] = False
            
            # 计算兼容性分数
            total_errors = len(report['sample_validation']['errors']) + len(report['format_validation']['errors'])
            if total_errors == 0:
                report['compatibility_score'] = 1.0
            else:
                report['compatibility_score'] = max(0.0, 1.0 - total_errors * 0.1)
            
        except Exception as e:
            report['sample_validation']['success'] = False
            report['sample_validation']['errors'].append(f"样本加载失败: {e}")
            report['compatibility_score'] = 0.0
        
        return report
    
    def print_compatibility_report(self, report: Dict):
        """打印兼容性报告"""
        print(f"📊 数据集兼容性报告")
        print("=" * 50)
        print(f"数据集类型: {report['dataset_type']}")
        print(f"样本数量: {report['sample_count']}")
        print(f"兼容性分数: {report['compatibility_score']:.2f}")
        
        if report['sample_validation']['success']:
            print("✅ 样本验证: 通过")
        else:
            print("❌ 样本验证: 失败")
            for error in report['sample_validation']['errors']:
                print(f"  - {error}")
        
        if report['format_validation']['success']:
            print("✅ 格式验证: 通过")
        else:
            print("❌ 格式验证: 失败")
            for error in report['format_validation']['errors']:
                print(f"  - {error}")


# 全局数据集工厂实例
_dataset_factory = DatasetFactory()


def create_dataset_auto(data_source: str,
                       transform: SynchronizedTransform,
                       load_density_map: bool = False,
                       bbox_to_point_strategy: str = 'center',
                       base_path: str = "",
                       image_dir: Optional[str] = None,
                       dataset_name: Optional[str] = None) -> Dataset:
    """
    自动创建数据集的便捷函数
    
    Args:
        data_source: 数据源路径
        transform: 同步变换对象
        load_density_map: 是否加载密度图
        bbox_to_point_strategy: 边界框到关键点的转换策略
        base_path: 数据集根目录路径
        image_dir: 图像目录路径
        dataset_name: 数据集名称
        
    Returns:
        Dataset实例
    """
    return _dataset_factory.create_dataset(
        data_source=data_source,
        transform=transform,
        load_density_map=load_density_map,
        bbox_to_point_strategy=bbox_to_point_strategy,
        base_path=base_path,
        image_dir=image_dir,
        dataset_name=dataset_name
    )


def create_train_val_datasets_auto(train_data_source: str,
                                  val_data_source: str,
                                  transform: SynchronizedTransform,
                                  load_density_map: bool = False,
                                  bbox_to_point_strategy: str = 'center',
                                  base_path: str = "",
                                  train_image_dir: Optional[str] = None,
                                  val_image_dir: Optional[str] = None,
                                  dataset_name: Optional[str] = None) -> tuple:
    """
    自动创建训练和验证数据集的便捷函数
    
    Args:
        train_data_source: 训练数据源路径
        val_data_source: 验证数据源路径
        transform: 同步变换对象
        load_density_map: 是否加载密度图
        bbox_to_point_strategy: 边界框到关键点的转换策略
        base_path: 数据集根目录路径
        train_image_dir: 训练图像目录路径
        val_image_dir: 验证图像目录路径
        dataset_name: 数据集名称
        
    Returns:
        (train_dataset, val_dataset) 元组
    """
    return _dataset_factory.create_train_val_datasets(
        train_data_source=train_data_source,
        val_data_source=val_data_source,
        transform=transform,
        load_density_map=load_density_map,
        bbox_to_point_strategy=bbox_to_point_strategy,
        base_path=base_path,
        train_image_dir=train_image_dir,
        val_image_dir=val_image_dir,
        dataset_name=dataset_name
    )


def validate_dataset_auto(dataset: Dataset) -> Dict:
    """
    自动验证数据集兼容性的便捷函数
    
    Args:
        dataset: 数据集实例
        
    Returns:
        验证结果报告
    """
    return _dataset_factory.validate_dataset_compatibility(dataset)


if __name__ == "__main__":
    # 示例用法
    print("数据集工厂模块加载成功") 