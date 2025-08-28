#!/usr/bin/env python3
"""
HLNet配置验证器 - 🔧 核心修复工具
检查配置文件的合理性，发现潜在冲突和硬编码问题
"""

import yaml
import os
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple
import re

class HLNetConfigValidator:
    """HLNet配置文件验证器"""
    
    def __init__(self, config_path: str = "hlnet_config_mtc.yaml"):
        self.config_path = Path(config_path)
        self.config = None
        self.errors = []
        self.warnings = []
        self.suggestions = []
        
        # 设置日志
        logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        self.logger = logging.getLogger(__name__)
    
    def load_config(self) -> bool:
        """加载配置文件"""
        try:
            if not self.config_path.exists():
                self.errors.append(f"配置文件不存在: {self.config_path}")
                return False
            
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            
            if not isinstance(self.config, dict):
                self.errors.append("配置文件必须是YAML字典格式")
                return False
            
            self.logger.info(f"✅ 成功加载配置文件: {self.config_path}")
            return True
            
        except yaml.YAMLError as e:
            self.errors.append(f"YAML解析错误: {e}")
            return False
        except Exception as e:
            self.errors.append(f"配置加载失败: {e}")
            return False
    
    def validate_all(self) -> Dict[str, Any]:
        """执行完整验证"""
        if not self.load_config():
            return self._get_validation_report()
        
        self.logger.info("🔍 开始HLNet配置验证...")
        
        # 验证各个部分
        self._validate_model_config()
        self._validate_dataset_config()
        self._validate_training_config()
        self._validate_loss_config()
        self._validate_system_config()
        self._validate_paths()
        self._check_parameter_consistency()
        self._check_hardcoded_values()
        
        return self._get_validation_report()
    
    def _validate_model_config(self):
        """验证模型配置"""
        if not self.config:
            return
        model_config = self.config.get('model', {})
        
        # 检查必需参数
        required_params = ['arc', 'input_size', 'output_stride', 'patch_size']
        for param in required_params:
            if param not in model_config:
                self.errors.append(f"模型配置缺少必需参数: {param}")
        
        # 检查input_size和实际图像尺寸的一致性
        input_size = model_config.get('input_size', 64)
        image_size = self.config.get('preprocessing', {}).get('synchronized_transform', {}).get('image_size', [256, 256])
        
        if isinstance(image_size, list) and len(image_size) >= 2:
            actual_image_size = image_size[0]
            if input_size != 64 and actual_image_size != 256:
                self.warnings.append(f"输入尺寸可能不匹配: model.input_size={input_size}, 实际图像尺寸={actual_image_size}")
        
        # 检查Counter输出尺寸计算
        if input_size == 64:
            expected_counter_output = (32 - 8) // 1 + 1  # 25x25
            self.suggestions.append(f"Counter预期输出尺寸: {expected_counter_output}x{expected_counter_output}")
        
        # 检查归一化策略
        normalize_output = model_config.get('normalize_output', True)
        if normalize_output:
            self.warnings.append("normalize_output=true可能导致预测值过度压缩，建议设为false")
    
    def _validate_dataset_config(self):
        """验证数据集配置"""
        if not self.config:
            return
        datasets_config = self.config.get('datasets', {})
        
        if not datasets_config:
            self.errors.append("缺少datasets配置")
            return
        
        # 检查环境变量
        root_dir = datasets_config.get('root_dir', '')
        if '${' in root_dir:
            env_var = re.search(r'\$\{([^:}]+)', root_dir)
            if env_var:
                env_name = env_var.group(1)
                if not os.getenv(env_name):
                    self.warnings.append(f"环境变量 {env_name} 未设置，将使用默认值")
        
        # 检查数据集路径
        valid_datasets = 0
        for name, dataset_config in datasets_config.items():
            if name in ['root_dir', 'bbox_to_point_strategy']:
                continue
            
            if isinstance(dataset_config, dict):
                if 'train' in dataset_config and 'val' in dataset_config:
                    valid_datasets += 1
                    # 检查路径存在性（如果可能）
                    self._check_dataset_paths(name, dataset_config)
        
        if valid_datasets == 0:
            self.errors.append("没有找到有效的数据集配置（必须包含train和val部分）")
    
    def _validate_training_config(self):
        """验证训练配置"""
        if not self.config:
            return
        training_config = self.config.get('training', {})
        
        if not training_config:
            self.errors.append("缺少training配置")
            return
        
        # 检查学习率配置
        base_lr = training_config.get('learning_rate', 3e-4)
        layer_lr_multipliers = training_config.get('layer_lr_multipliers', {})
        
        # 检查Counter学习率是否过高
        counter_lr_mult = layer_lr_multipliers.get('counter', 1.0)
        if counter_lr_mult > 2.0:
            self.warnings.append(f"Counter学习率倍数过高 ({counter_lr_mult})，可能导致训练不稳定")
        
        # 检查梯度裁剪配置
        grad_config = training_config.get('gradient_clipping', {})
        global_max_norm = grad_config.get('global_max_norm', 1.0)
        
        if global_max_norm < 1.0:
            self.warnings.append(f"全局梯度裁剪阈值过小 ({global_max_norm})，可能限制模型学习")
        elif global_max_norm > 10.0:
            self.warnings.append(f"全局梯度裁剪阈值过大 ({global_max_norm})，可能无法防止梯度爆炸")
        
        # 检查批次大小
        batch_size = training_config.get('batch_size', 8)
        if batch_size < 4:
            self.warnings.append(f"批次大小过小 ({batch_size})，可能影响BatchNorm效果")
        elif batch_size > 32:
            self.warnings.append(f"批次大小过大 ({batch_size})，注意显存使用")
        
        # 检查权重衰减
        weight_decay = training_config.get('weight_decay', 1e-4)
        # 确保权重衰减是数值类型
        try:
            weight_decay = float(weight_decay)
            if weight_decay > 1e-3:
                self.warnings.append(f"权重衰减过大 ({weight_decay})，可能过度正则化")
        except (ValueError, TypeError):
            self.errors.append(f"权重衰减必须是数值类型，当前为: {type(weight_decay)}")
    
    def _validate_loss_config(self):
        """验证损失函数配置"""
        if not self.config:
            return
        loss_config = self.config.get('loss', {})
        
        if not loss_config:
            self.warnings.append("缺少loss配置，将使用默认值")
            return
        
        # 检查损失权重
        count_weight = loss_config.get('count_loss_weight', 1.0)
        density_weight = loss_config.get('density_loss_weight', 0.5)
        seg_weight = loss_config.get('seg_loss_weight', 0.1)
        
        total_weight = count_weight + density_weight + seg_weight
        if total_weight > 3.0:
            self.warnings.append(f"损失权重总和过大 ({total_weight:.1f})，可能导致损失数值过大")
        
        # 检查损失类型
        count_loss_type = loss_config.get('count_loss_type', 'l1')
        if count_loss_type not in ['l1', 'l2', 'smooth_l1', 'huber']:
            self.errors.append(f"不支持的计数损失类型: {count_loss_type}")
        
        # 检查损失类型与评估指标的一致性
        if count_loss_type != 'l1':
            self.suggestions.append("建议使用l1损失类型与MAE评估指标保持一致")
    
    def _validate_system_config(self):
        """验证系统配置"""
        if not self.config:
            return
        system_config = self.config.get('system', {})
        
        # 检查CUDA设置
        cuda_config = system_config.get('cuda_optimization', {})
        if cuda_config.get('allow_tf32', True):
            self.suggestions.append("TF32已启用，可提高性能但可能影响数值精度")
        
        # 检查随机种子
        seed = system_config.get('seed', 42)
        deterministic = system_config.get('deterministic', False)
        if not deterministic:
            self.suggestions.append("建议启用deterministic模式以提高结果可复现性")
    
    def _validate_paths(self):
        """验证路径配置"""
        if not self.config:
            return
        # 检查保存目录
        save_dir = self.config.get('training', {}).get('save_dir', './hlnet_checkpoints')
        log_dir = self.config.get('training', {}).get('log_dir', './hlnet_logs')
        
        for path_name, path_value in [('save_dir', save_dir), ('log_dir', log_dir)]:
            if not path_value:
                self.errors.append(f"{path_name}不能为空")
            elif not isinstance(path_value, str):
                self.errors.append(f"{path_name}必须是字符串类型")
    
    def _check_parameter_consistency(self):
        """检查参数一致性"""
        if not self.config:
            return
        # 检查学习率和调度器的一致性
        training_config = self.config.get('training', {})
        scheduler_type = training_config.get('scheduler', 'cosine_restart')
        base_lr = training_config.get('learning_rate', 3e-4)
        eta_min = training_config.get('eta_min', 1e-6)
        
        if eta_min >= base_lr:
            self.errors.append(f"eta_min ({eta_min}) 不能大于等于 base_lr ({base_lr})")
        
        # 检查早停和调度器的一致性
        early_stop_patience = training_config.get('early_stopping', {}).get('patience', 20)
        scheduler_patience = training_config.get('T_0', 20)
        
        if early_stop_patience < scheduler_patience:
            self.warnings.append(f"早停patience ({early_stop_patience}) 小于调度器周期 ({scheduler_patience})，可能过早停止")
    
    def _check_hardcoded_values(self):
        """检查硬编码值"""
        if not self.config:
            return
        hardcoded_checks = [
            # 检查模型中的硬编码
            (self.config.get('model', {}).get('input_size'), 64, "model.input_size", "考虑根据数据集特点调整"),
            (self.config.get('model', {}).get('output_stride'), 8, "model.output_stride", "考虑尝试不同的输出步长"),
            
            # 检查训练中的硬编码
            (self.config.get('training', {}).get('batch_size'), 8, "training.batch_size", "可根据显存大小调整"),
            (self.config.get('training', {}).get('num_workers'), 4, "training.num_workers", "可根据CPU核心数调整"),
            
            # 检查系统中的硬编码
            (self.config.get('system', {}).get('seed'), 42, "system.seed", "考虑使用不同种子进行多次实验"),
        ]
        
        for value, expected_hardcode, config_path, suggestion in hardcoded_checks:
            if value == expected_hardcode:
                self.suggestions.append(f"检测到可能的硬编码值: {config_path}={value} - {suggestion}")
    
    def _check_dataset_paths(self, dataset_name: str, dataset_config: Dict):
        """检查数据集路径（如果环境变量已设置）"""
        try:
            # 简单的路径存在性检查
            for split in ['train', 'val', 'test']:
                if split in dataset_config:
                    images_dir = dataset_config[split].get('images_dir', '')
                    annotations_file = dataset_config[split].get('annotations_file', '')
                    
                    # 解析环境变量
                    resolved_images_dir = self._resolve_env_vars(images_dir)
                    resolved_annotations_file = self._resolve_env_vars(annotations_file)
                    
                    if resolved_images_dir and not Path(resolved_images_dir).exists():
                        self.warnings.append(f"数据集 {dataset_name} 的 {split} 图像目录不存在: {resolved_images_dir}")
                    
                    if resolved_annotations_file and not Path(resolved_annotations_file).exists():
                        self.warnings.append(f"数据集 {dataset_name} 的 {split} 标注文件不存在: {resolved_annotations_file}")
        
        except Exception as e:
            self.warnings.append(f"检查数据集路径时出错: {e}")
    
    def _resolve_env_vars(self, path_str: str) -> str:
        """解析环境变量"""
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
    
    def _get_validation_report(self) -> Dict[str, Any]:
        """生成验证报告"""
        return {
            'status': 'passed' if not self.errors else 'failed',
            'errors': self.errors,
            'warnings': self.warnings,
            'suggestions': self.suggestions,
            'summary': {
                'total_errors': len(self.errors),
                'total_warnings': len(self.warnings),
                'total_suggestions': len(self.suggestions)
            }
        }
    
    def print_report(self, report: Dict[str, Any]):
        """打印验证报告"""
        status = report['status']
        summary = report['summary']
        
        print(f"\n{'='*60}")
        print(f"🔍 HLNet配置验证报告")
        print(f"{'='*60}")
        print(f"📁 配置文件: {self.config_path}")
        print(f"📊 验证状态: {'✅ 通过' if status == 'passed' else '❌ 失败'}")
        print(f"📈 统计信息: {summary['total_errors']}个错误, {summary['total_warnings']}个警告, {summary['total_suggestions']}个建议")
        
        # 打印错误
        if report['errors']:
            print(f"\n❌ 错误 ({len(report['errors'])}):")
            for i, error in enumerate(report['errors'], 1):
                print(f"   {i}. {error}")
        
        # 打印警告
        if report['warnings']:
            print(f"\n⚠️  警告 ({len(report['warnings'])}):")
            for i, warning in enumerate(report['warnings'], 1):
                print(f"   {i}. {warning}")
        
        # 打印建议
        if report['suggestions']:
            print(f"\n💡 建议 ({len(report['suggestions'])}):")
            for i, suggestion in enumerate(report['suggestions'], 1):
                print(f"   {i}. {suggestion}")
        
        print(f"\n{'='*60}")
        
        if status == 'passed':
            print("✅ 配置验证通过！可以开始训练。")
        else:
            print("❌ 配置验证失败！请先修复上述错误。")
        
        print(f"{'='*60}\n")

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='HLNet配置验证器')
    parser.add_argument('--config', '-c', type=str, default='hlnet_config_mtc.yaml',
                       help='配置文件路径 (默认: hlnet_config_mtc.yaml)')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='只显示错误，不显示警告和建议')
    
    args = parser.parse_args()
    
    # 创建验证器
    validator = HLNetConfigValidator(args.config)
    
    # 执行验证
    report = validator.validate_all()
    
    # 打印报告
    if args.quiet:
        # 只显示错误
        if report['errors']:
            print("❌ 配置验证失败:")
            for error in report['errors']:
                print(f"   - {error}")
        else:
            print("✅ 配置验证通过")
    else:
        validator.print_report(report)
    
    # 返回退出码
    return 0 if report['status'] == 'passed' else 1

if __name__ == "__main__":
    exit(main()) 