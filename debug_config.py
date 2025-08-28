#!/usr/bin/env python3
"""
调试配置解析，特别是root_dir的处理
"""
import os
import re
import yaml

# 设置环境变量（模拟训练脚本的设置）
os.environ['DATASET_ROOT'] = '/root/autodl-tmp'

# 读取配置文件
with open('configs/mtc_no_mssg_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 环境变量解析函数（复制自训练脚本）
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

print("=== 配置解析调试 ===")
print(f"环境变量 DATASET_ROOT: {os.getenv('DATASET_ROOT')}")

datasets_config = config.get('datasets', {})
root_dir = datasets_config.get('root_dir', '')
print(f"原始 root_dir: {root_dir}")

resolved_root_dir = resolve_env_vars(root_dir)
print(f"解析后 root_dir: {resolved_root_dir}")

# 检查MTC2配置
mtc2_config = datasets_config.get('MTC2', {})
print(f"\nMTC2配置:")
print(f"  train annotations: {mtc2_config.get('train', {}).get('annotations_file', '')}")
print(f"  train images_dir: {mtc2_config.get('train', {}).get('images_dir', '')}")

# 解析train配置
train_annotations = resolve_env_vars(mtc2_config['train']['annotations_file'])
train_images_dir = resolve_env_vars(mtc2_config['train']['images_dir'])
print(f"\n解析后:")
print(f"  train annotations: {train_annotations}")
print(f"  train images_dir: {train_images_dir}")

print(f"\n问题分析:")
print(f"  base_path将被设置为: {resolved_root_dir}")
print(f"  期望的完整路径应该是: /root/autodl-tmp/MTC2")
print(f"  是否匹配: {'✅' if resolved_root_dir == '/root/autodl-tmp/MTC2' else '❌'}")