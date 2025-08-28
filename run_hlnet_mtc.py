#!/usr/bin/env python3
"""
🚀 HLNet优化训练启动脚本
整合所有修复组件，提供完整的训练和验证流程

修复要点：
1. 统一数据类型管理
2. 鲁棒梯度处理
3. 简化内存管理
4. 消除硬编码问题
5. 优化训练稳定性
"""

import os
import sys
import logging
import torch
import argparse
from pathlib import Path
from datetime import datetime

# 添加当前目录到Python路径
sys.path.insert(0, str(Path(__file__).parent))

def setup_environment():
    """设置运行环境"""
    # CUDA环境优化
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # 禁用TF32以保证数值精度
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print(f"✅ CUDA可用: {torch.cuda.get_device_name()}")
        print(f"   - PyTorch版本: {torch.__version__}")
        print(f"   - 显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    else:
        print("⚠️  CUDA不可用，将使用CPU训练")
    
    # 内存优化
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:64'
    
    print(f"✅ 环境设置完成")

def validate_config(config_path: str):
    """验证配置文件"""
    print(f"🔍 验证配置文件: {config_path}")
    
    try:
        from config_validator_mtc import HLNetConfigValidator
        
        validator = HLNetConfigValidator(config_path)
        report = validator.validate_all()
        
        if report['status'] == 'failed':
            print("❌ 配置验证失败!")
            validator.print_report(report)
            return False
        elif report['summary']['total_warnings'] > 0:
            print("⚠️  配置验证通过，但有警告:")
            validator.print_report(report)
        else:
            print("✅ 配置验证完全通过")
        
        return True
        
    except ImportError:
        print("⚠️  配置验证器未找到，跳过验证")
        return True
    except Exception as e:
        print(f"⚠️  配置验证失败: {e}")
        return True  # 允许继续运行

def check_dependencies():
    """检查依赖项"""
    print("🔍 检查依赖项...")
    
    required_modules = [
        'torch', 'torchvision', 'numpy', 'PIL', 'yaml', 
        'matplotlib', 'tqdm', 'tensorboard'
    ]
    
    missing_modules = []
    for module in required_modules:
        try:
            __import__(module)
        except ImportError:
            missing_modules.append(module)
    
    if missing_modules:
        print(f"❌ 缺少依赖: {', '.join(missing_modules)}")
        print("请运行: pip install " + " ".join(missing_modules))
        return False
    
    print("✅ 所有依赖项已满足")
    return True

def check_model_files():
    """检查模型文件"""
    print("🔍 检查模型文件...")
    
    required_files = [
        'hlnet.py',
        'data_utils.py', 
        'hlnet_training_pipeline_mtc.py'
    ]
    
    missing_files = []
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ 缺少文件: {', '.join(missing_files)}")
        return False
    
    print("✅ 所有必需文件存在")
    return True

def setup_logging(log_dir: str, log_level: str = "INFO"):
    """设置日志系统"""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_path / f'hlnet_optimized_{timestamp}.log'
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ],
        force=True
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"🚀 HLNet优化训练开始 - {timestamp}")
    logger.info(f"📝 日志文件: {log_file}")
    
    return logger

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='HLNet优化训练脚本')
    parser.add_argument('--config', '-c', type=str, default='hlnet_config_mtc.yaml',
                       help='配置文件路径')
    parser.add_argument('--validate-only', action='store_true',
                       help='仅验证配置，不开始训练')
    parser.add_argument('--skip-validation', action='store_true',
                       help='跳过配置验证')
    parser.add_argument('--resume', type=str, default=None,
                       help='从检查点恢复训练')
    parser.add_argument('--test-mode', action='store_true',
                       help='测试模式：只运行几个batch')
    
    args = parser.parse_args()
    
    print("="*60)
    print("🚀 HLNet优化训练系统")
    print("="*60)
    print(f"📁 配置文件: {args.config}")
    print(f"🔧 修复版本: v2.0")
    print(f"📅 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # 1. 环境设置
    print("\n📋 [步骤1] 环境准备")
    setup_environment()
    
    # 2. 依赖检查
    if not check_dependencies():
        sys.exit(1)
    
    # 3. 文件检查
    if not check_model_files():
        sys.exit(1)
    
    # 4. 配置验证
    if not args.skip_validation:
        if not validate_config(args.config):
            if not args.validate_only:
                response = input("是否继续训练？(y/N): ")
                if response.lower() != 'y':
                    sys.exit(1)
    
    if args.validate_only:
        print("✅ 仅验证模式完成")
        sys.exit(0)
    
    # 5. 导入训练模块
    print("\n📋 [步骤2] 加载训练模块")
    try:
        from hlnet_training_pipeline_mtc import StreamlinedHLNetTrainer, load_config, set_seed
        print("✅ 训练模块加载成功")
    except ImportError as e:
        print(f"❌ 无法导入训练模块: {e}")
        print("请确保 hlnet_training_pipeline.py 文件存在且正确")
        sys.exit(1)
    
    # 6. 加载配置
    print("\n📋 [步骤3] 加载配置")
    try:
        config = load_config(args.config)
        print(f"✅ 配置加载成功: {len(config)} 个主要配置项")
        
        # 设置随机种子
        seed = config.get('system', {}).get('seed', 2024)
        set_seed(seed)
        print(f"🎲 随机种子设置: {seed}")
        
    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        sys.exit(1)
    
    # 7. 设置日志
    log_dir = config.get('training', {}).get('log_dir', './hlnet_logs_optimized')
    log_level = config.get('training', {}).get('log_level', 'INFO')
    logger = setup_logging(log_dir, log_level)
    
    # 8. 创建训练器
    print("\n📋 [步骤4] 初始化训练器")
    try:
        trainer = StreamlinedHLNetTrainer(config)
        print("✅ 训练器初始化成功")
        
        logger.info("训练器初始化完成")
        logger.info(f"模型参数: {sum(p.numel() for p in trainer.model.parameters() if p.requires_grad):,}")
        logger.info(f"训练数据: {len(trainer.train_loader)} 批次")
        logger.info(f"验证数据: {len(trainer.val_loader)} 批次")
        
    except Exception as e:
        print(f"❌ 训练器初始化失败: {e}")
        logger.error(f"训练器初始化失败: {e}")
        sys.exit(1)
    
    # 9. 恢复检查点（如果指定）
    if args.resume:
        print(f"\n📋 [步骤5] 恢复检查点: {args.resume}")
        try:
            checkpoint = torch.load(args.resume, map_location='cpu')
            trainer.model.load_state_dict(checkpoint['model_state_dict'])
            trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            trainer.epoch = checkpoint.get('epoch', 1)
            trainer.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            print(f"✅ 从epoch {trainer.epoch}恢复训练")
            logger.info(f"从检查点恢复: epoch={trainer.epoch}, best_loss={trainer.best_val_loss:.4f}")
        except Exception as e:
            print(f"❌ 检查点恢复失败: {e}")
            logger.error(f"检查点恢复失败: {e}")
            sys.exit(1)
    
    # 10. 开始训练
    print("\n📋 [步骤6] 开始训练")
    print("="*60)
    
    try:
        # 测试模式：只训练几个epoch
        if args.test_mode:
            num_epochs = min(3, config.get('training', {}).get('num_epochs', 150))
            print(f"🧪 测试模式：只训练 {num_epochs} 轮")
            logger.info(f"测试模式激活，训练轮数: {num_epochs}")
        else:
            num_epochs = config.get('training', {}).get('num_epochs', 150)
        
        # 执行训练
        trainer.train(num_epochs)
        
        print("\n" + "="*60)
        print("🎉 训练完成!")
        print(f"📊 最佳验证损失: {trainer.best_val_loss:.4f}")
        print(f"📁 检查点保存位置: {trainer.save_dir}")
        print(f"📝 日志保存位置: {log_dir}")
        print("="*60)
        
        logger.info("训练成功完成")
        logger.info(f"最佳验证损失: {trainer.best_val_loss:.4f}")
        logger.info(f"总训练轮数: {trainer.epoch}")
        
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        logger.warning("训练被用户中断")
        
        # 保存中断时的检查点
        try:
            trainer.save_checkpoint(is_best=False)
            print(f"💾 中断检查点已保存到: {trainer.save_dir}")
            logger.info("中断检查点保存成功")
        except Exception as e:
            print(f"❌ 保存中断检查点失败: {e}")
            logger.error(f"保存中断检查点失败: {e}")
    
    except Exception as e:
        print(f"\n❌ 训练过程中发生错误: {e}")
        logger.error(f"训练失败: {e}")
        
        # 尝试保存错误状态
        try:
            trainer.save_checkpoint(is_best=False)
            print(f"💾 错误状态检查点已保存")
        except:
            pass
        
        sys.exit(1)

if __name__ == "__main__":
    main() 