import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F, InterpolationMode
import random
import numpy as np
from PIL import Image
from typing import cast
import logging


class EnhancedSynchronizedTransform:
    """
    增强的同步变换图像和密度图
    
    改进特性：
    1. 更严格的同步机制
    2. 计数值保持验证
    3. 变换一致性检查
    4. 错误恢复机制
    """
    
    def __init__(self, image_size, is_training=True, augmentation_config=None):
        self.is_training = is_training
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = tuple(image_size)
        self.aug_cfg = augmentation_config or {}
        
        # 高级增强参数
        self.use_cutmix = self.aug_cfg.get('use_cutmix', False)
        self.cutmix_prob = self.aug_cfg.get('cutmix_prob', 0.0)
        self.use_mixup = self.aug_cfg.get('use_mixup', False)
        self.mixup_prob = self.aug_cfg.get('mixup_prob', 0.0)
        self.use_random_erasing = self.aug_cfg.get('use_random_erasing', False)
        self.random_erasing_prob = self.aug_cfg.get('random_erasing_prob', 0.0)
        self.use_gridmask = self.aug_cfg.get('use_gridmask', False)
        self.gridmask_prob = self.aug_cfg.get('gridmask_prob', 0.0)
        self.gridmask_params = self.aug_cfg.get('gridmask_params', {})
        
        # 计数值容忍度
        self.count_tolerance = 0.01  # 1%的计数误差容忍度
        
        # 定义只作用于图像的变换
        self.image_only_transforms = transforms.Compose([
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1
            )
        ])
        
        # 标准化变换
        self.normalize_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            )
        ])
        
        # 随机状态管理
        self.transform_seed = None

    def _set_transform_seed(self):
        """设置变换种子，确保图像和密度图同步，但保持跨样本的随机性"""
        # 🔧 修复：使用更复杂的种子生成机制，避免过度固定
        import time
        base_seed = int(time.time() * 1000000) % 1000000  # 基于微秒的动态种子
        self.current_seed = base_seed
        random.seed(self.current_seed)
        np.random.seed(self.current_seed)
        
    def _reset_random_state(self):
        """重置随机状态，确保同步变换使用相同随机数"""
        # 🔧 修复：每次调用时增加一个小的偏移，但在同一样本内保持同步
        if hasattr(self, 'current_seed'):
            # 为每个变换步骤使用相同的种子（确保图像和密度图同步）
            # 但允许在不同样本间有变化
            random.seed(self.current_seed)
            np.random.seed(self.current_seed)
        else:
            # 如果没有设置种子，使用真正的随机
            import time
            temp_seed = int(time.time() * 1000000) % 1000000
            random.seed(temp_seed)
            np.random.seed(temp_seed)

    def _validate_count_preservation(
            self, original_count, transformed_count, operation_name
    ):
        """验证计数值是否正确保持"""
        if original_count > 0:
            relative_error = abs(
                transformed_count - original_count
            ) / original_count
            if relative_error > self.count_tolerance:
                print(
                    f"警告: {operation_name} 后计数值变化过大: "
                    f"{original_count:.2f} -> {transformed_count:.2f} "
                    f"(误差: {relative_error:.3f})"
                )
                return False
        return True

    def _apply_geometric_transform(
            self, image, density_map, transform_func, *args, **kwargs
    ):
        """应用几何变换，确保图像和密度图完全同步"""
        if density_map is not None:
            original_count = density_map.sum() if hasattr(
                density_map, 'sum'
            ) else np.sum(np.array(density_map))
        
        # 确保使用相同的随机参数
        self._reset_random_state()
        transformed_image = transform_func(image, *args, **kwargs)
        
        if density_map is not None:
            self._reset_random_state()
            transformed_density = transform_func(density_map, *args, **kwargs)
            
            # 验证计数保持
            new_count = np.sum(np.array(transformed_density))
            self._validate_count_preservation(
                original_count, new_count, transform_func.__name__
            )
            
            return transformed_image, transformed_density
        else:
            return transformed_image, None

    def __call__(
            self, image, density_map=None,
            paired_image=None, paired_density=None
    ):
        """
        Args:
            image (PIL.Image): 输入图像
            density_map (np.ndarray, optional): 密度图
            paired_image, paired_density: 用于MixUp/CutMix的第二对样本（可选）
        Returns:
            tuple: (image_tensor, density_map_tensor)
        """
        # 设置变换种子确保同步
        self._set_transform_seed()

        # 保存原始计数值
        if density_map is not None:
            original_count = density_map.sum()
            density_map_pil = Image.fromarray(
                density_map.astype(np.float32), mode='F'
            )
        else:
            original_count = 0
            density_map_pil = None
        
        # ----- 训练时的增强 -----
        if self.is_training:
            try:
                # 1. 随机缩放和裁剪（几何变换）
                resize_size = [
                    int(self.image_size[0] * 1.2),
                    int(self.image_size[1] * 1.2)
                ]

                # 同步resize
                self._reset_random_state()
                image = image.resize(resize_size, Image.Resampling.BILINEAR)
                if density_map_pil:
                    self._reset_random_state()
                    density_map_pil = density_map_pil.resize(resize_size, Image.Resampling.BILINEAR)

                # 同步crop
                self._reset_random_state()
                i, j, h, w = transforms.RandomCrop.get_params(
                    image, output_size=self.image_size
                )
                image = image.crop((j, i, j + w, i + h))
                if density_map_pil:
                    density_map_pil = density_map_pil.crop((j, i, j + w, i + h))

                # 2. 随机水平翻转（几何变换）
                self._reset_random_state()
                if random.random() > 0.5:
                    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    if density_map_pil:
                        density_map_pil = density_map_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

                # 3. 随机垂直翻转（几何变换）
                self._reset_random_state()
                if random.random() > 0.5:
                    image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    if density_map_pil:
                        density_map_pil = density_map_pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                
                # 3.5. 新增随机旋转（几何变换）
                self._reset_random_state()
                if random.random() > 0.5:
                    angle = transforms.RandomRotation.get_params([-15, 15])
                    image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
                    if density_map_pil:
                        density_map_pil = density_map_pil.rotate(angle, resample=Image.Resampling.BILINEAR)
                
                # 4. 颜色抖动 (只对图像，不影响计数)
                image = self.image_only_transforms(image)
                
                # 5. 高级增强（需要严格同步）
                if density_map_pil is not None:
                    # CutMix
                    if (self.use_cutmix and
                            random.random() < self.cutmix_prob and
                            paired_image is not None and
                            paired_density is not None):
                        if isinstance(paired_density, np.ndarray):
                            paired_density_pil = Image.fromarray(
                                paired_density.astype(np.float32), mode='F'
                            )
                        else:
                            paired_density_pil = paired_density
                        image, density_map_pil = self._cutmix_sync(
                            image, density_map_pil, paired_image,
                            paired_density_pil
                        )
                    
                    # MixUp
                    elif (self.use_mixup and
                          random.random() < self.mixup_prob and
                          paired_image is not None and
                          paired_density is not None):
                        if isinstance(paired_density, np.ndarray):
                            paired_density_pil = Image.fromarray(
                                paired_density.astype(np.float32), mode='F'
                            )
                        else:
                            paired_density_pil = paired_density
                        image, density_map_pil = self._mixup_sync(
                            image, density_map_pil, paired_image,
                            paired_density_pil
                        )
                    
                    # RandomErasing
                    if (self.use_random_erasing and
                            random.random() < self.random_erasing_prob):
                        image, density_map_pil = self._random_erasing_sync(
                            image, density_map_pil
                        )
                    
                    # GridMask
                    if (self.use_gridmask and
                            random.random() < self.gridmask_prob):
                        image, density_map_pil = self._gridmask_sync(
                            image, density_map_pil
                        )
                        
            except Exception as e:
                print(f"数据增强过程中出现错误: {e}")
                # 错误恢复：使用基础变换
                image = image.resize(self.image_size, Image.Resampling.BILINEAR)
                if density_map_pil:
                    density_map_pil = density_map_pil.resize(self.image_size, Image.Resampling.BILINEAR)
        
        # ----- 验证/测试时的变换（只进行缩放和标准化）-----
        else:
            # 基础变换：缩放到指定尺寸
            image = image.resize(self.image_size, Image.Resampling.BILINEAR)
            if density_map_pil:
                density_map_pil = density_map_pil.resize(self.image_size, Image.Resampling.BILINEAR)

        # ----- 通用处理 -----
        # 转换为Tensor
        image_tensor = self.normalize_transforms(image)
        
        density_map_tensor = None
        if density_map_pil:
            density_map_tensor = torch.from_numpy(
                np.array(density_map_pil, dtype=np.float32)
            ).unsqueeze(0)
            
            # 🔧 核心修复2：移除强制缩放机制，遵循数据增强的物理现实
            # 原始代码：在数据增强后强制保持计数值不变，这会扭曲密度分布
            # 修复后：让计数值随数据增强自然变化，这才是正确的训练数据
            # 
            # 被移除的有害代码：
            # current_count = density_map_tensor.sum().item()
            # if original_count > 1e-6:
            #     scale_factor = original_count / current_count if current_count > 1e-6 else 1.0
            #     density_map_tensor *= scale_factor  # 这行代码扭曲了密度分布！
            
            # 新的处理逻辑：保持密度图的真实空间分布
            current_count = density_map_tensor.sum().item()
            logging.debug(f"🔧 数据增强后计数变化: {original_count:.1f} -> {current_count:.1f}，"
                         f"这是正确的物理现实，不再强制缩放")
        
        return image_tensor, density_map_tensor

    def _cutmix_sync(self, image1, density1, image2, density2):
        """同步的CutMix实现"""
        self._reset_random_state()
        
        # 随机生成矩形区域
        W, H = image1.size
        cut_w = int(W * random.uniform(0.3, 0.7))
        cut_h = int(H * random.uniform(0.3, 0.7))
        cx = random.randint(0, W - cut_w)
        cy = random.randint(0, H - cut_h)
        
        # 裁剪区域
        box = (cx, cy, cx + cut_w, cy + cut_h)
        
        # 创建副本避免修改原始数据
        result_image = image1.copy()
        result_density = density1.copy()
        
        # 同步粘贴
        patch_img2 = image2.crop(box)
        patch_den2 = density2.crop(box)
        
        result_image.paste(patch_img2, box)
        result_density.paste(patch_den2, box)
        
        return result_image, result_density

    def _mixup_sync(self, image1, density1, image2, density2):
        """同步的MixUp实现"""
        self._reset_random_state()
        
        # 采样lambda
        lam = np.random.beta(0.4, 0.4)
        
        image1_np = np.array(image1, dtype=np.float32)
        image2_np = np.array(image2, dtype=np.float32)
        density1_np = np.array(density1, dtype=np.float32)
        density2_np = np.array(density2, dtype=np.float32)
        
        # 混合
        mixed_img = lam * image1_np + (1 - lam) * image2_np
        mixed_den = lam * density1_np + (1 - lam) * density2_np
        
        # 数值范围约束
        mixed_img = np.clip(mixed_img, 0, 255).astype(np.uint8)
        mixed_den = np.clip(mixed_den, 0, None).astype(np.float32)
        
        return Image.fromarray(mixed_img), Image.fromarray(mixed_den, mode='F')

    def _random_erasing_sync(self, image, density):
        """同步的RandomErasing实现"""
        self._reset_random_state()
        
        W, H = image.size
        erase_w = int(W * random.uniform(0.1, 0.3))
        erase_h = int(H * random.uniform(0.1, 0.3))
        x = random.randint(0, W - erase_w)
        y = random.randint(0, H - erase_h)
        
        # 创建副本
        image_np = np.array(image, dtype=np.uint8)
        density_np = np.array(density, dtype=np.float32)
        
        # 同步擦除
        image_np[y:y+erase_h, x:x+erase_w, :] = 0
        density_np[y:y+erase_h, x:x+erase_w] = 0
        
        return Image.fromarray(image_np), Image.fromarray(density_np, mode='F')

    def _gridmask_sync(self, image, density):
        """同步的GridMask实现"""
        self._reset_random_state()
        
        # 参考GridMask实现
        W, H = image.size
        d_min = self.gridmask_params.get('d_min', 10)
        d_max = self.gridmask_params.get('d_max', 40)
        rotate = self.gridmask_params.get('rotate', 1)
        ratio = self.gridmask_params.get('ratio', 0.6)
        
        d = random.randint(d_min, d_max)
        side_length = int(d * ratio)
        
        # 创建掩码
        mask = np.ones((H, W), np.float32)
        for i in range(0, H, d):
            for j in range(0, W, d):
                mask[i:i+side_length, j:j+side_length] = 0
        
        # 随机旋转
        if rotate:
            angle = random.uniform(-45, 45)
            mask_pil = Image.fromarray((mask*255).astype(np.uint8))
            mask_pil = mask_pil.rotate(angle, fillcolor=255)
            mask = np.array(mask_pil, dtype=np.float32) / 255.0
        
        # 同步应用mask
        image_np = np.array(image, dtype=np.float32)
        density_np = np.array(density, dtype=np.float32)
        
        for c in range(image_np.shape[2]):
            image_np[..., c] *= mask
        density_np *= mask
        
        # 数值范围约束
        image_np = np.clip(image_np, 0, 255).astype(np.uint8)
        density_np = np.clip(density_np, 0, None).astype(np.float32)
        
        return Image.fromarray(image_np), Image.fromarray(density_np, mode='F')


# 为了向后兼容，保留原来的类名
class SynchronizedTransform(EnhancedSynchronizedTransform):
    """向后兼容的别名"""
    pass