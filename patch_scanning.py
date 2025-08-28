import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math

def patch_scan_horizontal(x, patch_size=16):
    """
    水平方向扫描图像块
    Args:
        x: 输入图像 (B, C, H, W)
        patch_size: 图像块大小
    Returns:
        patches: 水平扫描的图像块序列 (B, num_patches, patch_dim)
    """
    B, C, H, W = x.shape
    # 将图像分割为patches并按水平顺序排列
    patches = rearrange(x, 'b c (h p1) (w p2) -> b (h w) (c p1 p2)', 
                       p1=patch_size, p2=patch_size)
    return patches

def patch_scan_vertical(x, patch_size=16):
    """
    垂直方向扫描图像块
    按列从左到右，每列从上到下的顺序扫描
    Args:
        x: 输入图像 (B, C, H, W)
        patch_size: 图像块大小
    Returns:
        patches: 垂直扫描的图像块序列 (B, num_patches, patch_dim)
    """
    B, C, H, W = x.shape
    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    
    # 首先提取所有patches
    patches = rearrange(x, 'b c (h p1) (w p2) -> b h w (c p1 p2)', 
                       p1=patch_size, p2=patch_size)
    
    # 垂直扫描：按列从左到右，每列从上到下
    vertical_patches = []
    for j in range(num_patches_w):  # 列索引
        for i in range(num_patches_h):  # 行索引
            vertical_patches.append(patches[:, i, j, :])
    
    vertical_patches = torch.stack(vertical_patches, dim=1)
    return vertical_patches

def patch_scan_diagonal(x, patch_size=16):
    """
    对角线方向扫描图像块
    从左上角到右下角，沿对角线方向扫描
    修复了原始算法在非正方形图像上的问题
    Args:
        x: 输入图像 (B, C, H, W)
        patch_size: 图像块大小
    Returns:
        patches: 对角线扫描的图像块序列 (B, num_patches, patch_dim)
    """
    B, C, H, W = x.shape
    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    
    # 首先提取所有patches
    patches = rearrange(x, 'b c (h p1) (w p2) -> b h w (c p1 p2)', 
                       p1=patch_size, p2=patch_size)
    
    # 对角线扫描：沿着对角线从左上到右下
    diagonal_patches = []
    
    # 遍历所有可能的对角线
    # 对角线索引从 -(num_patches_h-1) 到 (num_patches_w-1)
    for diagonal_idx in range(-(num_patches_h-1), num_patches_w):
        for i in range(num_patches_h):
            j = i + diagonal_idx
            if 0 <= j < num_patches_w:
                diagonal_patches.append(patches[:, i, j, :])
    
    diagonal_patches = torch.stack(diagonal_patches, dim=1)
    return diagonal_patches

def patch_scan_anti_diagonal(x, patch_size=16):
    """
    反对角线方向扫描图像块
    从右上角到左下角，沿反对角线方向扫描
    修复了原始算法在非正方形图像上的问题
    Args:
        x: 输入图像 (B, C, H, W)
        patch_size: 图像块大小
    Returns:
        patches: 反对角线扫描的图像块序列 (B, num_patches, patch_dim)
    """
    B, C, H, W = x.shape
    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    
    # 首先提取所有patches
    patches = rearrange(x, 'b c (h p1) (w p2) -> b h w (c p1 p2)', 
                       p1=patch_size, p2=patch_size)
    
    # 反对角线扫描：沿着反对角线从右上到左下
    anti_diagonal_patches = []
    
    # 遍历所有可能的反对角线
    # 反对角线索引从 0 到 (num_patches_h + num_patches_w - 2)
    for anti_diagonal_idx in range(num_patches_h + num_patches_w - 1):
        for i in range(num_patches_h):
            j = anti_diagonal_idx - i
            if 0 <= j < num_patches_w:
                anti_diagonal_patches.append(patches[:, i, j, :])
    
    anti_diagonal_patches = torch.stack(anti_diagonal_patches, dim=1)
    return anti_diagonal_patches

class MultiDirectionalPatchScanner(nn.Module):
    """
    多方向图像块扫描器
    支持四种扫描方向：水平、垂直、对角线、反对角线
    
    该模块实现了论文中提到的多方向扫描策略，模拟人类在高分辨率图像中的
    计数行为，通过不同方向的扫描来适应植物的任意分布方向。
    """
    def __init__(self, patch_size=16, validate_scanning=False):
        super().__init__()
        self.patch_size = patch_size
        self.validate_scanning = validate_scanning
        
    def forward(self, x):
        """
        Args:
            x: 输入图像 (B, C, H, W)
        Returns:
            dict: 包含四个方向扫描结果的字典
        """
        B, C, H, W = x.shape
        
        # 验证输入尺寸
        if H % self.patch_size != 0 or W % self.patch_size != 0:
            # 调整图像尺寸以确保能够被patch_size整除
            new_H = (H // self.patch_size) * self.patch_size
            new_W = (W // self.patch_size) * self.patch_size
            x = F.interpolate(x, size=(new_H, new_W), mode='bilinear', align_corners=False)
            H, W = new_H, new_W
        
        # 执行四种方向的扫描
        scanned_patches = {
            'horizontal': patch_scan_horizontal(x, self.patch_size),
            'vertical': patch_scan_vertical(x, self.patch_size),
            'diagonal': patch_scan_diagonal(x, self.patch_size),
            'anti_diagonal': patch_scan_anti_diagonal(x, self.patch_size)
        }
        
        # 验证扫描结果（如果启用）
        if self.validate_scanning:
            self._validate_scanning_results(scanned_patches, H, W)
        
        return scanned_patches
    
    def _validate_scanning_results(self, scanned_patches, H, W):
        """验证扫描结果的一致性"""
        expected_num_patches = (H // self.patch_size) * (W // self.patch_size)
        
        for direction, patches in scanned_patches.items():
            actual_num_patches = patches.shape[1]
            if actual_num_patches != expected_num_patches:
                raise ValueError(
                    f"扫描方向 {direction} 的补丁数量不正确: "
                    f"期望 {expected_num_patches}, 实际 {actual_num_patches}"
                )
    
    def get_scanning_order_visualization(self, H, W):
        """
        生成扫描顺序的可视化矩阵
        
        Args:
            H, W: 图像高度和宽度
            
        Returns:
            dict: 包含四种扫描方向顺序矩阵的字典
        """
        num_patches_h = H // self.patch_size
        num_patches_w = W // self.patch_size
        
        # 水平扫描顺序
        horizontal_order = torch.arange(num_patches_h * num_patches_w).view(num_patches_h, num_patches_w)
        
        # 垂直扫描顺序
        vertical_order = torch.zeros(num_patches_h, num_patches_w, dtype=torch.long)
        idx = 0
        for j in range(num_patches_w):
            for i in range(num_patches_h):
                vertical_order[i, j] = idx
                idx += 1
        
        # 对角线扫描顺序
        diagonal_order = torch.full((num_patches_h, num_patches_w), -1, dtype=torch.long)
        idx = 0
        for diagonal_idx in range(-(num_patches_h-1), num_patches_w):
            for i in range(num_patches_h):
                j = i + diagonal_idx
                if 0 <= j < num_patches_w:
                    diagonal_order[i, j] = idx
                    idx += 1
        
        # 反对角线扫描顺序
        anti_diagonal_order = torch.full((num_patches_h, num_patches_w), -1, dtype=torch.long)
        idx = 0
        for anti_diagonal_idx in range(num_patches_h + num_patches_w - 1):
            for i in range(num_patches_h):
                j = anti_diagonal_idx - i
                if 0 <= j < num_patches_w:
                    anti_diagonal_order[i, j] = idx
                    idx += 1
        
        return {
            'horizontal': horizontal_order,
            'vertical': vertical_order,
            'diagonal': diagonal_order,
            'anti_diagonal': anti_diagonal_order
        }

def test_patch_scanning():
    """测试多方向扫描的正确性"""
    import matplotlib.pyplot as plt
    
    # 创建测试图像
    B, C, H, W = 1, 3, 64, 96  # 非正方形图像
    patch_size = 16
    
    # 创建有序的测试图像
    x = torch.arange(H * W).float().view(1, 1, H, W).repeat(B, C, 1, 1)
    
    scanner = MultiDirectionalPatchScanner(patch_size=patch_size, validate_scanning=True)
    
    try:
        # 测试扫描
        results = scanner(x)
        
        # 获取扫描顺序可视化
        order_viz = scanner.get_scanning_order_visualization(H, W)
        
        print("✅ 多方向扫描测试通过")
        print(f"图像尺寸: {H}x{W}")
        print(f"patch尺寸: {patch_size}")
        print(f"patch数量: {(H//patch_size) * (W//patch_size)}")
        
        for direction, patches in results.items():
            print(f"{direction}: {patches.shape}")
            
        # 可视化扫描顺序
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        directions = ['horizontal', 'vertical', 'diagonal', 'anti_diagonal']
        
        for i, direction in enumerate(directions):
            ax = axes[i//2, i%2]
            order_matrix = order_viz[direction]
            im = ax.imshow(order_matrix, cmap='viridis')
            ax.set_title(f'{direction.capitalize()} Scanning Order')
            plt.colorbar(im, ax=ax)
        
        plt.tight_layout()
        plt.savefig('patch_scanning_visualization.png', dpi=150, bbox_inches='tight')
        print("📊 扫描顺序可视化已保存到 patch_scanning_visualization.png")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False

if __name__ == "__main__":
    test_patch_scanning() 