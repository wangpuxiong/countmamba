import os
import argparse
from PIL import Image
from tqdm import tqdm

# 定义常量
PATCH_SIZE = 2000
# 假设源数据和目标目录都在 /root/autodl-tmp/ 下
SRC_ROOT = '/root/autodl-tmp'
DEST_ROOT = '/root/autodl-tmp'

# Pillow在处理大图时可能会有警告，设置此项可以禁用它
Image.MAX_IMAGE_PIXELS = None

def setup_directories(dest_path):
    """
    创建目标数据集所需的目录结构 (e.g., WEC2/train/images, WEC2/train/labels, etc.)
    """
    print(f"--- 正在设置目标目录: {dest_path} ---")
    try:
        os.makedirs(os.path.join(dest_path, 'train', 'images'), exist_ok=True)
        os.makedirs(os.path.join(dest_path, 'train', 'labels'), exist_ok=True)
        os.makedirs(os.path.join(dest_path, 'val', 'images'), exist_ok=True)
        os.makedirs(os.path.join(dest_path, 'val', 'labels'), exist_ok=True)
        os.makedirs(os.path.join(dest_path, 'test', 'images'), exist_ok=True)
        print(f"✅ 目标目录结构创建成功: {dest_path}")
    except OSError as e:
        print(f"❌ 创建目录失败: {e}")
        raise

def read_points_from_label_file(label_path):
    """
    从标签文件中读取点的坐标.
    假设格式为每行 "x y".
    """
    points = []
    if not os.path.exists(label_path):
        # 标签文件可能不存在（例如，图像中没有人），这不是一个错误
        return points
    with open(label_path, 'r') as f:
        for line in f:
            try:
                parts = line.strip().split()
                if len(parts) >= 2:
                    # 将坐标转换为浮点数
                    x = float(parts[0])
                    y = float(parts[1])
                    points.append((x, y))
            except ValueError:
                print(f"⚠️  解析行失败，已跳过: {label_path} -> {line.strip()}")
    return points

def process_split(dataset_name, split):
    """
    处理单个数据集划分 (train, val, or test).

    Args:
        dataset_name (str): 数据集名称 (e.g., "WEC").
        split (str): 要处理的划分 ('train', 'val', 'test').
    """
    src_dir = os.path.join(SRC_ROOT, dataset_name)
    dest_dir = os.path.join(DEST_ROOT, f"{dataset_name}2")

    print(f"\n--- 正在处理 {dataset_name} 数据集的 {split} 部分 ---")
    
    has_labels = (split != 'test')
    
    image_list = []
    # 对于有标签的 train/val 集, 从 .txt 文件读取图片列表
    if has_labels:
        list_file_path = os.path.join(src_dir, f"{split}.txt")
        if not os.path.exists(list_file_path):
            print(f"❌ 错误: 列表文件未找到: {list_file_path}")
            return
        with open(list_file_path, 'r') as f:
            # 修复：正确解析tab分隔的标注文件格式
            image_list = []
            for line in f:
                line = line.strip()
                if line:
                    # 解析格式：/val/images/xxx.JPG\t/val/labels/xxx.xml
                    parts = line.split('\t')
                    if len(parts) >= 1:
                        # 提取图片路径，然后获取文件名
                        image_path = parts[0].strip()
                        image_filename = os.path.basename(image_path)
                        image_list.append(image_filename)
    # 对于 test 集, 直接从 images 文件夹读取
    else:
        image_dir = os.path.join(src_dir, split, 'images')
        if not os.path.isdir(image_dir):
            print(f"❌ 错误: 测试集图片目录未找到: {image_dir}")
            return
        image_list = [f for f in sorted(os.listdir(image_dir)) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_list:
        print(f"🤷 在 {split} 数据集中未找到任何图片，跳过处理。")
        return

    # 用于生成新的 train.txt/val.txt
    new_list_file_content = []

    # 遍历列表中的每张图片
    for image_filename in tqdm(image_list, desc=f"处理 {split} 集", unit="张"):
        base_name, ext = os.path.splitext(image_filename)
        
        src_image_path = os.path.join(src_dir, split, 'images', image_filename)
        dest_image_dir = os.path.join(dest_dir, split, 'images')
        
        if not os.path.exists(src_image_path):
            print(f"⚠️  图片文件不存在，已跳过: {src_image_path}")
            continue

        try:
            original_image = Image.open(src_image_path).convert('RGB')
        except Exception as e:
            print(f"❌ 打开图片失败 {src_image_path}: {e}")
            continue
            
        w, h = original_image.size

        original_points = []
        if has_labels:
            # 假设标签文件名与图片名相同，扩展名为.txt
            src_label_path = os.path.join(src_dir, split, 'labels', f"{base_name}.txt")
            original_points = read_points_from_label_file(src_label_path)
            dest_label_dir = os.path.join(dest_dir, split, 'labels')

        patch_num = 1
        # 按 PATCH_SIZE 的步长滑动窗口
        for y_start in range(0, h, PATCH_SIZE):
            for x_start in range(0, w, PATCH_SIZE):
                # 定义裁剪框，处理边缘情况
                x_end = min(x_start + PATCH_SIZE, w)
                y_end = min(y_start + PATCH_SIZE, h)
                box = (x_start, y_start, x_end, y_end)

                # 裁剪图片
                patch_image = original_image.crop(box)
                
                new_base_name = f"{base_name}-{patch_num}"
                new_image_filename = f"{new_base_name}{ext}"
                dest_image_path = os.path.join(dest_image_dir, new_image_filename)
                
                patch_image.save(dest_image_path)
                
                if has_labels:
                    # 将新的子图基础名（不带扩展名）添加到新列表
                    new_list_file_content.append(new_base_name)

                # 处理当前子图的标签
                if has_labels:
                    patch_points = []
                    for p_x, p_y in original_points:
                        # 检查点是否落在当前子图内
                        if x_start <= p_x < x_end and y_start <= p_y < y_end:
                            # 计算点在子图中的相对坐标
                            new_x = p_x - x_start
                            new_y = p_y - y_start
                            patch_points.append((new_x, new_y))
                    
                    # 如果子图内有标注点，则保存新的标签文件
                    if patch_points:
                        new_label_path = os.path.join(dest_label_dir, f"{new_base_name}.txt")
                        with open(new_label_path, 'w') as f_label:
                            for nx, ny in patch_points:
                                f_label.write(f"{nx} {ny}\n")

                patch_num += 1

    # 为 train/val 集保存新的列表文件
    if has_labels:
        new_list_file_path = os.path.join(dest_dir, f"{split}.txt")
        with open(new_list_file_path, 'w') as f_list:
            f_list.write("\n".join(new_list_file_content))
        print(f"✅ 已生成新的列表文件: {new_list_file_path}")

def main():
    parser = argparse.ArgumentParser(description="为WEC等数据集进行图像和标签分割预处理.")
    parser.add_argument('dataset', type=str, help="要处理的数据集名称 (例如 'WEC').")
    args = parser.parse_args()
    
    dataset_name = args.dataset.upper()
    src_path = os.path.join(SRC_ROOT, dataset_name)
    dest_path = os.path.join(DEST_ROOT, f"{dataset_name}2")

    print(f"源数据集路径: {src_path}")
    print(f"目标数据集路径: {dest_path}")

    if not os.path.isdir(src_path):
        print(f"❌ 错误: 源数据集目录不存在: {src_path}")
        print("💡 请检查您的数据集是否放置在正确的路径下。")
        return
        
    try:
        # 1. 创建输出目录
        setup_directories(dest_path)
        
        # 2. 处理训练集
        process_split(dataset_name, 'train')
        
        # 3. 处理验证集
        process_split(dataset_name, 'val')
        
        # 4. 处理测试集
        process_split(dataset_name, 'test')

        print("\n🎉 --- 所有处理已完成！ --- 🎉")
        print(f"预处理后的数据已保存到: {dest_path}")

    except Exception as e:
        print(f"\n❌ 处理过程中发生严重错误: {e}")

if __name__ == '__main__':
    main() 