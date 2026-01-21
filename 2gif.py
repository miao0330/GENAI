import imageio.v2 as imageio
import os
import re

image_dir = "flow_images"
output_gif = "flow.gif"

# 1. 过滤并获取文件列表
# 增加条件：文件名必须包含数字，且以图片格式结尾
files = []
for f in os.listdir(image_dir):
    if f.endswith((".png", ".jpg", ".jpeg")):
        # 检查文件名里是否有数字，避免 NoneType 错误
        if re.search(r'\d+', f):
            files.append(f)

if not files:
    print("错误：在文件夹中没有找到包含数字的图片文件！")
else:
    # 2. 按照数字大小排序
    files.sort(key=lambda f: int(re.search(r'\d+', f).group()))

    images = []
    print(f"正在读取 {len(files)} 张图片...")

    for file in files:
        img_path = os.path.join(image_dir, file)
        try:
            images.append(imageio.imread(img_path))
        except Exception as e:
            print(f"读取图片 {file} 失败: {e}")

    # 3. 保存 GIF
    # duration 是每一帧的秒数，0.1 表示每秒 10 帧
    imageio.mimsave(output_gif, images, duration=0.1, loop=0)

    print(f"成功！GIF 已保存为: {output_gif} (共 {len(images)} 帧)")