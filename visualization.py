import os
import cv2
import numpy as np
import json
import random
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from ultralytics import RTDETR, YOLO
import yaml


class MultiModelVisualizer:
    def __init__(self, model_config_path=None, class_names_path=None, class_names=None):
        """
        初始化可视化器

        参数:
            model_config_path: 模型配置文件路径，包含训练时的类别信息
            class_names_path: 类别名称文件路径（可选）
            class_names: 直接提供类别名称列表（可选）
        """
        # 加载类别名称
        if class_names is not None:
            self.class_names = class_names
        elif class_names_path and os.path.exists(class_names_path):
            # 从YAML文件中读取类别名称
            try:
                with open(class_names_path, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                    # 从YAML文件中提取类别名称
                    if 'names' in data:
                        if isinstance(data['names'], dict):
                            # 如果names是字典，转换为列表
                            self.class_names = [data['names'][str(i)] for i in range(len(data['names']))]
                        else:
                            # 如果names是列表，直接使用
                            self.class_names = data['names']
                        print(f"成功从 {class_names_path} 加载 {len(self.class_names)} 个类别名称")
                    else:
                        print(f"警告: {class_names_path} 中没有找到 'names' 字段")
                        self.class_names = []
            except Exception as e:
                print(f"警告: 无法从 {class_names_path} 加载类别名称: {e}")
                self.class_names = []
        elif model_config_path and os.path.exists(model_config_path):
            # 尝试从模型配置中加载
            try:
                with open(model_config_path, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f)
                    if 'names' in config:
                        self.class_names = config['names']
                    else:
                        print("警告: 模型配置中没有找到类别名称")
                        self.class_names = []
            except Exception as e:
                print(f"警告: 无法从模型配置加载类别名称: {e}")
                self.class_names = []
        else:
            print("警告: 无法加载类别名称，将使用默认数值标签")
            self.class_names = []

        # 定义颜色方案
        self.colors = self.generate_colors(len(self.class_names) if self.class_names else 80)
        print(f"生成 {len(self.colors)} 种颜色")

    def generate_colors(self, n):
        """
        为每个类别生成随机但可区分的颜色

        参数:
            n: 颜色数量

        返回:
            颜色列表，每个颜色为BGR格式元组
        """
        np.random.seed(42)  # 固定随机种子以确保颜色一致
        colors = []
        for i in range(n):
            color = tuple(np.random.randint(0, 255, 3).tolist())
            colors.append(color)
        return colors

    def get_class_name(self, class_id):
        """
        安全地获取类别名称，处理超出范围的类别ID

        参数:
            class_id: 类别ID

        返回:
            类别名称字符串
        """
        class_id = int(class_id)
        if class_id < len(self.class_names):
            return self.class_names[class_id]
        else:
            return f"class_{class_id}"

    def remove_watermark_border(self, image, border_size=20):
        """
        裁剪掉图像边框的水印部分

        参数:
            image: 输入图像 (PIL Image 或 numpy数组)
            border_size: 要裁剪的边框大小

        返回:
            裁剪后的图像
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        width, height = image.size

        # 裁剪掉边框部分
        cropped_image = image.crop((border_size, border_size, width - border_size, height - border_size))

        return cropped_image

    def adjust_bbox_coordinates(self, boxes, crop_size, original_size):
        """
        调整边界框坐标以匹配裁剪后的图像

        参数:
            boxes: 原始边界框列表
            crop_size: 裁剪的边框大小
            original_size: 原始图像尺寸 (width, height)

        返回:
            调整后的边界框列表
        """
        adjusted_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box
            # 调整坐标以匹配裁剪后的图像
            x1 = max(0, x1 - crop_size)
            y1 = max(0, y1 - crop_size)
            x2 = min(original_size[0] - 2 * crop_size, x2 - crop_size)
            y2 = min(original_size[1] - 2 * crop_size, y2 - crop_size)

            # 确保边界框有效
            if x2 > x1 and y2 > y1:
                adjusted_boxes.append([x1, y1, x2, y2])

        return adjusted_boxes

    def draw_pred_boxes(self, image, boxes, scores, class_ids, model_name="Model", color=None, score_threshold=0.5):
        """
        在图像上绘制预测框 - 改进版本，更清晰

        参数:
            image: 输入图像 (PIL Image 或 numpy数组)
            boxes: 预测边界框列表，格式为 [x1, y1, x2, y2]
            scores: 预测置信度分数列表
            class_ids: 预测类别ID列表
            model_name: 模型名称，用于标签显示
            color: 指定颜色，如果为None则使用类别颜色
            score_threshold: 分数阈值，只绘制高于此阈值的检测结果

        返回:
            绘制了预测框的图像 (PIL Image)
        """
        # 转换图像为PIL格式（如果输入是numpy数组）
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        draw = ImageDraw.Draw(image)

        # 尝试加载中文字体 - 使用更大更清晰的字体
        try:
            font = ImageFont.truetype("SimHei.ttf", 24)  # 增大字体大小
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 20)
            except:
                font = ImageFont.load_default()

        # 绘制每个预测框
        for box, score, class_id in zip(boxes, scores, class_ids):
            if score < score_threshold:
                continue

            # 确保类别ID是整数
            class_id = int(class_id)

            x1, y1, x2, y2 = [int(coord) for coord in box]  # 确保坐标是整数

            # 检查边界框是否有效
            if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > image.width or y2 > image.height:
                print(f"警告: 跳过无效边界框: {[x1, y1, x2, y2]}, 图像尺寸: {image.size}")
                continue

            class_name = self.get_class_name(class_id)
            label = f"{model_name}:{class_name}:{score:.2f}"

            # 获取颜色
            if color is None:
                box_color = self.colors[class_id % len(self.colors)] if self.colors else (255, 0, 0)
            else:
                box_color = color

            # 绘制更粗的边界框
            draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)

            # 获取文本大小
            try:
                # 新版本PIL使用textbbox
                bbox = draw.textbbox((0, 0), label, font=font)
                label_width = bbox[2] - bbox[0]
                label_height = bbox[3] - bbox[1]
            except AttributeError:
                # 旧版本PIL使用textsize
                label_width, label_height = draw.textsize(label, font=font)

            # 计算标签位置 - 避免遮挡
            # 如果标签在图像顶部，放在框内底部；如果在底部，放在框内顶部
            if y1 < label_height + 10:
                label_y = y2 - label_height - 5
            else:
                label_y = y1 + 5

            # 确保标签不会超出图像边界
            label_y = max(5, min(label_y, image.height - label_height - 5))
            label_x = max(5, min(x1, image.width - label_width - 5))

            # 绘制半透明标签背景，提高可读性
            label_bg = Image.new('RGBA', (label_width + 10, label_height + 6), (0, 0, 0, 180))
            image.paste(Image.new('RGB', (label_width + 10, label_height + 6),
                                  tuple(box_color)), (label_x - 5, label_y - 3), label_bg)

            # 绘制标签文本 - 使用白色提高对比度
            draw.text((label_x, label_y), label, fill=(255, 255, 255), font=font)

        return image

    def draw_gt_boxes(self, image, boxes, class_ids):
        """
        在图像上绘制真实标签框 - 改进版本，更清晰

        参数:
            image: 输入图像 (PIL Image 或 numpy数组)
            boxes: 真实边界框列表，格式为 [x1, y1, x2, y2]
            class_ids: 真实类别ID列表

        返回:
            绘制了真实标签框的图像 (PIL Image)
        """
        # 转换图像为PIL格式（如果输入是numpy数组）
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        draw = ImageDraw.Draw(image)

        # 尝试加载中文字体 - 使用更大更清晰的字体
        try:
            font = ImageFont.truetype("SimHei.ttf", 24)  # 增大字体大小
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 20)
            except:
                font = ImageFont.load_default()

        # 绘制每个真实标签框
        for box, class_id in zip(boxes, class_ids):
            # 确保类别ID是整数
            class_id = int(class_id)

            x1, y1, x2, y2 = [int(coord) for coord in box]  # 确保坐标是整数

            # 检查边界框是否有效
            if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > image.width or y2 > image.height:
                print(f"警告: 跳过无效真实标签边界框: {[x1, y1, x2, y2]}, 图像尺寸: {image.size}")
                continue

            class_name = self.get_class_name(class_id)
            label = f"GT:{class_name}"

            # 使用绿色表示真实标签
            color = (0, 255, 0)  # 绿色

            # 绘制更粗的边界框
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

            # 获取文本大小
            try:
                # 新版本PIL使用textbbox
                bbox = draw.textbbox((0, 0), label, font=font)
                label_width = bbox[2] - bbox[0]
                label_height = bbox[3] - bbox[1]
            except AttributeError:
                # 旧版本PIL使用textsize
                label_width, label_height = draw.textsize(label, font=font)

            # 计算标签位置 - 避免遮挡
            if y1 < label_height + 10:
                label_y = y2 - label_height - 5
            else:
                label_y = y1 + 5

            # 确保标签不会超出图像边界
            label_y = max(5, min(label_y, image.height - label_height - 5))
            label_x = max(5, min(x1, image.width - label_width - 5))

            # 绘制半透明标签背景，提高可读性
            label_bg = Image.new('RGBA', (label_width + 10, label_height + 6), (0, 0, 0, 180))
            image.paste(Image.new('RGB', (label_width + 10, label_height + 6),
                                  tuple(color)), (label_x - 5, label_y - 3), label_bg)

            # 绘制标签文本 - 使用白色提高对比度
            draw.text((label_x, label_y), label, fill=(255, 255, 255), font=font)

        return image

    def concatenate_images(self, images, layout='horizontal', gap=10):
        """
        拼接多张图像 - 改进版本，添加间隔

        参数:
            images: 图像列表 (PIL Image)
            layout: 布局方式，'horizontal'为水平拼接，'vertical'为垂直拼接
            gap: 图像之间的间隔像素数

        返回:
            拼接后的图像 (PIL Image)
        """
        if not images:
            return None

        # 首先裁剪所有图像的水印边框
        cropped_images = [self.remove_watermark_border(img) for img in images]

        if layout == 'horizontal':
            # 水平拼接
            widths, heights = zip(*(img.size for img in cropped_images))

            # 确保所有图像高度相同
            max_height = max(heights)
            resized_images = []
            for img in cropped_images:
                if img.height != max_height:
                    ratio = max_height / img.height
                    new_width = int(img.width * ratio)
                    img = img.resize((new_width, max_height))
                resized_images.append(img)

            total_width = sum(img.width for img in resized_images) + gap * (len(resized_images) - 1)
            new_image = Image.new('RGB', (total_width, max_height), (255, 255, 255))  # 白色背景

            x_offset = 0
            for i, img in enumerate(resized_images):
                new_image.paste(img, (x_offset, 0))
                x_offset += img.width + gap

        elif layout == 'vertical':
            # 垂直拼接
            widths, heights = zip(*(img.size for img in cropped_images))

            # 确保所有图像宽度相同
            max_width = max(widths)
            resized_images = []
            for img in cropped_images:
                if img.width != max_width:
                    ratio = max_width / img.width
                    new_height = int(img.height * ratio)
                    img = img.resize((max_width, new_height))
                resized_images.append(img)

            total_height = sum(img.height for img in resized_images) + gap * (len(resized_images) - 1)
            new_image = Image.new('RGB', (max_width, total_height), (255, 255, 255))  # 白色背景

            y_offset = 0
            for i, img in enumerate(resized_images):
                new_image.paste(img, (0, y_offset))
                y_offset += img.height + gap

        else:
            raise ValueError("layout参数必须是'horizontal'或'vertical'")

        return new_image

    def load_ground_truth_from_txt(self, annotation_dir, image_name, img_width, img_height):
        """
        从TXT文件加载真实标签数据

        参数:
            annotation_dir: 标注文件目录
            image_name: 图像文件名
            img_width: 图像宽度
            img_height: 图像高度

        返回:
            gt_boxes: 真实边界框列表 [x1, y1, x2, y2]
            gt_class_ids: 真实类别ID列表
        """
        gt_boxes = []
        gt_class_ids = []

        try:
            # 获取TXT文件名（通常与图像同名，扩展名为.txt）
            base_name = os.path.splitext(image_name)[0]
            txt_file_path = os.path.join(annotation_dir, f"{base_name}.txt")

            if not os.path.exists(txt_file_path):
                print(f"警告: 标注文件不存在 {txt_file_path}")
                return gt_boxes, gt_class_ids

            with open(txt_file_path, 'r') as f:
                lines = f.readlines()

                for line in lines:
                    line = line.strip()
                    if not line:
                        continue

                    # 解析YOLO格式的标注
                    parts = line.split()
                    if len(parts) < 5:
                        continue

                    class_id = int(parts[0])
                    center_x = float(parts[1]) * img_width
                    center_y = float(parts[2]) * img_height
                    width = float(parts[3]) * img_width
                    height = float(parts[4]) * img_height

                    # 计算边界框坐标
                    x1 = center_x - width / 2
                    y1 = center_y - height / 2
                    x2 = center_x + width / 2
                    y2 = center_y + height / 2

                    # 确保边界框在图像范围内
                    x1 = max(0, min(x1, img_width))
                    y1 = max(0, min(y1, img_height))
                    x2 = max(0, min(x2, img_width))
                    y2 = max(0, min(y2, img_height))

                    gt_boxes.append([x1, y1, x2, y2])
                    gt_class_ids.append(class_id)

        except Exception as e:
            print(f"警告: 无法从TXT文件加载真实标签: {e}")

        return gt_boxes, gt_class_ids

    def detect_model_type(self, model_path):
        """
        检测模型类型

        参数:
            model_path: 模型权重文件路径

        返回:
            模型类型字符串: 'rtdetr', 'yolo', 或 'unknown'
        """
        if not os.path.exists(model_path):
            return 'unknown'

        # 根据文件名和路径特征判断模型类型
        model_path_lower = model_path.lower()

        if 'rtdetr' in model_path_lower:
            return 'rtdetr'
        elif 'yolo' in model_path_lower or 'yolov' in model_path_lower:
            return 'yolo'
        else:
            # 尝试加载模型来判断类型
            try:
                # 先尝试作为RT-DETR加载
                model = RTDETR(model_path)
                return 'rtdetr'
            except:
                try:
                    # 再尝试作为YOLO加载
                    model = YOLO(model_path)
                    return 'yolo'
                except:
                    return 'unknown'

    def load_model(self, model_path, model_type='auto'):
        """
        加载模型

        参数:
            model_path: 模型权重文件路径
            model_type: 模型类型，'auto'为自动检测

        返回:
            模型实例
        """
        if model_type == 'auto':
            model_type = self.detect_model_type(model_path)

        if model_type == 'rtdetr':
            return RTDETR(model_path)
        elif model_type == 'yolo':
            return YOLO(model_path)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")

    def safe_model_predict(self, model, image_path, score_threshold, model_type='auto', img_size=640):
        """
        安全地进行模型预测，处理可能的错误 - 改进版本

        参数:
            model: 模型实例
            image_path: 图像路径
            score_threshold: 置信度阈值
            model_type: 模型类型
            img_size: 推理图像尺寸

        返回:
            boxes, scores, class_ids
        """
        try:
            if model_type == 'auto':
                # 根据模型类名判断类型
                model_class_name = model.__class__.__name__.lower()
                if 'rtdetr' in model_class_name:
                    model_type = 'rtdetr'
                elif 'yolo' in model_class_name:
                    model_type = 'yolo'

            # 使用更大的推理尺寸提高准确性
            results = model.predict(image_path, conf=score_threshold, verbose=False, imgsz=img_size)

            boxes = []
            scores = []
            class_ids = []

            for result in results:
                if result.boxes is not None:
                    boxes.extend(result.boxes.xyxy.tolist())
                    scores.extend(result.boxes.conf.tolist())
                    class_ids.extend(result.boxes.cls.tolist())

            # 确保所有类别ID都是整数
            class_ids = [int(cls_id) for cls_id in class_ids]

            print(f"检测到 {len(boxes)} 个目标，最高置信度: {max(scores) if scores else 0:.3f}")

            return boxes, scores, class_ids

        except Exception as e:
            print(f"警告: 模型预测失败: {e}")
            return [], [], []

    def visualize_multiple_models(self, image_dir, model_weights_list, model_names, model_types=None,
                                  output_dir=None, annotation_dir=None, score_threshold=0.5,
                                  num_images=None, random_seed=None, layout='horizontal', border_crop_size=20,
                                  img_size=640):
        """
        使用多个模型对图像进行检测并可视化结果，同时显示真实标签

        参数:
            image_dir: 测试图像目录
            model_weights_list: 模型权重文件路径列表
            model_names: 模型名称列表
            model_types: 模型类型列表，如果为None则自动检测
            output_dir: 输出可视化结果的目录
            annotation_dir: 标注文件目录（可选）
            score_threshold: 分数阈值
            num_images: 要处理的图像数量，如果为None则处理所有图像
            random_seed: 随机种子，用于可重复的随机选择
            layout: 图像布局方式，'horizontal'或'vertical'
            border_crop_size: 裁剪边框的大小，用于去除水印
            img_size: 模型推理时使用的图像尺寸
        """
        # 创建输出目录
        if output_dir is None:
            output_dir = "visualization_results"
        os.makedirs(output_dir, exist_ok=True)

        # 设置随机种子（如果提供）
        if random_seed is not None:
            random.seed(random_seed)

        # 检查模型数量和名称是否匹配
        if len(model_weights_list) != len(model_names):
            raise ValueError("模型权重列表和模型名称列表长度必须相同")

        # 自动检测模型类型（如果未提供）
        if model_types is None:
            model_types = []
            for model_path in model_weights_list:
                model_type = self.detect_model_type(model_path)
                model_types.append(model_type)
                print(f"检测到模型 {model_path} 类型: {model_type}")

        # 加载模型
        models = []
        for i, (model_weights, model_type) in enumerate(zip(model_weights_list, model_types)):
            print(
                f"加载模型 {i + 1}/{len(model_weights_list)}: {model_names[i]} - {model_weights} (类型: {model_type})")
            try:
                model = self.load_model(model_weights, model_type)
                models.append((model, model_type))
            except Exception as e:
                print(f"警告: 无法加载模型 {model_names[i]}: {e}")
                models.append((None, model_type))

        # 获取图像列表
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [f for f in os.listdir(image_dir)
                       if os.path.isfile(os.path.join(image_dir, f)) and
                       os.path.splitext(f)[1].lower() in image_extensions]

        # 如果指定了图像数量，则随机选择指定数量的图像
        if num_images is not None and num_images > 0:
            num_images = min(num_images, len(image_files))
            image_files = random.sample(image_files, num_images)
            print(f"随机选择 {num_images} 张图像进行可视化")

        # 定义模型颜色
        model_colors = [
            (113, 154, 172),
            (114, 176, 99),
            (240, 155, 160),
            (226, 145, 53),
            (148, 198, 205),
        ]

        # 处理每张图像
        for i, image_file in enumerate(image_files):
            image_path = os.path.join(image_dir, image_file)

            print(f"处理图像 {i + 1}/{len(image_files)}: {image_file}")

            # 读取原始图像
            original_image = cv2.imread(image_path)
            if original_image is None:
                print(f"警告: 无法读取图像 {image_path}")
                continue

            # 保存原始尺寸用于坐标调整
            original_height, original_width = original_image.shape[:2]
            original_size = (original_width, original_height)

            # 裁剪水印边框
            original_image_pil = Image.fromarray(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
            original_image_pil = self.remove_watermark_border(original_image_pil, border_crop_size)
            original_image = cv2.cvtColor(np.array(original_image_pil), cv2.COLOR_RGB2BGR)

            img_height, img_width = original_image.shape[:2]

            # 获取真实标签（如果有）
            gt_boxes, gt_class_ids = [], []
            if annotation_dir and os.path.exists(annotation_dir):
                gt_boxes, gt_class_ids = self.load_ground_truth_from_txt(annotation_dir, image_file, original_width,
                                                                         original_height)
                # 调整真实标签框坐标以匹配裁剪后的图像
                gt_boxes = self.adjust_bbox_coordinates(gt_boxes, border_crop_size, original_size)

            # 存储所有可视化结果
            visualization_images = []

            # 1. 原始图像（可选）
            # original_pil = Image.fromarray(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
            # visualization_images.append(original_pil)

            # 2. 真实标签图像（如果有）
            if gt_boxes:
                gt_image = self.draw_gt_boxes(original_image.copy(), gt_boxes, gt_class_ids)
                visualization_images.append(gt_image)

            # 3. 各个模型的预测结果
            for j, ((model, model_type), model_name) in enumerate(zip(models, model_names)):
                if model is None:
                    print(f"跳过无效模型: {model_name}")
                    continue

                # 使用模型进行预测
                boxes, scores, class_ids = self.safe_model_predict(
                    model, image_path, score_threshold, model_type, img_size=img_size
                )

                # 调整预测框坐标以匹配裁剪后的图像
                boxes = self.adjust_bbox_coordinates(boxes, border_crop_size, original_size)

                # 创建预测图像
                model_color = model_colors[j % len(model_colors)]
                pred_image = self.draw_pred_boxes(
                    original_image.copy(), boxes, scores, class_ids,
                    model_name, model_color, score_threshold
                )
                visualization_images.append(pred_image)

                # 单独保存每个模型的预测结果
                model_output_path = os.path.join(output_dir, f"{model_name}_{image_file}")
                pred_image.save(model_output_path)
                print(f"已保存 {model_name} 预测图像: {model_output_path}")

            # 创建对比图像（所有结果拼接在一起，带10px间隔）
            if len(visualization_images) > 1:
                comparison_image = self.concatenate_images(visualization_images, layout, gap=10)
                comparison_output_path = os.path.join(output_dir, f"comparison_{image_file}")
                comparison_image.save(comparison_output_path)
                print(f"已保存对比图像: {comparison_output_path}")

            # 单独保存真实标签图像（如果有）
            if gt_boxes:
                gt_output_path = os.path.join(output_dir, f"gt_{image_file}")
                gt_image.save(gt_output_path)
                print(f"已保存真实标签图像: {gt_output_path}")

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Compare detections from user-supplied model weights.")
    parser.add_argument("--weights", nargs="+", required=True, help="Path to each checkpoint")
    parser.add_argument("--images", required=True, help="Directory of input images")
    parser.add_argument("--labels", help="Optional YOLO annotation directory")
    parser.add_argument("--classes", nargs="+", help="Optional class names in label index order")
    parser.add_argument("--names", nargs="+", help="Display name for each checkpoint")
    parser.add_argument("--output", default="visualization_results")
    args = parser.parse_args()
    names = args.names or [f"{i}-{Path(w).stem}" for i, w in enumerate(args.weights, 1)]
    MultiModelVisualizer(class_names=args.classes).visualize_multiple_models(
        image_dir=args.images, model_weights_list=args.weights, model_names=names,
        annotation_dir=args.labels, output_dir=args.output, border_crop_size=0,
    )
