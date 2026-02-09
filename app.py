#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RKNN模型测试工具
专注于RKNN模型的检测和性能测试
"""

import os
import sys

# 修复PyTorch logging bug - 在导入任何其他库之前设置
os.environ.setdefault('TORCH_LOG_LEVEL', 'INFO')

import cv2
import numpy as np
import time
import json
from datetime import datetime
import random

def check_dependencies():
    """检查所有关键依赖是否正确安装"""
    print("🔍 检查依赖库...")
    
    dependencies = []
    
    # 检查OpenCV
    try:
        import cv2
        dependencies.append(f"✅ OpenCV: {cv2.__version__}")
    except ImportError as e:
        dependencies.append(f"❌ OpenCV: 未安装 ({e})")
        return False, dependencies
    
    # 检查NumPy
    try:
        import numpy as np
        dependencies.append(f"✅ NumPy: {np.__version__}")
    except ImportError as e:
        dependencies.append(f"❌ NumPy: 未安装 ({e})")
        return False, dependencies
    
    # ONNX Runtime检查已删除 - 专注RKNN调试
    
    # 检查RKNN
    try:
        from rknnlite.api import RKNNLite
        dependencies.append(f"✅ RKNN-Toolkit-Lite2: 已安装")
    except ImportError as e:
        dependencies.append(f"⚠️  RKNN-Toolkit-Lite2: 未安装 ({e}) - RKNN测试将被跳过")
    
    # 检查其他可选依赖 - 跳过PyTorch以避免环境问题
    optional_deps = [
        ("PIL", "Pillow"),
        ("yaml", "PyYAML"),
        ("requests", "Requests")
    ]
    
    # PyTorch单独处理 - 更保守的检查
    try:
        import subprocess
        result = subprocess.run(['python', '-c', 'import torch; print("OK")'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and "OK" in result.stdout:
            dependencies.append(f"✅ PyTorch: 已安装 (通过subprocess验证)")
        else:
            dependencies.append(f"⚠️  PyTorch: 导入测试失败")
    except Exception as e:
        dependencies.append(f"⚠️  PyTorch: 检查跳过 - 使用纯NumPy实现")
    
    for module, name in optional_deps:
        try:
            __import__(module)
            dependencies.append(f"✅ {name}: 已安装")
        except ImportError:
            dependencies.append(f"⚠️  {name}: 未安装")
        except Exception as e:
            dependencies.append(f"⚠️  {name}: 导入错误 ({str(e)[:50]}...)")
    
    # 打印所有依赖状态
    for dep in dependencies:
        print(f"  {dep}")
    
    return True, dependencies

# 运行依赖检查 - 更宽松的策略
try:
    deps_ok, deps_info = check_dependencies()
    if not deps_ok:
        print("\n⚠️  部分关键依赖缺失，但尝试继续运行...")
        print("如果遇到功能限制，请检查依赖安装")
    else:
        print("✅ 依赖检查完成\n")
except Exception as e:
    print(f"\n⚠️  依赖检查过程中出错，但继续运行: {e}")
    print("这通常不影响核心RKNN功能\n")
    # 即使依赖检查失败，也不退出程序

def preprocess_image(image, input_size=(640, 640)):
    """
    预处理图像 - 使用letterbox方法，参考yolo11.py的官方实现
    Args:
        image: BGR格式的输入图像
        input_size: 目标尺寸 (width, height)
    Returns:
        processed_image: 预处理后的RGB图像，适用于RKNN模型
        letterbox_info: letterbox信息，用于后处理坐标转换
    """
    # letterbox预处理
    letterbox_img, ratio, (dw, dh) = letterbox(image, input_size, pad_color=(0, 0, 0))
    
    # BGR转RGB (RKNN模型期望RGB格式)
    rgb_img = cv2.cvtColor(letterbox_img, cv2.COLOR_BGR2RGB)
    
    # 保存letterbox信息用于后处理
    letterbox_info = {
        'ratio': ratio,
        'dw': dw,
        'dh': dh,
        'original_shape': image.shape[:2]  # (height, width)
    }
    
    return rgb_img, letterbox_info

def letterbox(im, new_shape, pad_color=(0, 0, 0)):
    """
    letterbox预处理，保持宽高比的resize + padding
    参考yolo11.py的实现
    """
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # Compute padding
    ratio = r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)  # add border

    return im, ratio, (dw, dh)

def filter_boxes(boxes, box_confidences, box_class_probs, obj_thresh=0.25):
    """Filter boxes with object threshold."""
    box_confidences = box_confidences.reshape(-1)
    candidate, class_num = box_class_probs.shape

    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)

    _class_pos = np.where(class_max_score * box_confidences >= obj_thresh)
    scores = (class_max_score * box_confidences)[_class_pos]

    boxes = boxes[_class_pos]
    classes = classes[_class_pos]

    return boxes, classes, scores

def nms_boxes(boxes, scores, nms_thresh=0.45):
    """Suppress non-maximal boxes."""
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= nms_thresh)[0]
        order = order[inds + 1]
    keep = np.array(keep)
    return keep

def dfl(position):
    """Distribution Focal Loss (DFL) - 纯NumPy实现，避免PyTorch依赖"""
    try:
        n, c, h, w = position.shape
        p_num = 4
        mc = c // p_num
        
        # 重塑张量
        y = position.reshape(n, p_num, mc, h, w)
        
        # 实现softmax - 数值稳定版本
        y_max = np.max(y, axis=2, keepdims=True)
        y_exp = np.exp(y - y_max)
        y_softmax = y_exp / (np.sum(y_exp, axis=2, keepdims=True) + 1e-8)
        
        # 创建权重矩阵
        acc_metrix = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
        
        # 计算加权和
        result = np.sum(y_softmax * acc_metrix, axis=2)
        
        return result
        
    except Exception as e:
        print(f"⚠️ DFL计算出错: {e}，使用简化实现")
        # 如果出错，返回简化的处理结果
        n, c, h, w = position.shape
        # 简单地取每4个通道的平均值作为边界框偏移
        reshaped = position.reshape(n, 4, c//4, h, w)
        return np.mean(reshaped, axis=2)

def box_process(position, img_size=(640, 640)):
    """处理边界框位置"""
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array([img_size[1] // grid_h, img_size[0] // grid_w]).reshape(1, 2, 1, 1)

    position = dfl(position)
    box_xy = grid + 0.5 - position[:, 0:2, :, :]
    box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
    xyxy = np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)

    return xyxy

def postprocess_yolo_output(outputs, obj_thresh=0.25, nms_thresh=0.45, img_size=(640, 640)):
    """
    YOLO输出后处理 - 参考yolo11.py的官方实现
    适配头盔检测的3个类别: helmet, head, person
    """
    boxes, scores, classes_conf = [], [], []
    defualt_branch = 3
    pair_per_branch = len(outputs) // defualt_branch
    
    # 处理3个分支的输出
    for i in range(defualt_branch):
        boxes.append(box_process(outputs[pair_per_branch * i], img_size))
        classes_conf.append(outputs[pair_per_branch * i + 1])
        scores.append(np.ones_like(outputs[pair_per_branch * i + 1][:, :1, :, :], dtype=np.float32))

    def sp_flatten(_in):
        ch = _in.shape[1]
        _in = _in.transpose(0, 2, 3, 1)
        return _in.reshape(-1, ch)

    boxes = [sp_flatten(_v) for _v in boxes]
    classes_conf = [sp_flatten(_v) for _v in classes_conf]
    scores = [sp_flatten(_v) for _v in scores]

    boxes = np.concatenate(boxes)
    classes_conf = np.concatenate(classes_conf)
    scores = np.concatenate(scores)

    # filter according to threshold
    boxes, classes, scores = filter_boxes(boxes, scores, classes_conf, obj_thresh)

    # nms
    nboxes, nclasses, nscores = [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        c = classes[inds]
        s = scores[inds]
        keep = nms_boxes(b, s, nms_thresh)

        if len(keep) != 0:
            nboxes.append(b[keep])
            nclasses.append(c[keep])
            nscores.append(s[keep])

    if not nclasses and not nscores:
        return [], [], []

    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)

    return boxes, classes, scores

def convert_to_original_coords(boxes, letterbox_info):
    """
    将letterbox坐标转换回原始图像坐标
    """
    if len(boxes) == 0:
        return boxes
        
    ratio = letterbox_info['ratio']
    dw = letterbox_info['dw']
    dh = letterbox_info['dh']
    
    # 移除padding
    boxes[:, [0, 2]] -= dw
    boxes[:, [1, 3]] -= dh
    
    # 缩放回原始尺寸
    boxes /= ratio
    
    return boxes

def test_rknn_model(model_path, test_image):
    """测试RKNN模型 - 使用官方yolo11.py的预处理和后处理逻辑"""
    print(f"\n🔧 测试RKNN模型: {model_path}")
    print("使用官方yolo11.py的预处理和后处理逻辑")
    
    try:
        from rknnlite.api import RKNNLite
        
        # 初始化RKNN
        rknn_lite = RKNNLite()
        
        # 加载RKNN模型
        print("📥 加载RKNN模型...")
        ret = rknn_lite.load_rknn(model_path)
        if ret != 0:
            print('❌ 加载RKNN模型失败!')
            return [], {}, 0
        print('✅ RKNN模型加载成功')
        
        # 初始化运行时环境
        print("🔧 初始化RKNN运行时...")
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
        if ret != 0:
            print('❌ RKNN运行时初始化失败!')
            rknn_lite.release()
            return [], {}, 0
        print('✅ RKNN运行时初始化成功')
        
        # 预处理图像 - 使用官方letterbox方法
        print("🖼️  预处理图像...")
        input_image, letterbox_info = preprocess_image(test_image, input_size=(640, 640))
        
        # 添加批次维度 - RKNN需要4维输入 (batch, height, width, channels)
        input_image = np.expand_dims(input_image, axis=0)
        
        print(f"   原始图像形状: {test_image.shape}")
        print(f"   预处理后形状: {input_image.shape}")
        print(f"   数据类型: {input_image.dtype}")
        print(f"   数据范围: [{input_image.min()}, {input_image.max()}]")
        print(f"   letterbox比例: {letterbox_info['ratio']:.3f}")
        print(f"   padding: dw={letterbox_info['dw']:.1f}, dh={letterbox_info['dh']:.1f}")
        
        # RKNN推理
        print("🚀 开始RKNN推理...")
        start_time = time.time()
        outputs = rknn_lite.inference(inputs=[input_image])
        inference_time = time.time() - start_time
        
        print(f"✅ RKNN推理完成，耗时: {inference_time:.4f}秒")
        
        # 检查推理是否成功
        if outputs is None:
            print("❌ RKNN推理失败，返回None")
            rknn_lite.release()
            return [], {}, inference_time
            
        print(f"   输出数量: {len(outputs)}")
        
        for i, output in enumerate(outputs):
            print(f"   输出 {i}: 形状={output.shape}, 类型={output.dtype}, 范围=[{output.min():.3f}, {output.max():.3f}]")
        
        # 后处理 - 使用官方yolo11.py的逻辑
        print("🔍 后处理检测结果...")
        boxes, classes, scores = postprocess_yolo_output(outputs, obj_thresh=0.25, nms_thresh=0.45)
        
        print(f"   过滤前输出: {len(outputs)}个tensor")
        print(f"   过滤后检测: {len(boxes)}个目标")
        
        # 转换坐标到原始图像
        if len(boxes) > 0:
            boxes = convert_to_original_coords(boxes, letterbox_info)
        
        # 格式化检测结果
        detections = []
        class_names = ["helmet", "head", "person"]  # 对应yolo11.py中的CLASSES
        
        for i in range(len(boxes)):
            detection = {
                "class": class_names[int(classes[i])],
                "confidence": float(scores[i]),
                "bbox": [float(x) for x in boxes[i]]  # [x1, y1, x2, y2]
            }
            detections.append(detection)
            print(f"   检测 {i+1}: {detection['class']} ({detection['confidence']:.3f}) at {detection['bbox']}")
        
        # 释放资源
        rknn_lite.release()
        
        # 统计信息
        stats = {
            "inference_time": inference_time,
            "output_shapes": [output.shape for output in outputs],
            "total_outputs": len(outputs),
            "detections_count": len(detections),
            "letterbox_ratio": letterbox_info['ratio'],
            "class_distribution": {}
        }
        
        # 统计各类别数量
        for det in detections:
            class_name = det['class']
            stats['class_distribution'][class_name] = stats['class_distribution'].get(class_name, 0) + 1
        
        return detections, stats, inference_time
        
    except Exception as e:
        print(f"❌ RKNN模型测试出错: {str(e)}")
        print(f"   错误类型: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return [], {}, 0


def compute_dfl(logits, reg_max=15):
    """
    计算DFL (Distribution Focal Loss) 解码 - 修复版本
    按照YOLO11标准实现：对每个边做softmax，再做期望
    """
    # logits: (4*(reg_max+1),) 或 (..., 4*(reg_max+1))
    K = reg_max + 1
    t = logits.reshape(-1, K)              # (...*4, K)
    
    # softmax - 数值稳定版本
    t = np.exp(t - t.max(axis=1, keepdims=True))
    t = t / (t.sum(axis=1, keepdims=True) + 1e-9)
    
    # 期望值计算
    proj = (t * np.arange(K, dtype=t.dtype)).sum(axis=1)
    return proj.reshape(-1, 4)             # (..., 4)  顺序: [l, t, r, b]

# parse_yolo_outputs函数已被新的postprocess_yolo_output函数替代

def calculate_iou(box1, box2):
    """计算两个边界框的IoU"""
    # box格式: [x1, y1, x2, y2]
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # 计算交集区域
    x1_inter = max(x1_1, x1_2)
    y1_inter = max(y1_1, y1_2)
    x2_inter = min(x2_1, x2_2)
    y2_inter = min(y2_1, y2_2)
    
    # 计算交集面积
    if x2_inter > x1_inter and y2_inter > y1_inter:
        intersection = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    else:
        intersection = 0.0
    
    # 计算并集面积
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def draw_detections(image, detections, output_path="output.jpg"):
    """在图像上绘制检测结果"""
    img_draw = image.copy()
    h, w = img_draw.shape[:2]
    
    # 定义颜色
    colors = {
        "person": (0, 255, 0),     # 绿色
        "helmet": (255, 0, 0),     # 蓝色
        "head": (0, 0, 255)        # 红色
    }
    
    print(f"\n绘制 {len(detections)} 个检测结果...")
    print(f"图像尺寸: {w}x{h}")
    
    for i, detection in enumerate(detections):
        class_name = detection["class"]
        confidence = detection["confidence"]
        bbox = detection["bbox"]
        
        # 获取颜色 - 为重叠的框使用不同颜色
        if class_name == "person":
            base_colors = [(0, 255, 0), (0, 200, 255), (255, 255, 0)]  # 绿、青、黄
            color = base_colors[i % len(base_colors)]
        else:
            color = colors.get(class_name, (128, 128, 128))
        
        # 边界检查和修正
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(x1+1, min(x2, w))
        y2 = max(y1+1, min(y2, h))
        
        print(f"  检测框 {i+1}: 原始坐标 {bbox}")
        print(f"  检测框 {i+1}: 修正坐标 ({x1},{y1})-({x2},{y2})")
        
        # 绘制边界框 - 使用更粗的线条
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 3)
        
        # 绘制标签
        label = f"{class_name}_{i+1}: {confidence:.2f}"
        
        # 计算文本大小
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        
        # 计算文本位置 - 避免超出边界
        text_x = min(x1, w - text_width - 5)
        text_y = y1 - 10 if y1 > text_height + 15 else y2 + text_height + 10
        text_y = max(text_height + 5, min(text_y, h - 5))
        
        # 绘制文本背景
        cv2.rectangle(img_draw, 
                     (text_x, text_y - text_height - 5), 
                     (text_x + text_width + 5, text_y + 5), 
                     color, -1)
        
        # 绘制文本
        cv2.putText(img_draw, label, 
                   (text_x + 2, text_y - 2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                   (255, 255, 255), 2)
        
        print(f"  {i+1}. {class_name} @ ({x1},{y1})-({x2},{y2}), 置信度: {confidence:.3f}")
    
    # 保存结果图像
    cv2.imwrite(output_path, img_draw)
    print(f"\n✅ 标注结果已保存到: {output_path}")
    
    return img_draw

# ONNX测试函数已删除 - 专注RKNN调试

def main():
    """主函数"""
    print("RKNN 模型测试工具")
    print("=" * 40)
    
    # 设置模型路径
    rknn_model_path = "/home/app/helmet.rknn"
    
    # 检查模型文件是否存在
    if not os.path.exists(rknn_model_path):
        print(f"❌ RKNN模型文件不存在: {rknn_model_path}")
        print("请确保模型文件存在后重新运行测试")
        return
    else:
        print(f"✅ RKNN模型路径: {rknn_model_path}")
        print(f"   文件大小: {os.path.getsize(rknn_model_path)} 字节")
    
    # 创建或加载测试图像
    test_image_path = "/home/app/test_image.png"
    if os.path.exists(test_image_path):
        test_image = cv2.imread(test_image_path)
        print(f"✅ 使用测试图像: {test_image_path}")
        print(f"   图像尺寸: {test_image.shape}")
    else:
        # 创建随机测试图像
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        print(f"⚠️  使用随机生成的测试图像")
        print(f"   图像尺寸: {test_image.shape}")
    
    # 测试RKNN模型
    rknn_detections, rknn_stats, rknn_time = test_rknn_model(rknn_model_path, test_image)
    
    # 显示结果
    print("\n" + "=" * 40)
    print("🔍 RKNN测试结果")
    print("=" * 40)
    
    print(f"RKNN检测数量: {len(rknn_detections)}")
    print(f"RKNN统计: {rknn_stats}")
    print(f"RKNN推理时间: {rknn_time:.4f}秒")
    
    # 如果有检测结果，显示详细信息
    if len(rknn_detections) > 0:
        print("\n详细检测结果:")
        for i, det in enumerate(rknn_detections):
            print(f"  {i+1}. {det['class']}: 置信度={det['confidence']:.3f}, bbox={det['bbox']}")
    
    # 如果有检测结果，绘制标注图像
    if len(rknn_detections) > 0:
        print("\n" + "=" * 40)
        print("🎨 绘制RKNN检测结果...")
        print("=" * 40)
        
        output_path = "/home/app/rknn_detection_result.jpg"
        draw_detections(test_image, rknn_detections, output_path)
    
    # 性能信息
    print(f"\n性能信息:")
    print(f"  RKNN推理时间: {rknn_time:.4f}秒")
    
    # 保存结果到文件
    result = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_image_shape": list(test_image.shape),
        "rknn": {
            "detections": len(rknn_detections),
            "stats": rknn_stats,
            "inference_time": rknn_time,
            "details": rknn_detections
        }
    }
    
    result_file = "/home/app/rknn_test_result.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 详细结果已保存到: {result_file}")

if __name__ == "__main__":
    main() 