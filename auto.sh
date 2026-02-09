#!/bin/bash

echo "ONNX vs RKNN 模型对比测试容器启动"
echo "=================================="

# 设置环境变量
export PYTHONPATH="/home/app:$PYTHONPATH"

# 检查Python环境
echo "检查Python环境..."
python3 --version

# 检查必要的库
echo ""
echo "检查必要的库..."
python3 -c "import cv2; print('✅ OpenCV已安装，版本:', cv2.__version__)" 2>/dev/null || echo "❌ OpenCV未安装"
python3 -c "import numpy; print('✅ NumPy已安装，版本:', numpy.__version__)" 2>/dev/null || echo "❌ NumPy未安装"
python3 -c "from ultralytics import YOLO; print('✅ Ultralytics已安装')" 2>/dev/null || echo "❌ Ultralytics未安装"
python3 -c "from rknnlite.api import RKNNLite; print('✅ RKNN已安装')" 2>/dev/null || echo "❌ RKNN未安装"

# 检查模型文件
echo ""
echo "检查模型文件..."
if [ -f "/home/app/yolo.onnx" ]; then
    echo "✅ ONNX模型文件存在"
    ls -lh /home/app/yolo.onnx
else
    echo "❌ ONNX模型文件不存在: /home/app/yolo.onnx"
fi

if [ -f "/home/app/best.rknn" ]; then
    echo "✅ RKNN模型文件存在"
    ls -lh /home/app/best.rknn
else
    echo "❌ RKNN模型文件不存在: /home/app/best.rknn"
fi

# 检查测试图像
if [ -f "/home/app/test_image.png" ]; then
    echo "✅ 测试图像存在"
    ls -lh /home/app/test_image.png
else
    echo "⚠️  测试图像不存在，将使用随机生成的图像"
fi

echo ""
echo "开始运行对比测试..."
echo "===================="

# 切换到工作目录
cd /home/app

# 运行对比脚本
python3 app.py

echo ""
echo "对比测试完成！"
echo "=============="

# 检查结果文件
if [ -f "/home/app/comparison_result.json" ]; then
    echo "✅ 结果文件已生成"
    ls -lh /home/app/comparison_result.json
    echo ""
    echo "简要结果:"
    python3 -c "
import json
try:
    with open('/home/app/comparison_result.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f'测试时间: {data[\"timestamp\"]}')
    print(f'ONNX检测数量: {data[\"onnx\"][\"detections\"]}')
    print(f'RKNN检测数量: {data[\"rknn\"][\"detections\"]}')
    print(f'ONNX推理时间: {data[\"onnx\"][\"inference_time\"]:.4f}秒')
    print(f'RKNN推理时间: {data[\"rknn\"][\"inference_time\"]:.4f}秒')
except Exception as e:
    print(f'读取结果文件失败: {e}')
"
else
    echo "❌ 结果文件未生成"
fi

echo ""
echo "容器将保持运行状态，您可以:"
echo "1. 查看日志: docker logs <container_name>"
echo "2. 进入容器: docker exec -it <container_name> /bin/bash"
echo "3. 复制结果文件: docker cp <container_name>:/home/app/comparison_result.json ." 