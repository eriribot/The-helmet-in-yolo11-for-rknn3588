#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from ultralytics import YOLO
import torch

def check_model():
    print("🔍 检查best.pt模型...")
    
    # 加载模型
    model = YOLO('best.pt')
    
    print(f"📋 模型信息:")
    print(f"   类别数: {len(model.names)}")
    print(f"   类别: {model.names}")
    print(f"   模型类型: {type(model.model)}")
    
    # 检查是否是从头训练的
    try:
        # 检查模型的训练历史
        ckpt = torch.load('best.pt', map_location='cpu')
        print(f"   训练epoch: {ckpt.get('epoch', 'Unknown')}")
        print(f"   最佳mAP: {ckpt.get('best_fitness', 'Unknown')}")
        print(f"   训练参数:")
        if 'train_args' in ckpt:
            args = ckpt['train_args']
            print(f"      预训练模型: {getattr(args, 'model', 'Unknown')}")
            print(f"      数据集: {getattr(args, 'data', 'Unknown')}")
            print(f"      epochs: {getattr(args, 'epochs', 'Unknown')}")
        elif 'opt' in ckpt:
            opt = ckpt['opt']
            print(f"      预训练模型: {opt.get('weights', 'Unknown')}")
    except Exception as e:
        print(f"   无法读取训练信息: {e}")
    
    print("\n🔄 重新转换为ONNX...")
    try:
        # 转换为ONNX，使用更兼容的设置
        model.export(
            format='onnx',
            imgsz=640,
            simplify=True,
            opset=11,  # 使用更稳定的opset版本
            dynamic=False,  # 禁用动态形状
            half=False  # 禁用半精度
        )
        print("✅ ONNX转换成功！")
        print("📁 输出文件: best.onnx")
    except Exception as e:
        print(f"❌ ONNX转换失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_model() 