from __future__ import print_function, division
import argparse
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from collections import deque
import time
import gc
import pandas as pd

# 导入项目核心模块（确保路径正确）
from model import ViT_ST_ST_Compact3_TDC_gra_sharp
from Loadtemporal_data_test import Normaliztion, ToTensor
from TorchLossComputer import TorchLossComputer

# 全局配置（对齐原项目）
clip_frames = 160  # 模型输入帧长度
image_size = (128, 128)  # 人脸裁剪尺寸
gra_sharp = 2.0  # 模型sharp参数
clip_frames_test = 160 + 60  # 对齐Loadtemporal_data_test的帧长度

def parse_args():
    parser = argparse.ArgumentParser(description="PhysFormer Real-time Inference (CPU/GPU)")
    parser.add_argument('--gpu', type=int, default=-1, help='GPU id (use -1 for CPU)')
    parser.add_argument('--model_path', type=str, default='Physformer_VIPL_fold1.pkl', 
                        help='Trained model checkpoint path')
    parser.add_argument('--camera_id', type=int, default=0, help='Camera device id (0 for default camera)')
    parser.add_argument('--frame_rate', type=float, default=25.0, help='Camera frame rate')
    parser.add_argument('--face_detection', action='store_true', default=True, 
                        help='Enable face detection (crop face region)')
    return parser.parse_args()

def face_detection(frame, face_cascade):
    """人脸检测与裁剪（对齐原项目的resize逻辑）"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) > 0:
        x, y, w, h = faces[0]
        # 裁剪并resize（对齐Loadtemporal_data_test的132→128裁剪）
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (132, 132), interpolation=cv2.INTER_CUBIC)[2:130, 2:130, :]
        return face
    else:
        # 无检测到人脸时，按原逻辑resize
        return cv2.resize(frame, (132, 132), interpolation=cv2.INTER_CUBIC)[2:130, 2:130, :]

def preprocess_frames(frames):
    """帧预处理（修复transpose参数错误，严格对齐原项目逻辑）"""
    frames_np = np.array(frames)  # [T, H, W, C]
    # 归一化 [-1, 1]（和Normaliztion类一致：(image - 127.5)/128）
    frames_np = (frames_np - 127.5) / 128.0
    # 转Tensor格式: [1, 1, C, T, H, W]（对齐inference_OneSample的输入格式）
    frames_tensor = torch.from_numpy(frames_np.astype(np.float32)).float()
    
    # ========== 核心修复：Tensor的transpose分步执行 ==========
    # 原NumPy格式：[T, H, W, C] → 目标：[C, T, H, W]
    frames_tensor = frames_tensor.permute(3, 0, 1, 2)  # PyTorch推荐用permute处理多维度转换
    # 等价分步transpose（效果相同）：
    # frames_tensor = frames_tensor.transpose(0, 3)  # [C, H, W, T]
    # frames_tensor = frames_tensor.transpose(1, 2)  # [C, W, H, T]
    # frames_tensor = frames_tensor.transpose(1, 3)  # [C, T, H, W]
    
    frames_tensor = frames_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, C, T, H, W]
    return frames_tensor

def realtime_inference(args):
    # 初始化人脸检测器（OpenCV自带，确保路径正确）
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    # 初始化模型（强制CPU）
    model = init_model(args)
    # 初始化摄像头（保留原画面参数）
    cap = cv2.VideoCapture(args.camera_id)
    cap.set(cv2.CAP_PROP_FPS, args.frame_rate)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # 帧缓存（对齐原项目的clip_frames=160）
    FRAME_BUFFER = deque(maxlen=clip_frames)
    
    print("="*50)
    print(f"实时推理已启动 | 摄像头ID: {args.camera_id}")
    print(f"模型路径: {args.model_path} | 设备: CPU")  # 明确标注CPU
    print("提示：缓存满160帧后开始输出心率 | 按'q'退出")
    print("="*50)
    
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取摄像头帧，退出")
                break
            
            # 1. 人脸检测+裁剪（保留原画面，仅处理推理用帧）
            if args.face_detection:
                processed_frame = face_detection(frame, face_cascade)
            else:
                processed_frame = cv2.resize(frame, (132, 132), interpolation=cv2.INTER_CUBIC)[2:130, 2:130, :]
            
            # 2. 添加到帧缓存
            FRAME_BUFFER.append(processed_frame)
            
            # 3. 缓存满160帧后执行推理
            if len(FRAME_BUFFER) == clip_frames:
                start_time = time.time()
                
                # 帧预处理
                input_tensor = preprocess_frames(list(FRAME_BUFFER))
                # ========== 强制CPU（关键） ==========
                input_tensor = input_tensor.cpu()
                
                # 模型推理
                rPPG, Score1, Score2, Score3 = model(input_tensor[:, 0, :, :, :, :], gra_sharp)
                rPPG = rPPG[0, :clip_frames]  # 截取有效rPPG信号
                
                # 计算心率（frame_rate_tensor强制CPU）
                frame_rate_tensor = torch.tensor(args.frame_rate).cpu()  # 移除cuda()调用
                hr_pred = TorchLossComputer.cross_entropy_power_spectrum_forward_pred(rPPG, frame_rate_tensor) + 40
                hr_pred = hr_pred.item()  # 无需判断GPU，直接取item()
                
                # 控制台打印
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                infer_time = (time.time() - start_time) * 1000  # 推理耗时(ms)
                print(f"[{timestamp}] 心率预测值: {hr_pred:.1f} BPM | 推理耗时: {infer_time:.1f} ms")
                
                # 释放内存
                del input_tensor, rPPG
                gc.collect()
            
            # 4. 显示画面
            cv2.imshow('PhysFormer Real-time (CPU)', frame)
            
            # 按q退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ 实时推理已退出")

def init_model(args):
    """初始化模型（强制CPU）"""
    model = ViT_ST_ST_Compact3_TDC_gra_sharp(
        image_size=(160, 128, 128),
        patches=(4, 4, 4),
        dim=96,
        ff_dim=144,
        num_heads=4,
        num_layers=12,
        dropout_rate=0.1,
        theta=0.7
    )
    
    # 加载预训练权重（强制CPU）
    if os.path.exists(args.model_path):
        state_dict = torch.load(args.model_path, map_location='cpu')  # 强制加载到CPU
        model.load_state_dict(state_dict)
    else:
        raise FileNotFoundError(f"Model checkpoint not found: {args.model_path}")
    
    # 强制CPU
    model = model.cpu()
    model.eval()
    return model
if __name__ == "__main__":
    args = parse_args()
    # 强制CPU模式（如果指定）
    if args.gpu == -1:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    realtime_inference(args)