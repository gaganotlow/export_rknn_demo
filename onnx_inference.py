#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
车牌识别CTC模型 ONNX推理脚本
用于测试ONNX模型并与RKNN结果对比
"""

import os
import cv2
import numpy as np
import onnxruntime as ort
import time
import warnings

# 过滤ONNX Runtime的警告信息
warnings.filterwarnings('ignore', category=UserWarning, module='onnxruntime')
os.environ['ORT_LOGGING_LEVEL'] = '3'  # 只显示错误信息

# 车牌字符字典（78个字符）
plateDicts = [
    "-",  # CTC空白类
    "0","1","2","3","4","5","6","7","8","9",
    "A","B","C","D","E","F","G","H","J","K","L","M","N","P","Q","R","S","T","U","V","W","X","Y","Z",
    "云","京","冀","吉","鄂","川","赣","新","贵","晋","沪","津","浙","渝","湘","琼","甘","皖","粤",
    "辽","藏","蒙","黑","苏","鲁","闽","宁","青","陕","桂","豫",
    "学","港","澳","警","民","航","领","使","应","急","民航","电"
]

# 模型路径
ONNX_MODEL = './PlateRec_CTC.onnx'

# 序列参数
SEQ_LENGTH = 20  # 序列长度
NUM_CLASSES = 78  # 字符类别数


def rec_pre_processing(img, size=(50, 200)):
    """
    车牌识别前处理（ONNX/TensorRT格式 - NCHW）
    Args:
        img: 输入图像 (BGR格式)
        size: 目标尺寸 (height, width)
    Returns:
        处理后的图像数组
    """
    # 调整图像尺寸 - cv2.resize参数是(width, height)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 
    img = cv2.resize(img, (200, 50))
    img = img.transpose(2, 0, 1) 
    img = np.expand_dims(img, axis=0).astype(np.float32) / 255.0  # NCHW + 归一化

    return img


def decodePlate(preds):
    """
    CTC解码：去除重复字符和空白类
    Args:
        preds: 预测的字符索引序列 [seq_length]
    Returns:
        解码后的车牌字符串
    """
    pre = 0
    newPreds = []
    
    for i in range(len(preds)):
        # 去除重复字符和空白类(索引0)
        if preds[i] != 0 and preds[i] != pre:
            newPreds.append(preds[i])
        pre = preds[i]
    
    # 转换为字符串
    plate = ""
    for i in newPreds:
        if int(i) < len(plateDicts):
            plate += plateDicts[int(i)]
    
    return plate


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='车牌识别ONNX推理工具')
    parser.add_argument('--model', type=str, default=ONNX_MODEL,
                        help='ONNX模型路径')
    parser.add_argument('--image', type=str, default='./test.jpg',
                        help='测试图像路径')
    
    args = parser.parse_args()
    
    print('车牌识别 ONNX 推理测试')
    
    # 1. 读取图像
    img = cv2.imread(args.image)
    if img is None:
        print(f'无法读取图像 {args.image}')
        return
    
    # 2. 检查模型文件是否存在
    if not os.path.exists(args.model):
        print(f"ONNX模型不存在: {args.model}")
        return
    
    # 3. 初始化ONNX推理会话
    available_providers = ort.get_available_providers()
    
    providers = []
    if 'CUDAExecutionProvider' in available_providers:
        providers.append('CUDAExecutionProvider')
    elif 'TensorrtExecutionProvider' in available_providers:
        providers.append('TensorrtExecutionProvider')
    providers.append('CPUExecutionProvider')
    
    # 配置session选项以减少日志输出
    sess_options = ort.SessionOptions()
    sess_options.log_severity_level = 3  # 只显示错误
    
    # 创建ONNX Runtime会话
    session = ort.InferenceSession(
        args.model,
        sess_options=sess_options,
        providers=providers
    )
    
    # 获取输入输出信息
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print(f'输入节点: {input_name}, 输出节点: {output_name}')



    # ================================ inference ================================
    
    # 4. 前处理
    print('--> 图像前处理')
    input_data = rec_pre_processing(img, (50, 200))
    print(f'前处理后数据形状: {input_data.shape}')
    print(f'数据范围: [{input_data.min():.3f}, {input_data.max():.3f}]')
    print(f'均值: {np.mean(input_data)}')
    print(f'标准差: {np.std(input_data)}')

    # 5. 推理
    print('--> 执行推理')
    start_time = time.time()
    outputs = session.run(
        [output_name],
        {input_name: input_data}
    )
    inference_time = (time.time() - start_time) * 1000
    print(f'推理完成，耗时: {inference_time:.2f} ms')
    
    # 6. 后处理
    print('--> 后处理')
    pred = outputs[0]
    print(pred)
    
    # 确保输出是二维的 [seq_length, num_classes]
    if len(pred.shape) == 1:
        # [1560] -> [20, 78]
        pred = pred.reshape(SEQ_LENGTH, NUM_CLASSES)
    elif len(pred.shape) == 3:
        # [1, 20, 78] -> [20, 78]
        pred = pred.squeeze(0)
    
    # 贪婪解码：选择每个位置概率最大的字符
    outputs_idx = np.argmax(pred, axis=-1)  # 返回shape: [20]
    
    # CTC解码：去除重复和空白类
    plate_text = decodePlate(outputs_idx)
    
    print(f'车牌号码: {plate_text}')
    print(f'推理时间: {inference_time:.2f} ms')
    print(f'预测序列: {outputs_idx}')

    # ================================ inference end ================================


if __name__ == '__main__':
    main()
