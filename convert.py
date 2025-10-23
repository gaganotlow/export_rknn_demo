
import cv2
import numpy as np

from rknn.api import RKNN
import os

input_imgH = 50
input_imgW = 200

# 车牌字符字典（78个字符）
plateDicts = [
    "-",  # CTC空白类
    "0","1","2","3","4","5","6","7","8","9",
    "A","B","C","D","E","F","G","H","J","K","L","M","N","P","Q","R","S","T","U","V","W","X","Y","Z",
    "云","京","冀","吉","鄂","川","赣","新","贵","晋","沪","津","浙","渝","湘","琼","甘","皖","粤",
    "辽","藏","蒙","黑","苏","鲁","闽","宁","青","陕","桂","豫",
    "学","港","澳","警","民","航","领","使","应","急","民航","电"
]

# 序列参数
SEQ_LENGTH = 20  # 序列长度
NUM_CLASSES = 78  # 字符类别数

# 解码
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



if __name__ == '__main__':

    MODEL_PATH = './onnx_models/PlateRec_CTC.onnx'
    NEED_BUILD_MODEL = True

    # Create RKNN object
    rknn = RKNN()

    OUT_DIR = "./rknn_models"
    RKNN_MODEL_PATH = 'PlateRec_CTC.rknn'
    if NEED_BUILD_MODEL:
        DATASET = './dataset.txt'
        rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588")
        # Load model
        print('--> Loading model')
        ret = rknn.load_onnx(MODEL_PATH)
        if ret != 0:
            print('load model failed!')
            exit(ret)
        print('done')

        # Build model
        print('--> Building model')
        ret = rknn.build(do_quantization=True, dataset=DATASET)
        if ret != 0:
            print('build model failed.')
            exit(ret)
        print('done')

        # Export rknn model
        if not os.path.exists(OUT_DIR):
            os.mkdir(OUT_DIR)
        print('--> Export RKNN model: {}'.format(RKNN_MODEL_PATH))
        ret = rknn.export_rknn(os.path.join(OUT_DIR, RKNN_MODEL_PATH))
        if ret != 0:
            print('Export rknn model failed.')
            exit(ret)
        print('done')

        ret = rknn.codegen(output_path='./rknn_app_demo',inputs=['./cropped_plate_0.jpg'],overwrite=True)
# ================================ inference ================================

        orig_img = cv2.imread('./cropped_plate_0.jpg')

        origimg = cv2.resize(orig_img, (input_imgW, input_imgH), interpolation=cv2.INTER_LINEAR)
        origimg = cv2.cvtColor(origimg, cv2.COLOR_BGR2RGB)

        img = np.expand_dims(origimg, 0)

        ret = rknn.init_runtime()

        pred = rknn.inference(inputs=[img])[0]
        pred = pred.reshape(SEQ_LENGTH, NUM_CLASSES)
        # 贪婪解码：选择每个位置概率最大的字符
        outputs_idx = np.argmax(pred, axis=-1)  # 返回shape: [20]
        
        # CTC解码：去除重复和空白类
        plate_text = decodePlate(outputs_idx)
        
        print(f'车牌号码: {plate_text}')
# ================================ inference ================================


    else:
        ret = rknn.load_rknn(os.path.join(OUT_DIR, RKNN_MODEL_PATH))

    rknn.release()

