import os
import time
import torch
import numpy as np
import logging
from collections import OrderedDict
from models.network_ffdnet import FFDNet as net
from utils import utils_logger
from utils import utils_image as util

def main():
    # ----------------------------------------
    # 1. 配置路径与参数
    # ----------------------------------------
    noise_level_img = 15              # 噪声水平
    model_name = 'ffdnet_gray'        # 灰度模型
    
    # 你的自定义路径
    L_path = r'D:\AAAlyk\experiment\exp6\images' 
    E_path = r'D:\AAAlyk\experiment\exp6\result'
    model_path = os.path.join('model_zoo', model_name + '.pth')

    if not os.path.exists(E_path):
        os.makedirs(E_path)

    # 日志设置
    utils_logger.logger_info('exp6_results', log_path=os.path.join(E_path, 'performance.log'))
    logger = logging.getLogger('exp6_results')

    # 设备准备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_channels = 1 if 'gray' in model_name else 3
    nc, nb = (64, 15) if n_channels == 1 else (96, 12)

    # ----------------------------------------
    # 2. 加载模型
    # ----------------------------------------
    model = net(in_nc=n_channels, out_nc=n_channels, nc=nc, nb=nb, act_mode='R')
    model.load_state_dict(torch.load(model_path), strict=True)
    model.eval()
    for _, v in model.named_parameters():
        v.requires_grad = False
    model = model.to(device)

    # ----------------------------------------
    # 3. 运行推理与性能统计
    # ----------------------------------------
    L_paths = util.get_image_paths(L_path)
    test_results = OrderedDict([('psnr', []), ('ssim', []), ('time', [])])

    logger.info(f"{'Image':<15} {'PSNR (dB)':<12} {'SSIM':<12} {'Time (s)':<12}")
    logger.info("-" * 55)

    for idx, img_path in enumerate(L_paths):
        img_name, ext = os.path.splitext(os.path.basename(img_path))
        
        # 读取并加噪
        img_H = util.imread_uint(img_path, n_channels=n_channels)
        img_L = util.uint2single(img_H)
        
        np.random.seed(seed=0)
        img_L += np.random.normal(0, noise_level_img/255., img_L.shape)
        
        # --- 新增：保存噪声原图 ---
        img_L_save = util.single2uint(img_L)
        util.imsave(img_L_save, os.path.join(E_path, img_name + '_noisy' + ext))
        # -----------------------

        img_L_tensor = util.single2tensor4(img_L).to(device)
        sigma = torch.full((1,1,1,1), noise_level_img/255.).type_as(img_L_tensor)

        # 计时开始
        if device.type == 'cuda': torch.cuda.synchronize()
        start_time = time.time()
        
        # 模型推理
        img_E_tensor = model(img_L_tensor, sigma)
        
        if device.type == 'cuda': torch.cuda.synchronize()
        elapsed_time = time.time() - start_time
        # 计时结束

        # 格式化输出图像
        img_E = util.tensor2uint(img_E_tensor)
        img_H = img_H.squeeze()

        # 计算指标
        psnr = util.calculate_psnr(img_E, img_H, border=0)
        ssim = util.calculate_ssim(img_E, img_H, border=0)

        test_results['psnr'].append(psnr)
        test_results['ssim'].append(ssim)
        test_results['time'].append(elapsed_time)

        logger.info(f"{img_name+ext:<15} {psnr:<12.2f} {ssim:<12.4f} {elapsed_time:<12.4f}")
        
        # 保存结果图
        util.imsave(img_E, os.path.join(E_path, img_name + ext))

    # ----------------------------------------
    # 4. 输出平均性能
    # ----------------------------------------
    ave_psnr = sum(test_results['psnr']) / len(test_results['psnr'])
    ave_ssim = sum(test_results['ssim']) / len(test_results['ssim'])
    ave_time = sum(test_results['time']) / len(test_results['time'])
    
    logger.info("-" * 55)
    logger.info(f"{'Average':<15} {ave_psnr:<12.2f} {ave_ssim:<12.4f} {ave_time:<12.4f}")

if __name__ == '__main__':
    main()