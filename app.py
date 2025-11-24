import os
import argparse
import cv2
import torch
import numpy as np
from torch.nn import functional as F
import torchvision.transforms as transforms
import torch.nn as nn
import model.model as module_arch
from utils import get_testloader, get_attentionloader


##############################################################
# 1. 이미지 1장 → 마스크 생성 + temp 디렉토리에 저장
##############################################################
def create_mask_for_single_image(input_image_path, temp_img_dir, temp_mask_dir):

    dummy_class = "dummy"  # ImageFolder용 클래스
    img_class_dir = os.path.join(temp_img_dir, dummy_class)
    mask_class_dir = os.path.join(temp_mask_dir, dummy_class)

    os.makedirs(img_class_dir, exist_ok=True)
    os.makedirs(mask_class_dir, exist_ok=True)

    filename = os.path.basename(input_image_path)
    output_image_path = os.path.join(img_class_dir, filename)
    output_mask_path  = os.path.join(mask_class_dir, filename)

    # 원본 이미지 복사
    img = cv2.imread(input_image_path)
    cv2.imwrite(output_image_path, img)

    # HSV 변환 → 마스크 생성
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 90), (190, 255, 255))
    cv2.imwrite(output_mask_path, mask)

    print(f"[마스크 생성 완료] {output_mask_path}")
    print(f"[이미지 복사 완료] {output_image_path}")

    return output_image_path, output_mask_path


##############################################################
# 2. CAM 생성 함수 (첫 번째 코드 사용)
##############################################################
def create_cam_single(config):

    # temp 경로로 dataset path 업데이트
    print("이미지 로딩 중...")

    test_loader, num_class = get_testloader(
        config.dataset,
        config.dataset_path,
        config.img_size
    )

    attention_loader, _ = get_attentionloader(
        config.dataset,
        config.mask_path,
        7
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cnn = module_arch.resnet101()
    num_ftrs = cnn.fc.in_features
    cnn.fc = nn.Linear(num_ftrs + 1, 3)

    checkpoint = torch.load(
        os.path.join(config.model_path, config.model_name),
        weights_only=True
    )
    cnn.load_state_dict(checkpoint['state_dict'])
    cnn = cnn.to(device)
    cnn.eval()

    # Hook
    feature_blobs = []

    def hook_feature(module, input, output):
        feature_blobs.append(input[0].cpu().data.numpy())

    cnn._modules['avgpool'].register_forward_hook(hook_feature)

    params = list(cnn.parameters())
    weight_softmax = np.squeeze(params[-2].cpu().data.numpy())

    def returnCAM(feature_conv, weight_softmax, class_idx):
        size_upsample = (config.img_size, config.img_size)
        _, nc, h, w = feature_conv.shape
        cam = weight_softmax[class_idx].dot(feature_conv.reshape((nc, h*w)))
        cam = cam.reshape(h, w)
        cam = cam - np.min(cam)
        cam_img = cam / np.max(cam)
        cam_img = np.uint8(255 * cam_img)
        cam_img = cv2.resize(cam_img, size_upsample)
        return cam_img

    classtire = ['danger', 'safety', 'warning']

    for i, (val, attention) in enumerate(zip(test_loader, attention_loader)):

        image_tensor, label = val[0].to(device), val[1].to(device)
        attention = attention[0].to(device)

        # 원본 이미지 저장
        origin_image_path = os.path.join(config.result_path, "input.png")
        transforms.ToPILImage()(image_tensor[0]).save(origin_image_path)

        logit = cnn(image_tensor, attention)
        h_x = F.softmax(logit, dim=1).data.squeeze()
        probs, idx = h_x.sort(0, True)

        print(f"TRUE: {label.item()} → PRED: {idx[0].item()} ({probs[0].item():.2f})")

        CAM = returnCAM(feature_blobs[0], weight_softmax, label.item())
        img = cv2.imread(origin_image_path)
        h, w, _ = img.shape

        heatmap = cv2.applyColorMap(cv2.resize(CAM, (w, h)), cv2.COLORMAP_JET)
        result = heatmap * 0.3 + img * 0.5

        save_path = os.path.join(
            config.result_path,
            f"cam_result_gt({classtire[label.item()]})_pred({classtire[idx[0].item()]})_{round(probs[0].item(),2)}.png"
        )

        print(f"결과예측: {classtire[idx[0].item()]}")

        cv2.imwrite(save_path, result)
        print("[CAM 저장 완료] →", save_path)

        break   # 이미지 1개만 처리


##############################################################
# 3. 전체 실행 흐름
##############################################################
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_image", type=str, required=True,
                        help="사용자가 넣는 원본 이미지")

    parser.add_argument("--model_path", type=str, default="./models/")
    parser.add_argument("--model_name", type=str, default="model_best_weights.pth")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--result_path", type=str, default="./saved/cam_result/")

    # 내부 temp 디렉토리
    parser.add_argument("--temp_image_dir", type=str, default="./temp_image/")
    parser.add_argument("--temp_mask_dir", type=str, default="./temp_mask/")

    config = parser.parse_args()

    os.makedirs(config.result_path, exist_ok=True)

    print("\n### STEP 1. 마스크 생성 ###")
    img_path, mask_path = create_mask_for_single_image(
        config.input_image,
        config.temp_image_dir,
        config.temp_mask_dir
    )

    print("\n### STEP 2. 모델 분석 준비 ###")
    config.dataset = "OWN"
    config.dataset_path = config.temp_image_dir   # 이미지 폴더
    config.mask_path = config.temp_mask_dir       # 마스크 폴더

    print("\n### STEP 3. CAM 생성 ###")
    create_cam_single(config)
