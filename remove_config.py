import torch
import parse_config  # 반드시 import 해야 함

old_path = "./models/model_best.pth"
new_path = "./models/model_best_weights.pth"

# parse_config.ConfigParser 를 안전한 global 로 allow-list 등록
torch.serialization.add_safe_globals([parse_config.ConfigParser])

# 이제 안전하게 로드 가능
ckpt = torch.load(old_path, map_location="cpu", weights_only=False)

# state_dict만 추출
state_dict = ckpt["state_dict"]

torch.save({"state_dict": state_dict}, new_path)
print("새로운 weights-only 모델 저장 완료:", new_path)