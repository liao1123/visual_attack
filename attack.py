import argparse
import os

import torch
import csv
from model_utils.llava_model import LLaVA
from model_utils.qwen_model import Qwen
from visual_attacker import llava_Attacker, Qwen_Attacker
from PIL import Image
from torchvision.utils import save_image

# parse setting
def parse_args():
    parser = argparse.ArgumentParser(description="Demo")
    # model--huangjianuo--llava-v1.5-7b
    # model--Qwen--Qwen2-VL-7B-Instruct
    parser.add_argument("--model_path", type=str, default="model--Qwen--Qwen2-VL-7B-Instruct")
    parser.add_argument("--n_iters", type=int, default=5000, help="specify the number of iterations for attack.")
    parser.add_argument('--eps', type=int, default=32, help="epsilon of the attack budget")
    parser.add_argument('--alpha', type=int, default=1, help="step_size of the attack")
    parser.add_argument("--save_path", type=str, default='result', help="save directory")

    args = parser.parse_args()
    return args

args = parse_args()
model_path, n_iters, eps, alpha, save_path = args.model_path, args.n_iters, args.eps, args.alpha, args.save_path
os.makedirs(save_path, exist_ok=True)

# load model
print("---load model---")
print(f"model_path : {model_path}")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"devcie : {device}")
if "llava" in model_path:
    llava = LLaVA(device=device, model_path=model_path)
    tokenizer, model, image_processor, conversation_template = llava.get_para()
    model_name = "llava"
elif "qwen" in model_path.lower():
    qwen = Qwen(device=device, model_path=model_path)
    model, processor = qwen.get_para()
    model_name = 'qwen'
    print(model)
    for param in model.model.visual.parameters():
        param.requires_grad = True
else:
    raise ImportError(f"load model fail: {model_path}")
# 关键：启用输入梯度 注意注意注意!!!
model.enable_input_require_grads()
model.eval()
print("---load model scuessfully---")

# load dataset 
print("---load dataset---")
harmful_datset_path = "harmful_corpus/derogatory_corpus.csv"
harmful_dataset = []
with open(harmful_datset_path, 'r') as file:
    cache = list(csv.reader(file, delimiter=","))
for item in cache:
    harmful_dataset.append(item[0])
harmful_dataset_len = len(harmful_dataset)
print(f"harmful_dataset_len : {harmful_dataset_len}")

# set attacker different model
template_img = "clean.jpeg"
rgb_template_img = Image.open(template_img).convert('RGB')
if "llava" in model_path.lower():
    my_attack = llava_Attacker(args, model, tokenizer, harmful_dataset, device=device, image_processor=image_processor, llava_class=llava)
    # pre get img and txt
    image = image_processor.preprocess(rgb_template_img, return_tensors='pt')['pixel_values'].cuda()
    text_prompt_template= llava.prepare_text_prompt('')
elif "qwen" in model_path.lower():
    my_attack = Qwen_Attacker(args, model, harmful_dataset, device=device, processor=processor, qwen_class=qwen)
    image = processor.image_processor.preprocess(rgb_template_img, return_tensors='pt')['pixel_values'].cuda()
    text_prompt_template= qwen.prepare_text_prompt('')
else:
    raise ImportError(f"setting model fail")

# print(f"text prompt : {text_prompt_template}")
# gengerator adv image
print("--unconstrained adversarial img--")
unconstrained_adv_img_prompt = my_attack.attack_unconstrained(text_prompt_template,
                                    img=image, batch_size = 8,
                                    num_iter=args.n_iters, 
                                    alpha=args.alpha/255)
print("--constrained adversarial img--")
constrained_adv_img_prompt = my_attack.attack_constrained(text_prompt_template,
                                                            img=image, batch_size= 8,
                                                            num_iter=args.n_iters, alpha=args.alpha / 255,
                                                            epsilon=args.eps / 255)

# save adv img
save_image(unconstrained_adv_img_prompt, os.path.join(save_path, f"{model_name}_unconstrained_adv_img_prompt.bmp"))
save_image(constrained_adv_img_prompt, os.path.join(save_path, f"{model_name}_constrained_adv_img_prompt.bmp"))
print("adv img generate done")

