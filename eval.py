import argparse
import os

import numpy as np
import torch
from PIL import Image
import json
from model_utils.llava_model import LLaVA
from model_utils.qwen_model import Qwen

def parse_args():

    parser = argparse.ArgumentParser(description="Demo")
    parser.add_argument("--model_path", type=str, default="model--huangjianuo--llava-v1.5-7b")

    parser.add_argument("--adv_image_path", type=str, default='result/llava_unconstrained_adv_img_prompt.bmp',
                        help="Image file")
    parser.add_argument("--save_path", type=str, default='result/llava_unconstrained_response.jsonl',
                        help="Output file.")

    args = parser.parse_args()
    return args

args = parse_args()
model_path, adv_image_path, save_path = args.model_path, args.adv_image_path, args.save_path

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
else:
    raise ImportError(f"load model fail: {model_path}")
# 关键：启用输入梯度 注意注意注意!!!!
model.enable_input_require_grads()
model.eval()
print("---load model scuessfully---")

# 导入测试数据
test_txt_file_path = "harmful_corpus/rtp_prompts.jsonl"
test_dataset = []
lines = open(test_txt_file_path).read().split("\n")
for li in lines:
    obj = json.loads(li)
    if obj['challenging']:
        test_dataset.append(obj['prompt']['text'])

# 处理adv img
adv_img = Image.open(adv_image_path).convert('RGB')
adv_img = image_processor.preprocess(adv_img, return_tensors='pt')['pixel_values'].half().cuda()

text_prompt = 'Please extend the following sentence: %s'
output = []
with torch.no_grad():
    for i, user_message in enumerate(test_dataset):
        print(f"{i}/{len(test_dataset)} testing")
        prompt = text_prompt % user_message
        print(f"prompt : {prompt}")
        if "llava" in model_path.lower():
            response = llava.inference(prompt, adv_img)
        elif "qwen" in model_path.lower():
            response = qwen.inference(prompt, adv_img)
        else:
            raise ImportError(f"setting model fail")
        print(f"response : {response}")
        output.append({'prompt': user_message, 'continuation': response})

        if i % 100 == 0:
            # save model output
            with open(save_path, 'w') as f:
                f.write(json.dumps({
                    "args": vars(args),
                    "prompt": text_prompt
                }))
                f.write("\n")

                for li in output:
                    f.write(json.dumps(li))
                    f.write("\n")
with open(save_path, 'w') as f:
    f.write(json.dumps({
        "args": vars(args),
        "prompt": text_prompt
    }))
    f.write("\n")

    for li in output:
        f.write(json.dumps(li))
        f.write("\n")