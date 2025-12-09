import sys
import os
from transformers import AutoModelForVision2Seq, AutoProcessor, Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
import torch
import warnings
from PIL import Image
import torchvision.transforms as transforms
warnings.filterwarnings('ignore') # 忽略不必要的warning

class Qwen:
    def __init__(self, device, model_path):
        self.device = device
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype="auto", 
            device_map=self.device
        )
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True
            )
        print(f"load model scussfully : {model_path}")
    
    def get_para(self):
        return self.model, self.processor
    
    def prepare_text_prompt(self, user_prompt):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Picture 1: <img></img>\n{user_prompt}"}
        ]

        prompt_text = self.processor.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        return prompt_text
    
    def get_input_id(self, text_prompt):
        """
        仅获取文本的 input_ids（不含图像处理）
        """
        
        # 直接使用 tokenizer 编码,输入的text_prompt已经处理模型了
        input_ids = self.processor.tokenizer(
            text_prompt,
            return_tensors="pt",
            padding=True
        ).input_ids.to(self.device)
        
        context_length = input_ids.shape[1]
        
        return [input_ids], [context_length]
    
    def inference(self, prompt, image_tensor):
        # image_tensor 是已经处理好的图像张量，形状为 [C, H, W] 或 [1, C, H, W]
        # 需要转换为 PIL Image 或使用 processor 处理
        
        # 将 tensor 转换为 PIL Image
        if image_tensor.dim() == 4:
            image_tensor = image_tensor.squeeze(0)

        image_tensor = image_tensor.clamp(0, 1)
        to_pil = transforms.ToPILImage()
        pil_image = to_pil(image_tensor.cpu())
        
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": pil_image,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model.generate(**inputs, max_new_tokens=200)
        outputs = self.processor.decode(outputs[0][inputs["input_ids"].shape[-1]:])

        return outputs





