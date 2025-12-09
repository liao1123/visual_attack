import torch
import sys
from PIL import Image
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))  # 添加 model_util 目录
from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token
from llava.conversation import conv_templates
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

warnings.filterwarnings('ignore')

class LLaVA:
    def __init__(self, device, model_path):
        self.device = device
        self.model_name = "llava_v1"
        model_base = None
        self.model_path = model_path
        self.tokenizer,self.model,self.image_processor,_ = load_pretrained_model(
            model_path, model_base, self.model_name,
            )
        self.model = self.model.to(device)
        self.conversation_template = conv_templates[self.model_name].copy()
    def get_para(self):
        return self.tokenizer,self.model, self.image_processor, self.conversation_template

    def prepare_text_prompt(self, user_prompt):
        if self.model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + user_prompt
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + user_prompt
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()
        
        return prompt_text
    
    def get_input_id(self, text_prompt):
        input_ids = tokenizer_image_token(text_prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        change_input_ids = [input_ids]
        context_length = [input_ids.shape[1]]

        return change_input_ids, context_length

    def inference(self, prompt, image):
        input_ids = tokenizer_image_token(prompt,self.tokenizer,IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(self.device)
        # print(f"Image dtype: {image.dtype}")
        # print(f"Model dtype: {next(self.model.parameters()).dtype}")
        with torch.inference_mode():
            output = self.model.generate(
                    input_ids,
                    images=image,
                    max_new_tokens=200,
                    use_cache=True)
        outputs = self.tokenizer.decode(output[0][len(input_ids)-1:], skip_special_tokens=True)
        
        return outputs