import torch
import os
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
from huggingface_hub import snapshot_download
# more libs to get
# import pandas as pd
# from trl import SFTTrainer, SFTConfig
# from transformers import AutoModelForCausalLM, AutoTokenizer

print(torch.cuda.is_available())

print(torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

# for trying to use HuatuoGPT medical reasoning LLM to be virtual patient
# let model use the 1 available GPU
# model = AutoModelForCausalLM.from_pretrained("FreedomIntelligence/HuatuoGPT-o1-7B",torch_dtype="auto",device_map=""0": "cuda:"+torch.cuda.get_device_name(0))
# tokenizer = AutoTokenizer.from_pretrained("FreedomIntelligence/HuatuoGPT-o1-7B")
#
# input_text = "How to stop a cough?"
# messages = [{"role": "user", "content": input_text}]
#
# inputs = tokenizer(tokenizer.apply_chat_template(messages, tokenize=False,add_generation_prompt=True
# ), return_tensors="pt").to("cuda")
# outputs = model.generate(**inputs, max_new_tokens=2048)
# print(tokenizer.decode(outputs[0], skip_special_tokens=True))
