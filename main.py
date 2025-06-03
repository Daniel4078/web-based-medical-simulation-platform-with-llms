import torch
import torch.distributed as dist
import os
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "0"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
# import pandas as pd
# from trl import SFTTrainer, SFTConfig
# from vllm import SamplingParams
from unsloth import FastLanguageModel
from transformers import TextStreamer

from transformers import AutoModelForCausalLM, AutoTokenizer


# try to use HuatuoGPT medical reasoning LLM to be virtual patient

PATH = "/vol/bitbucket/jw2824/individual/HuatuoGPT"
# model = AutoModelForCausalLM.from_pretrained(PATH, torch_dtype="auto",device_map="auto")
# tokenizer = AutoTokenizer.from_pretrained(PATH)

input_text = "A 32 year old male is having a major haemorrhage from a stab wound to the left femoral artery at 8pm."
context = "A virtual patient with some certain medical conditions will be described by the user. As an accurate assistent, you will simulate and describe how the virtual patient's health status changes every hour."
messages = [{"role":"system", "content": context}, {"role": "user", "content": input_text}]

# inputs = tokenizer(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(model.device)
# outputs = model.generate(**inputs, max_new_tokens=1024)
# print(tokenizer.decode(outputs[0], skip_special_tokens=True))

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = PATH,
    max_seq_length = 1024, # increase for longer reasoning traces
    load_in_4bit = True,
    fast_inference = True,
    max_lora_rank = 32, # Larger rank = smarter, but slower
    gpu_memory_utilization = 0.6, # Reduce if out of memory
    local_files_only=True,
    cache_dir = "/vol/bitbucket/jw2824/cache",
    )

FastLanguageModel.for_inference(model)

# maybe customize chat template in Jinja templating language
# template = tokenizer.chat_template
# print(template)
# test = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
# print(test)

inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
text_streamer = TextStreamer(tokenizer)
outputs = model.generate(input_ids = inputs, streamer = text_streamer, max_new_tokens = 1024) # this prints model output automatically


# print(tokenizer.decode(outputs[0], skip_special_tokens=True))

dist.destroy_process_group()