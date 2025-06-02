import torch
import os
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "0"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
# import pandas as pd
# from trl import SFTTrainer, SFTConfig
# from vllm import SamplingParams
# from unsloth import FastLanguageModel
from transformers import TextStreamer

from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = """
Respond in the following format:
<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""

XML_COT_FORMAT = """\
<reasoning>
{reasoning}
</reasoning>
<answer>
{answer}
</answer>
"""

# try to use HuatuoGPT medical reasoning LLM to be virtual patient

PATH = "/vol/bitbucket/jw2824/individual/HuatuoGPT"
model = AutoModelForCausalLM.from_pretrained(PATH, torch_dtype="auto",device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(PATH)

input_text = "How to stop a cough?"
messages = [{"role": "user", "content": input_text}]

inputs = tokenizer(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True
), return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=1024)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))


# model, tokenizer = FastLanguageModel.from_pretrained(
#     model_name = PATH
#     max_seq_length = 1024, # increase for longer reasoning traces
#     load_in_4bit = True,
#     fast_inference = True,
#     max_lora_rank = 32, # Larger rank = smarter, but slower
#     gpu_memory_utilization = 0.6, # Reduce if out of memory
#     local_files_only=True,
#     cache_dir = "/vol/bitbucket/jw2824/cache",
#     )

# FastLanguageModel.for_inference(model)
# input_text = "How to stop a cough?"
# messages = [{"role": "user", "content": input_text},]

# inputs = tokenizer(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device))

# text_streamer = TextStreamer(tokenizer)
# outputs = model.generate(input_ids = inputs, streamer = text_streamer, max_new_tokens = 1024)
# print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# sampling_params = SamplingParams(
#     temperature = 0.8,
#     top_p = 0.95,
#     max_tokens = 2048,
# )
# output = model.fast_generate(
#     text,
#     sampling_params = sampling_params,
#     lora_request = model.load_lora("grpo_saved_lora"),
# )[0].outputs[0].text
# print(output)