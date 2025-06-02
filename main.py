import torch
# import os
# os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
# from huggingface_hub import snapshot_download
# import pandas as pd
# from trl import SFTTrainer, SFTConfig
# from vllm import SamplingParams
from unsloth import FastLanguageModel
from transformers import TextStreamer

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
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "FreedomIntelligence/HuatuoGPT-o1-7B",
    max_seq_length = 2048, # increase for longer reasoning traces
    load_in_4bit = True,
    fast_inference = True,
    max_lora_rank = 32, # Larger rank = smarter, but slower
    gpu_memory_utilization = 0.6, # Reduce if out of memory
    )

FastLanguageModel.for_inference(model)
input_text = "How to stop a cough?"
messages = [{"role": "user", "content": input_text}]

inputs = tokenizer(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device))

text_streamer = TextStreamer(tokenizer)
outputs = model.generate(input_ids = inputs, streamer = text_streamer, max_new_tokens = 2048, use_cache = True)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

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