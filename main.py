import torch
import torch.distributed as dist
import os
import time
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
# import pandas as pd
# from trl import SFTTrainer, SFTConfig
# from vllm import SamplingParams
from unsloth import FastLanguageModel
# from transformers import TextStreamer

# from transformers import AutoModelForCausalLM, AutoTokenizer

# todo: try out quantized models for lower accuracy but much faster compute (full one takes > 20 mins to get one response)
model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork" # this one think in multiple steps with formatted contents, it thinks very long for higher math accuracy, slow
# it repeats the context in its thinking part a lot, and its final response always formatted like answering a question as a side effect

model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkyworkGGUF"
file_name = "HuatuoSkywork-o1-Llama-3.1-8B.i1-Q4_K_M.gguf" # for quantized gguf format
# model_id = "/vol/bitbucket/jw2824/individual/HuatuoGPT" # this one's response is much more free form, less controlable
# model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto",device_map="auto")
# tokenizer = AutoTokenizer.from_pretrained(model_id)

input_text = "A 69 year old woman with a history of uncontrolled hypertension and anticoagulation for atrial fibrillation is having a haemorrhagic stroke of the left hemisphere that started at 10pm and with intraventricular extension and progressively raised intracranial pressure."
print("The virtual patient's context: " + input_text)
context = """The user will first describe a virtual patient with some medical conditions. Then the user will describe interventions to be applied to the virtual patient.
As an assistant, after each time the user inputs an intervention, you will accurately predict and describe the virtual patient's medical conditions after applying that intervention.
You should focus on the virtual patient's most recent state, as each intervention is applied to the virtual patient after the previous one has been applied.
You should not make any assumptions about the virtual patient. You should not consider any other potential interventions being applied to the virtual patient.
Your responds should only contain concise predictions of the virtual patient's medical conditions, which should be numerically accurate.
"""
messages = [{"role": "system", "content": context}, {"role": "user", "content": input_text}]

# inputs = tokenizer(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(model.device)
# outputs = model.generate(**inputs, max_new_tokens=1024)
# print(tokenizer.decode(outputs[0], skip_special_tokens=True))

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=3000,  # increase for longer reasoning traces
    load_in_4bit=True,
    fast_inference=True,
    max_lora_rank=32,  # Larger rank = smarter, but slower
    gpu_memory_utilization=0.6,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="/vol/bitbucket/jw2824/cache",
    gguf_file=filename
)

# fine tuning code
# model = FastLanguageModel.get_peft_model(
#     model,
#     r = lora_rank, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
#     target_modules = [
#         "q_proj", "k_proj", "v_proj", "o_proj",
#         "gate_proj", "up_proj", "down_proj",
#     ], # Remove QKVO if out of memory
#     lora_alpha = lora_rank,
#     use_gradient_checkpointing = "unsloth", # Enable long context finetuning
#     random_state = 3407,
# )

FastLanguageModel.for_inference(model)

# maybe customize chat template in Jinja templating language
# template = tokenizer.chat_template
# print(template)
# test = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
# print(test)
def getreply(messages):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=3000)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply
# append extra messages to allow user interacting with the virtual patient
print("_______________________________________________________________________________")
while True:
    start = time.time()
    reply = getreply(messages)
    print(reply)
    messages.append({"role": "assistant", "content": reply}) # need to test actual content of this
    print("_______________________________________________________________________________")
    print("time taken to generate last response (seconds): " + str(time.time()-start))
    intervention = input("Input the next intervention to be applied (type EXIT to exit): ")
    print("_______________________________________________________________________________")
    if intervention == "EXIT":
        break
    messages.append({"role": "user", "content": "The next intervention to be applied is: "+intervention})
# print(tokenizer.decode(outputs[0], skip_special_tokens=True))
dist.destroy_process_group()
