from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
import pandas as pd
from transformers.utils import logging

logging.set_verbosity_error() # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"
filename = None
datafile = "/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/data.csv"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=1024,  # increase for longer reasoning traces
    load_in_4bit=True,
    fast_inference=True,
    # max_lora_rank=32,  # Larger rank = smarter, but slower
    # gpu_memory_utilization=0.6,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="/vol/bitbucket/jw2824/cache",
    gguf_file=filename
)
FastLanguageModel.for_inference(model)
def getreply(messages):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=3000)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply

context = """As an educational and professional assistant, you will simulate how a virtual patient's medical conditions change over time according to the user's inputs. The system will first describe the initial state of the virtual patient.

After the prompts from the system, the user may describe medical interventions to be applied to the virtual patient.
In this case, you should first use chain of thoughts to predict the changes on virtual patient's health status after applying the given interventions, and output the new physiology state of the virtual patient for future reference.
Then in your final response, you should describe the latest nursing observations of the virtual patient to the user in the following format:
--
Body temperature (degree Celsius):
Respirating rate (per minute):
Heart rate (per minute):
Pain score (0~10):
Level of alertness (alert/verbal responsive/pain responsive/unresponsive):
Blood oxygen saturation (%):
Blood pressure (mmHg):
--

The user may also ask questions about the virtual patient or request conducting medical inspections on the virtual patient. 
In this case, you should accurately and concisely answer the question or describe the results of the given inspections, according to the latest state of the virtual patient.

You should not make any assumptions about the virtual patient, and you only need to provide rough estimates for the virtual patient's nursing observations and medical inspection results.
You do not need to consider the case of applying any other potential interventions to the virtual patient than the one given by the user.
Your final responses should not contain additional discursive or explanatory text.
"""

# produce a dataset of finetune data, can find medical records or exisiting virtual patient profiles as starting point

# data = [("condition1", "query1", "answer1", "query2", "answer2", ...), ("condition2", "query1", "answer1", "query2", "answer2", ..].), ...]
# table = pd.DataFrame(data)

data = pd.read_csv(datafile)
for row in data.itertuples(index=True, name=None):
    index = row[0]
    messages = [{"role": "system", "content": context}, {"role": "system", "content": row[1]}]
    start = time.time()
    l = len(row)-2
    for i in range(l//2):
        messages.append({"role": "user", "content": row[i*2+2]})
        reply = getreply(messages)
        messages.append({"role": "assistant", "content": reply})
        data.iat[index, i*2+2] = reply # store reply back to dataframe
    print("time taken to go through " + str(index) + " scenario (seconds): " + str(time.time() - start))

# save the database
data.to_csv(datafile, index=False, index_label=False)
dist.destroy_process_group()
