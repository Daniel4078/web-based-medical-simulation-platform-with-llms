from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
from transformers.utils import logging

logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
model_id = "/vol/bitbucket/jw2824/individual/HuatuoGPT"  # this one's response is much more free form, less controlable, 380 sec for first response
filename = None
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=2048,  # increase for longer reasoning traces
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


# generate initial state that correspond to a classic advanced life support course virtual patient
context = """As an educational assistant, you will design the initial state of a random realistic virtual patient to be used for teaching Advanced Life Support according to the user's input.
The user will describe the following requirements that your virtual patient should strictly adhere to: 
1. The nature of the main problem the virtual patient suffers from.
2. The general type of medical scenario the virtual patient represents.
3. The overall initial rhythms and conditions the virtual patient is in.
4. The key knowledge points that the virtual patient will help students to practice and learn.

You should describe the initial state of the virtual patient you generated in the following format:
<state>
    State number:
    Time passed for the virtual patient since first state (Day/Hour/Minute):
    <fixed detail>
        Age:
        Gender:
        Ethnicity:
        Medical diagnosis:
    </fixed-detail>
    Symptoms: (physical or mental conditions the virtual patient shown and experienced)
    Signs: (directly observable abnormal traits)
    <test-results> (entries of results from medical tests done in lab)
        * XXX 
        * XXX 
        ...
    </test-results>
    <medical-treatments-in-effect> (list of applied interventions like medicine and operations)
        * XXX 
        * XXX 
        ...
    </medical-treatments-in-effect>
    <current-observations>
        Body temperature (degree Celsius):
        Respiratory rate (per minute):
        Heart rate (per minute):
        Pain score (0~10):
        Level of alertness (alert/verbal responsive/pain responsive/unresponsive):
        Blood oxygen saturation (%):
        Blood pressure (mmHg):
    </current-observations>
</state>

While you should ensure the virtual patient correctly represent the medical scenario describe by the user and possess the  
"""
# generate relevant questions and list of actions per scenario to test if the virtual patient react correctly
extra = """
Based on the information 
"""
scenes = pd.read_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/scenarios.csv")
datafile = "/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.csv"
for row in data.itertuples(index=True, name=None):
    index = row[0]
    messages = [{"role": "system", "content": context}]
    start = time.time()
    l = len(row) - 2
    for i in range(l // 2):
        messages.append({"role": "user", "content": row[i * 2 + 2]})
        reply = getreply(messages)
        messages.append({"role": "assistant", "content": reply})
        data.iat[index, i * 2 + 2] = reply  # store reply back to dataframe
    print("time taken to go through " + str(index) + " scenario (seconds): " + str(time.time() - start))

# save the database
data.to_csv(datafile, index=False, index_label=False)

dist.destroy_process_group()
