from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
import re
import pandas as pd
from transformers.utils import logging

logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
# model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"
model_id = "/vol/bitbucket/jw2824/individual/HuatuoGPT"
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
context = """As an educational assistant, you will generate the initial state of a realistic virtual patient to be used for teaching Advanced Life Support according to the user's input.
The user will describe the requirements that your virtual patient should strictly adhere to in the format below:
1. The nature of the main problem the virtual patient suffers from: 
2. The general type of medical scenario the virtual patient represents:
3. The overall initial rhythms and conditions the virtual patient is in:
4. The key knowledge points that the virtual patient will help students to practice and learn:

You should then output the initial state of the virtual patient you generated (directly as plain formatted text, not using any code or tools) in the following format:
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

While you should ensure the virtual patient correctly represent the medical scenario describe by the user, 
you should fill in other entries (except "<medical-treatments-in-effect>" and "<test-results>" part, you should leave them empty) in the state unspecified by the requirements with realistic details,
so the whole state represent a virtual patient that is likely to exist in a real life hospital environment without contradictions.
"""
# generate relevant questions and list of actions per scenario to test if the virtual patient react correctly
extra = """Based on the initial state of the virtual patient you produced before and the medical scenario described by the user for teaching and training Advanced Life Support,
you should then output a list of three sensible prompts that are likely for a medical student to make when interacting with the virtual patient.

Each prompt you produce should be in one of the following categories:
1. A description of some medical interventions to be applied to the virtual patient with a certain amount of time that passes for the virtual patient. 
2. A general question regarding the virtual patient's current physiological and medical details.
3. A request of conducting certain medical inspections or tests on the virtual patient.

You should output the three prompts in the following format:
<prompt1>XXX</prompt1>
<prompt2>XXX</prompt2>
<prompt3>XXX</prompt3>
"""
scenes = pd.read_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/scenarios.csv")
tests = pd.read_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.csv")
start = 0
end = 4
for row in scenes.itertuples(index=True, name=None):
    index = row[0]
    if index < start:
        continue
    elif index >= end:
        break
    messages = [{"role": "system", "content": context}]
    start = time.time()
    p = ("1. The nature of the main problem the virtual patient suffers from: " + row[1] +
         "\n2. The general type of medical scenario the virtual patient represents:" + row[2] +
         "\n3. The overall initial rhythms and conditions the virtual patient is in:" + row[3] +
         "\n4. The key knowledge points that the virtual patient will help students to practice and learn:" + row[4])
    messages.append({"role": "user", "content": p})
    reply = getreply(messages)
    messages.append({"role": "assistant", "content": reply})
    messages.append({"role": "system", "content": extra})
    s = re.search(r"<state>[\S\s]+?<\/state>", reply)
    if s is not None:
        tests.iat[index, 0] = s.group()  # store state to dataframe
        reply = getreply(messages)
        print(reply)
        q = re.search(r"<prompt1>([\S\s]+?)<\/prompt1>", reply)
        tests.iat[index, 2] = q.group(1) if q is not None else "formatted response not found"
        q = re.search(r"<prompt2>([\S\s]+?)<\/prompt2>", reply)
        tests.iat[index, 4] = q.group(1) if q is not None else "formatted response not found"
        q = re.search(r"<prompt3>([\S\s]+?)<\/prompt3>", reply)
        tests.iat[index, 6] = q.group(1) if q is not None else "formatted response not found"  # store queries to dataframe
    else:
        tests.iat[index, 0] = "No formatted state is generated"
        print(reply)
    print("time taken to go through " + str(index+1) + " scenario (seconds): " + str(time.time() - start))

# save the database
tests.to_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.csv", index=False,
             index_label=False)

dist.destroy_process_group()
