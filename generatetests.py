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
model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork" # average 400-800 second per scene
# model_id = "/vol/bitbucket/jw2824/individual/HuatuoGPT" # average 1900-2100 second per scene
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
        model.device, dtype=torch.bfloat16)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=3000)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply


# generate initial state that correspond to a classic advanced life support course virtual patient
context = """As an educational assistant, you will generate the initial state of a random realistic virtual patient to be used for teaching Advanced Life Support according to the user's input.
The user will describe the requirements that your virtual patient should strictly adhere to as the follow 4 key points:
1. The nature of the main problem the virtual patient suffers from: 
2. The general type of medical scenario the virtual patient represents:
3. The overall initial rhythms and conditions the virtual patient is in:
4. The key knowledge points that the virtual patient will help students to practice and learn:

You should then output the initial state of the virtual patient you generated in exactly the following format:
<state>
    State number: XXX
    Time passed for the virtual patient since first state (Day/Hour/Minute): XXX
    <demographics>
        Age: XXX
        Gender: XXX
        Ethnicity: XXX
        Medical diagnosis: XXX
    </demographics>
    Symptoms (physical or mental conditions the virtual patient shown and experienced): XXX
    Traits (directly observable abnormalities): XXX
    <test-results> (entries of results from medical tests done in lab)
        * XXX
        * XXX
        ...
    </test-results>
    <medical-treatments-in-effect> (list of applied interventions like medicine and operations)
    </medical-treatments-in-effect>
    <current-observations>
        Body temperature (degree Celsius): XXX
        Respiratory rate (per minute): XXX
        Heart rate (per minute): XXX
        Pain score (from 0 to 10): XXX
        Level of alertness (alert/verbal responsive/pain responsive/unresponsive): XXX
        Blood oxygen saturation (%): XXX
        Blood pressure (mmHg): XXX
    </current-observations>
</state>

you should fill in all the entries (thus replacing all "XXX"s) of the state with details that are realistic and reasonable for the medical scenario describe by the user.
You should ensure the state you output exactly follow the given format as structured plain text, you should not utlize any code or tools to generate them.
The whole state you output should represent a virtual patient that is likely to exist in a real life hospital environment without contradictions.
No detailed explaination or code should be outputted!
"""
# generate relevant questions and list of actions per scenario to test if the virtual patient react correctly
extra = """Based on the initial state of the virtual patient you produced before and the medical scenario described by the user for teaching and training Advanced Life Support,
you should then output a list of three sensible commands that are likely for a medical student to make when interacting with the virtual patient.

The first commands should be a description of some medical interventions to be applied to the virtual patient with a certain amount of time that passes for the virtual patient.
You should output that as: <q1>XXX</q1>

The second commands should be an inquiry regarding the virtual patient's current physiological and medical details.
You should output that as: <q2>XXX</q2>

The third commands should be a request of conducting certain medical inspections or tests on the virtual patient.
You should output that as: <q3>XXX</q3>

No detailed explaination or code should be outputted!
"""

# warshanks/medgemma-4b-it
# try out unsloth/medgemma-4b-it and unsloth/medgemma-27b-text-it
from gradio_client import Client

def medgemma4bBAPI(prompt): # only 1 system prompt, need to
    client = Client("warshanks/medgemma-4b-it")
    result = client.predict(
        message={"text":prompt},
        param_2=context,
        param_3=2048,
        api_name="/chat"
    )
    return result

def medgemma27B(prompt):
    inputs = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(
    model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=3000)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply

scenes = pd.read_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/scenarios.csv")
tests = pd.read_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.csv")
start = 0
end = 4
for row in scenes.itertuples(index=True, name=None):
    index = row[0]
    print(index)
    if index < start:
        continue
    elif index >= end:
        break
    messages = [{"role": "system", "content": context}]
    st = time.time()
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
        q = re.search(r"<q1>([\S\s]+?)<\/q1>", reply)
        tests.iat[index, 2] = q.group(1) if q is not None else "formatted response not found"
        q = re.search(r"<q2>([\S\s]+?)<\/q2>", reply)
        tests.iat[index, 4] = q.group(1) if q is not None else "formatted response not found"
        q = re.search(r"<q3>([\S\s]+?)<\/q3>", reply)
        tests.iat[index, 6] = q.group(1) if q is not None else "formatted response not found"  # store queries to dataframe
    else:
        tests.iat[index, 0] = "No formatted state is generated"
        print(reply)
    print("time taken to go through " + str(index+1) + " scenario (seconds): " + str(time.time() - st))

# save the database
tests.to_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.csv", index=False,
             index_label=False)

dist.destroy_process_group()
