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
model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"
filename = None
datafile = "/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.csv"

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

def getnewstate(reply):
    s = re.search(r"(<new-state>\n)(<state>[\S\s]+?<\/state>)", reply)
    return s.group(2)


interpreter = """As an assistant, you will try to interpret the user's input in the context of interacting with a virtual patient.
The system will first provide the current and available previous physiology states of the virtual patient with each state described in the format below:
<state>
    State number:
    Time passed for the virtual patient since first state (Day/Hour/Minute):
    <demographics>
        Age:
        Gender:
        Ethnicity:
        Medical diagnosis:
    </demographics>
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

The user's input should be in only one of the following categories:
1. Description of some medical interventions to be applied to the virtual patient with a certain amount of time that passes for the virtual patient. 
2. General questions regarding the virtual patient, or requests of conducting certain medical inspections / tests on the virtual patient.

You should determine what category the user's input belongs to and whether it is sensible or applicable in the context of interacting with the given virtual patient.
On one hand, if the user's input is not really sensible or applicable due to potential spelling mistakes or misunderstandings, then you should suggest a plausible alternative that make more sense in the following format:
<suggestion>XXX</suggestion>

On the other hand, if the user's input is sensible or applicable, then you should output "<1>" if it is in the first category or "<2>" if it is in the second category.
"""

stepper = """As an educational and professional assistant, you will simulate how a virtual patient's medical conditions change over time after applying certain medical interventions.

The system will first provide the current and available previous physiology states of the virtual patient with each state described in the format below:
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
    Signs (directly observable abnormal traits): XXX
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
        Body temperature (degree Celsius): XXX
        Respiratory rate (per minute): XXX
        Heart rate (per minute): XXX
        Pain score (0~10): XXX
        Level of alertness (alert/verbal responsive/pain responsive/unresponsive): XXX
        Blood oxygen saturation (%): XXX
        Blood pressure (mmHg): XXX
    </current-observations>
</state>

After that, the user will describe some medical interventions to be applied to the virtual patient and a certain amount of time that passes for the virtual patient.

With these information, you should first predict the effects of interventions on the virtual patient after the given time passed, 
then generate the new physiology state of the virtual patient with all influenced entries updated, before output it in the exact same format as given before after a "<new-state>" tag.
For example:
<new-state>
<state>
    XXX (updated state contents)
</state>

You should not change the "demographics" part of the state when updating the state of the virtual patient.
You should not make any assumptions about the virtual patient, and you only need to provide rough estimates for the numerical results, like the nursing observations and lab test results.
You should not consider any other potential interventions being applied to the virtual patient than the ones given by the user.
Your responses should not contain discursive or explanatory text.

Finally, You should also output the latest nursing observations of the updated virtual patient in the following format:
<nursing-observations>
    Time passed for the virtual patient since first state (Day/Hour/Minute): XXX
    Body temperature (degree Celsius): XXX
    Respiratory rate (per minute): XXX
    Heart rate (per minute): XXX
    Pain score (0~10): XXX
    Level of alertness (alert/verbal responsive/pain responsive/unresponsive): XXX
    Blood oxygen saturation (%): XXX
    Blood pressure (mmHg): XXX
</nursing-observations>
"""

responder = """As an educational and professional assistant, you will respond to the user's queries about a virtual patient according to its current state. 

The system will first provide the current and available previous physiology states of the virtual patient with each state described in the format below:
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
    Signs (directly observable abnormal traits): XXX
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
        Body temperature (degree Celsius): XXX
        Respiratory rate (per minute): XXX
        Heart rate (per minute): XXX
        Pain score (0~10): XXX
        Level of alertness (alert/verbal responsive/pain responsive/unresponsive): XXX
        Blood oxygen saturation (%): XXX
        Blood pressure (mmHg): XXX
    </current-observations>
</state>

The user will then ask questions about the virtual patient, or request conducting some medical inspections / tests on the virtual patient.

You should accurately and concisely deduce and answer the questions based on the given current state of the virtual patient, 
or simulate the most plausible and realistic results that the requested tests would produce according to the medical diagnosis and all other information provided in the state.

Finally, for your newly simulated medical test results or deduced medical observation results, if they help accurately describe the virtual patient but are not included in its current state,
you should append them to the "Symptoms", "Signs", and "<test-results>" part of the current state and then output the updated state in the exact same format as given before after a "<new-state>" tag.
For example:
<new-state>
<state>
    XXX(updated state contents)
</state>

You should not change the "demographics", "State number:", and "Time passed for the virtual patient since first state (Day/Hour/Minute)" part when updating the current state of the virtual patient.
You should not make any assumptions about the virtual patient, and you only need to provide rough estimates for the numerical results, like the nursing observations and lab test results.
Your responses should not contain extra discursive or explanatory text.
"""

# produce a dataset of finetune data, can find medical records or exisiting virtual patient profiles as starting point

# data = [("inistate", "allstates", "query1", "answer1", "query2", "answer2", ...), ("inistate", "allstates", "query1", "answer1", "query2", "answer2", ...]), ...]
# table = pd.DataFrame(data)
# need to update data file to use the structure representation of virtual patient's state.
# take about 400 seconds per scenario on average, with 71 scenarios, that takes like 24 hours, need to do in chunks

data = pd.read_csv(datafile)
start = 0
end = 4
for row in data.itertuples(index=True, name=None):
    index = row[0]
    if index < start:
        continue
    elif index >= end:
        break
    t = time.time()
    l = len(row) - 3
    state = [row[1]]
    for i in range(l // 2):
        messages = [{"role": "system", "content": interpreter}, {"role": "system", "content": "\n".join(state)},
                    {"role": "user", "content": row[i * 2 + 3]}]
        reply = getreply(messages)  # first interpret
        data.iat[index, i * 2 + 3] = reply  # store reply back to dataframe
        if re.search(r"<suggestion>[\S\s]+?<\/suggestion>", reply) is not None:
            continue # interpreter think input is not sensible
        elif re.search(r"<1>", reply) is not None:
            messages = [{"role": "system", "content": stepper}, {"role": "system", "content": "\n".join(state)},
                        {"role": "user", "content": row[i * 2 + 3]}]
            nreply = getreply(messages)  # update virtual patient
            state.append(getnewstate(nreply))
        elif re.search(r"<2>", reply) is not None:
            messages = [{"role": "system", "content": responder}, {"role": "system", "content": "\n".join(state)},
                        {"role": "user", "content": row[i * 2 + 3]}]
            nreply = getreply(messages)  # process query
            state.append(getnewstate(nreply))
        else:
            continue # interpreter somehow does not give any conclusion
    data.iat[index, 1] = "\n".join(state)  # store reply back to dataframe
    print("time taken to go through " + str(index+1) + " scenario (seconds): " + str(time.time() - start))

# save the database
data.to_csv(datafile, index=False, index_label=False)
dist.destroy_process_group()
