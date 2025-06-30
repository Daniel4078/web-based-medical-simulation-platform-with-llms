from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
import re
import pandas as pd
from transformers.utils import logging

# logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"
filename = None

# try out unsloth/medgemma-27b-text-it
# medgemma wants system+user+assistent+user+... pattern
# gguf is only for inference through llama.cpp, not in code or for further finetuning
# the medgemma 8B uses and image+text input that seems to not be supported
# model_id = "/vol/bitbucket/jw2824/individual/Medgamma27" # even after quantization is too large for current GPU RAM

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

def getnewstate(reply):
    print("___________________________________________________________________")
    print(reply)
    s = re.search(r"<state>[\S\s]+?<\/state>", reply)
    return s.group() if s is not None else "no new state"


interpreter = """As an assistant, you will try to interpret the user's input in the context of interacting with a virtual patient.
The system will first provide the current and available previous physiology states of the virtual patient with each state described in the format below:
<state>
    <index>XX</index>
    <time_elapsed_since_first_state format="Day/Hour/Minute">XX/XX/XX</time_elapsed_since_first_state>
    <demographics>
        <age>XX</age>
        <gender>XX</gender>
        <ethnicity>XX</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">XX</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>XX</entry>
        ...
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>XX</entry>
        ...
    </medical_signs>
    <treatments description="list of applied medical interventions">
        <entry>XX</entry>
        ...
    </treatments>
    <medical_test_results description="results of medical tests conducted">
        <entry>XX</entry>
        ...
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">XX</body_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <blood_pressure unit="mmHg">XX</blood_pressure>
    </nursing_observations>
</state>

The user's input should be in only one of the following categories:
1. Description of some medical interventions to be applied to the virtual patient with a certain amount of time that passes for the virtual patient. 
2. General simple questions regarding the medical conditions of the virtual patient, or requests of conducting certain medical inspections / tests on the virtual patient.

You should determine what category the user's input belongs to and whether it is sensible or applicable in the context of interacting with the given virtual patient.
On one hand, if the user's input is not sensible or applicable to the current virtual patient due to potential spelling mistakes or misunderstandings; 
or contain requests for complex analysis of the virtual patient's future states, then you should suggest a plausible alternative that make more sense in the following format:
<suggestion>XXX</suggestion>

On the other hand, if the user's input is sensible or applicable, then you should output "<1>" if it is in the first category, and "<2>" if it is in the second category.

There should be no code,no discursive text, or too much explaination in your response!
You should not answer the user's prompt and you should focus on deciding the category of that prompt.
You should only suggeste an alternative when that prompt does not make sense and no category can be assigned!
"""

stepper = """As an educational and professional assistant, you will simulate how a low fidelity virtual patient's medical conditions change over time after applying certain medical interventions.

The system will first provide the current physiology states of the virtual patient with each state described in the format below:
<state>
    <index>XX</index>
    <time_elapsed_since_first_state format="Day/Hour/Minute">XX/XX/XX</time_elapsed_since_first_state>
    <demographics>
        <age>XX</age>
        <gender>XX</gender>
        <ethnicity>XX</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">XX</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>XX</entry>
        ...
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>XX</entry>
        ...
    </medical_signs>
    <treatments description="list of medical interventions applied">
        <entry>XX</entry>
        ...
    </treatments>
    <medical_test_results description="results of medical tests conducted">
        <entry>XX</entry>
        ...
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">XX</body_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <blood_pressure unit="mmHg">XX</blood_pressure>
    </nursing_observations>
</state>

Then the user will describe some medical interventions to be applied to the virtual patient and a certain amount of time that passes for the virtual patient until their next state.

With these information, you should predict how the virtual patient's physiological state changes with the interventions applied after the given time passed,
And output the new state of the virtual patient with all relevent entries updated, using exactly the same format as the given initial state.

You only need to provide rough estimates for the numerical results, like the nursing observations and lab test results.
You should not consider any other potential interventions being applied to the virtual patient than the ones given by the user.

Finally, You need to output the latest nursing observations of the virtual patient according to the updated state, precisely in the following format:
<nursing_observations>
    <body_temperature unit="degree Celsius">XX</body_temperature>
    <respiratory_rate unit="per minute">XX</respiratory_rate>
    <heart_rate unit="per minute">XX</heart_rate>
    <pain_score range="0 to 10">XX</pain_score>
    <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
    <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
    <blood_pressure unit="mmHg">XX</blood_pressure>
</nursing_observations>

Your responses should not contain any code or explanatory text!
Your responses should not contain any deep step by step analysis!
Your should not repeat the virtual patient's previous states in your response!
"""

responder = """As an educational and professional assistant, you will respond to the user's queries about a virtual patient according to its current state. 

The system will first provide the current and available previous physiology states of the virtual patient with each state described in the format below:
<state>
    <index>XX</index>
    <time_elapsed_since_first_state format="Day/Hour/Minute">XX/XX/XX</time_elapsed_since_first_state>
    <demographics>
        <age>XX</age>
        <gender>XX</gender>
        <ethnicity>XX</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">XX</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>XX</entry>
        ...
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>XX</entry>
        ...
    </medical_signs>
    <treatments description="list of applied medical interventions">
        <entry>XX</entry>
        ...
    </treatments>
    <medical_test_results description="results of medical tests conducted">
        <entry>XX</entry>
        ...
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">XX</body_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <blood_pressure unit="mmHg">XX</blood_pressure>
    </nursing_observations>
</state>

The user will then ask questions about the virtual patient, or request conducting some medical inspections / tests on the virtual patient.

You should concisely answer the questions or simulate random plausible results for the requested tests, based on the given current state of the virtual patient.
You only need to provide rough estimates for simulatednumerical results, like the nursing observations and lab test results.
In addition, you should add any new medical test results produced by the user's requests to the "medical_test_results" part of the current state and output it, using the same format as the given states.

Your responses should not contain any code or explanatory text!
Your responses should not contain deep step by step analysis!
Your should not repeat the virtual patient's previous states in your response!
"""

# produce a dataset of finetune data, can find medical records or exisiting virtual patient profiles as starting point

# data = [("inistate", "allstates", "query1", "answer1", "query2", "answer2", ...), ("inistate", "allstates", "query1", "answer1", "query2", "answer2", ...]), ...]
# table = pd.DataFrame(data)
# need to update data file to use the structure representation of virtual patient's state.
# take about 400 seconds per scenario on average, with 71 scenarios, that takes like 24 hours, need to do in chunks
# data = pd.read_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.csv")
data = pd.read_excel("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests_(1).xlsx", dtype=str)
start = 5 # [0~5) done
end = 10 # 15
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
        messages = [{"role": "system", "content": interpreter}, {"role": "system", "content": state[-1]},
                    {"role": "user", "content": row[i * 2 + 3]}]
        reply = getreply(messages)  # first interpret
        data.iat[index, i * 2 + 3] = reply  # store reply back to dataframe
        if re.search(r"<suggestion>[\S\s]+?<\/suggestion>", reply) is not None:
            continue # interpreter think input is not sensible
        elif re.search(r"1", reply) is not None:
            messages = [{"role": "system", "content": stepper}, {"role": "system", "content": state[-1]},
                        {"role": "user", "content": row[i * 2 + 3]}]
            nreply = getreply(messages)  # update virtual patient
            ns = getnewstate(nreply)
            if ns != "no new state":
                state.append(ns)
            data.iat[index, i * 2 + 3] = nreply # store reply to dataframe
        elif re.search(r"2", reply) is not None:
            messages = [{"role": "system", "content": responder}, {"role": "system", "content": state[-1]},
                        {"role": "user", "content": row[i * 2 + 3]}]
            nreply = getreply(messages)  # process query
            ns = getnewstate(nreply)
            if ns != "no new state":
                state.append(ns)
            data.iat[index, i * 2 + 3] = nreply  # store reply to dataframe
        else:
            continue # interpreter somehow does not give any conclusion
    data.iat[index, 1] = "\n".join(state)  # store states to dataframe
    print("time taken to go through " + str(index+1) + " scenario (seconds): " + str(time.time() - t))

# save the database
data.to_excel("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests_(1).xlsx", index=False, index_label=False)
# data.to_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.csv", index=False, index_label=False)
dist.destroy_process_group()
