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

model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"  # average 400-800 second per scene
# model_id = "/vol/bitbucket/jw2824/individual/HuatuoGPT" # average 1900-2100 second per scene
filename = None

# try out unsloth/medgemma-27b-text-it
# medgemma wants system+user+assistent+user+... pattern
# gguf is only for inference through llama.cpp, not in code or for further finetuning
# the medgemma 8B uses and image+text input that seems to not be supported
# model_id = "/vol/bitbucket/jw2824/individual/Medgamma27" # even after quantization is too large for current GPU RAM

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=2048,  # increase for longer reasoning traces
    # load_in_4bit=True,
    fast_inference=True,
    # max_lora_rank=32,  # Larger rank = smarter, but slower
    # gpu_memory_utilization=0.6,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="/vol/bitbucket/jw2824/cache",
    gguf_file=filename
)
FastLanguageModel.for_inference(model)

from gradio_client import Client


def medgemma4bBAPI(prompt):  # only 1 system prompt, may be not suitable
    client = Client("warshanks/medgemma-4b-it")
    result = client.predict(
        message={"text": prompt},
        param_2=context,
        param_3=2048,
        api_name="/chat"
    )
    return result


def getreply(messages):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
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

You should then output the initial state of the virtual patient you generated in exactly the following XML structure:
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
    </treatments>
    <medical_test_results description="results of medical tests conducted">
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">XX</body_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10" notice= "0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <blood_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</blood_pressure>
    </nursing_observations>
</state>

you should fill in all entries (replacing all "XXX"s, except the treatments section) of the state with details that are realistic and reasonable for the medical scenario describe by the user.
You should ensure the state you output exactly follow the given format as plain text, you should not utilize any code or tools to generate them.
The medical_signs and the symptoms part of the state should be describing the recent situation of the virtual patient and should not contradict with each other.
The whole state you output should represent a realistic living virtual patient, without any contradicting details including the medical diagnosis.
No detailed explanation or code should be outputted!
"""
# generate relevant questions and list of actions per scenario to test if the virtual patient react correctly
extra = """Based on the initial state of the virtual patient you produced before and the medical scenario described by the user for teaching and training Advanced Life Support,
you should then output commands likely to be made by a professional medical student (who do not know the medical diagnosis of the virtual patient beforehand) to the virtual patient.
The commands you generate should reflect the key knowledge points of this medical scenario given before.

The first and second commands should be questions regarding the virtual patient's current physiological state, focusing on details that may help decide correct interventions.
The questions should not ask for informations included in the "nursing observations" part of the state!
The questions should not ask about the virtual patient's body temperature, respiratory rate, heart rate, pain score, blood oxygen saturation, blood pressure in the commands!
You should output the commands as: <q1>XXX</q1> <q2>XXX</q2>

The third and forth commands should each describe one medical intervention to be applied to the virtual patient, which can be effective or not.
The commands also need to include the amount of time used to apply its corrisponding medical intervention.
You should output the commands as: <q3>XXX</q3> <q4>XXX</q4>

The fifth and sixth commands should be about conducting medical inspections or tests on the virtual patient, to reveal new details relavent to the given medical conditions.
The requested inspections must not be for information already present in the given state of the virtual patient.
You should output the commands as: <q5>XXX</q5> <q6>XXX</q6>

The commands you generate should be concise and not repetitive.
The commands you generate do not need to include the reasoning of why they are asked.
Your output should not include any explanation or code!
"""

scenes = pd.read_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/scenarios.csv")
# tests = pd.read_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/testsmedgemma.csv")
tests = pd.read_excel("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.xlsx",
                      dtype=str)
start = 0  # [0-5) done
end = 5  # 15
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
        for count in range(1, 4):
            q = re.search(r"<q" + str(count * 2 - 1) + r">([\S\s]+?)<\/q" + str(count * 2 - 1) + r">", reply)
            tests.iat[index, count * 2] = q.group(1) if q is not None else "formatted response not found"
        for count in range(1, 4):
            q = re.search(r"<q" + str(count * 2) + r">([\S\s]+?)<\/q" + str(count * 2) + r">", reply)
            tests.iat[index, (count + 3) * 2] = q.group(1) if q is not None else "formatted response not found"
    else:
        tests.iat[index, 0] = "No formatted state is generated"
        print(reply)
    print("time taken to go through " + str(index + 1) + " scenario (seconds): " + str(time.time() - st))

# save the database
tests.to_excel("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.xlsx",
               index=False, index_label=False)
# tests.to_csv("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/tests.csv", index=False, index_label=False)

dist.destroy_process_group()
