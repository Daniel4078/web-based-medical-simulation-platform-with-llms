from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
# import pandas as pd
# from datasets import load_dataset
# from trl import SFTTrainer, SFTConfig
# from vllm import SamplingParams
# from transformers import TextStreamer
# from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'

model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"  # this one think in multiple steps with formatted contents, it thinks very long for higher math accuracy, slow 400 sec for first response
# it repeats the context in its thinking part a lot, and its final response always formatted like answering a question as a side effect
filename = None
# model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkyworkGGUF"  # should be faster, but can not be runned with just transformer (killed due to unknown reason) or unsloth library (AttributeError: module 'transformers.models.bit.modeling_bit' has no attribute 'Linear')
# filename = "HuatuoSkywork-o1-Llama-3.1-8B.i1-Q4_K_M.gguf"  # for quantized gguf format
# model_id = "/vol/bitbucket/jw2824/individual/HuatuoGPT" # this one's response is much more free form, less controlable, 380 sec for first response

# medgemma wants system+user+assistent+user+... pattern
# model_id = "medgemma27GGUF"
# filename = "medgemma-27b-text-it-Q4_K_M.gguf"
# model_id = "medgemma4GGUF"
# filename = "medgemma-4b-it-Q4_K_M.gguf"

# prepare linking with pulse physiology engine
from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager
from pulse.cdm.scalars import ElectricPotentialUnit, FrequencyUnit, LengthUnit, MassUnit, MassPerVolumeUnit, \
                              PressureUnit, TemperatureUnit, TimeUnit, VolumeUnit, VolumePerTimeUnit

# Allocate a new C++ engine
pulse = PulseEngine()

# The data we want to get back from the engine
data_req_mgr = SEDataRequestManager([])
data_requests = [
    SEDataRequest.create_physiology_request("HeartRate", unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("RespirationRate",  unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("EndTidalCarbonDioxidePressure",  unit=PressureUnit.mmHg),
    SEDataRequest.create_gas_compartment_substance_request("Carina", "CarbonDioxide", "PartialPressure",  unit=PressureUnit.mmHg),
    SEDataRequest.create_substance_request("Oxygen", "AlveolarTransfer", VolumePerTimeUnit.mL_Per_s),
    SEDataRequest.create_substance_request("CarbonDioxide", "AlveolarTransfer", VolumePerTimeUnit.mL_Per_s),
]
data_req_mgr = SEDataRequestManager(data_requests)
data_req_mgr.set_results_filename("./test_results/UseCase1.csv")

# Load up a the engine state from a previously run engine
if not pulse.serialize_from_file("./data/states/Soldier@0s.pbb", data_req_mgr):
    print("Unable to load initial state file")
    
# Retrieve data from the C++ engine
results = pulse.pull_data()

# A convience method to print out the data returned from Pulse to the console
data_req_mgr.to_console(results)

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

input_text = "A 69 year old woman with a history of uncontrolled hypertension and anticoagulation for atrial fibrillation is having a haemorrhagic stroke of the left hemisphere that started at 10pm and with intraventricular extension and progressively raised intracranial pressure."
print("The virtual patient's context: " + input_text)
messages = [{"role": "system", "content": context}, {"role": "system", "content": input_text}]

# model = AutoModelForCausalLM.from_pretrained(model_id, gguf_file=filename, max_seq_length=3000, torch_dtype="auto", device_map="auto", local_files_only=True, cache_dir="/vol/bitbucket/jw2824/cache")
# tokenizer = AutoTokenizer.from_pretrained(model_id, gguf_file=filename, local_files_only=True, cache_dir="/vol/bitbucket/jw2824/cache")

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
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=3000)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply


# append extra messages to allow user interacting with the virtual patient
while True:
    query = input("Input interventions or questions (type EXIT to exit): ")
    print("_______________________________________________________________________________")
    if query == "EXIT":
        break
    messages.append({"role": "user", "content": query})
    start = time.time()
    reply = getreply(messages)
    print(reply)
    messages.append({"role": "assistant", "content": reply})
    print("_______________________________________________________________________________")
    print("time taken to generate last response (seconds): " + str(time.time() - start))

dist.destroy_process_group()
