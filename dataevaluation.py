import pandas as pd
import re
mode = 1
extra = False
if mode == 0:
    PE = pd.read_csv("LLMvsPE(PE)_penumonia.csv") # [Time(s),SkinTemperature(degC),RespirationRate(1/min),HeartRate(1/min),OxygenSaturation,MeanArterialPressure(mmHg), events]
elif mode == 1:
    PE = pd.read_csv("LLMvsPE(PE)_sepsis.csv")
elif mode == 2:
    if extra:
        PE = pd.read_csv("LLMvsPE(PE)_haemorrhage_int.csv")
    else:
        PE = pd.read_csv("LLMvsPE(PE)_haemorrhage.csv")
elif mode == 3:
    if extra:
        PE = pd.read_csv("LLMvsPE(PE)_arrhythmia_int.csv")
    else:
        PE = pd.read_csv("LLMvsPE(PE)_arrhythmia.csv")
elif mode == 4:
    PE = pd.read_csv("LLMvsPE(PE)_tension_pneumothorax.csv")

if extra:
    id = mode+3
else:
    id = mode
LLM = pd.read_excel("LLMvsPE(LLM).xlsx", dtype=str)
combined = []
titles = ["index","SkinTemperature(degC) PE", "SkinTemperature(degC) LLM","RespirationRate(1/min) PE", "RespirationRate(1/min) LLM","HeartRate(1/min) PE","HeartRate(1/min) LLM","OxygenSaturation PE", "OxygenSaturation LLM","MeanArterialPressure(mmHg) PE", "MeanArterialPressure(mmHg) LLM","extra notes"]

def getstatedetail(reply):
    s = re.search(r'<state>\n +<index>(\d+)<\/index>\n +<time_elapsed_since_first_state unit="Minute">([\d.]+)<\/time_elapsed_since_first_state>\n +<demographics>\n +<age>(\d+)<\/age>\n +<gender range="Male\/Female">(\w+)<\/gender>\n +<ethnicity>([\S\s]+?)<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">([\S\s]+?)<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">([\S\s]+?)\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">([\S\s]+?)\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">([\S\s]*?)\n +<\/treatments>\n +<medical_tests description="list of medical tests conducted">([\S\s]*?)\n +<\/medical_tests>\n +<nursing_observations>\n +<core_temperature unit="degree Celsius">([\d.]+)<\/core_temperature>\n +<respiratory_rate unit="per minute">([\d.]+)<\/respiratory_rate>\n +<heart_rate unit="per minute">([\d.]+)<\/heart_rate>\n +<pain_score range="integers from 0 to 10" notice= "0 if unconscious">([\d.]+)<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">(alert|verbal_responsive|pain_responsive|unresponsive)<\/level_of_alertness>\n +<blood_oxygen_saturation unit="%">([\d.]+)<\/blood_oxygen_saturation>\n +<mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">([\d.]+)<\/mean_arterial_pressure>\n +<\/nursing_observations>\n<\/state>', reply)
    return s.groups() if s is not None else "state is not in correct format!"# tuple of (index, time, age, gender, ethnicity, diagnosis, symptoms, signs, treatments, tests, body_temperature,respiratory_rate,heart_rate,pain_score,level_of_alertness,blood_oxygen_saturation,mean_arterial_pressure )

for row in PE.itertuples(index=True, name=None): # 20 iterations over 10 minutes intervals
    index = row[0]
    details = getstatedetail(LLM.iat[id, index+1])
    temp = [""]*12
    temp[0] = index
    if details == "state is not in correct format!":
        print(details)
        print("index: "+str(index))
        temp[-1] = "LLM failed to produce state with correct format;"
        combined.append(temp)
        continue
    notice = ""
    if details[0] != index+1:
        notice += "LLM got the state index wrong;"
    if mode == 3 or mode == 4:
        if details[1] != str(index):
            notice += "LLM got the time elapsed wrong;"
    else:
        if details[1] != str(index*2):
            notice += "LLM got the time elapsed wrong;"
    if details[2] != "44" or details[3] != "Male" or details[4] != "European":
        notice += "LLM got the demographics wrong;"
    if extra == False:
        if details[8] != "" or details[9] != "":
            notice += "LLM added nonexistent treatments/tests;"
    else:
        if details[8] == "" or details[9] == "":
            notice += "LLM forgot about added treatments/tests;"
    temp[1] = row[2]
    temp[2] = details[10]
    temp[3] = row[3]
    temp[4] = details[11]
    temp[5] = row[4]
    temp[6] = details[12]
    temp[7] = row[5]
    temp[8] = details[15]
    temp[9] = row[6]
    temp[10] = details[16]
    temp[11] = notice
    print(temp)
    combined.append(temp)

results = pd.DataFrame(data=combined, columns=titles)
if mode == 0:
    results.to_excel("LLMvsPE_penumonia.xlsx",index=False, index_label=False)
elif mode == 1:
    results.to_excel("LLMvsPE_sepsis.xlsx",index=False, index_label=False)
elif mode == 2:
    if extra:
        results.to_excel("LLMvsPE_haemorrhage_int.xlsx", index=False, index_label=False)
    else:
        results.to_excel("LLMvsPE_haemorrhage.xlsx",index=False, index_label=False)
elif mode == 3:
    if extra:
        results.to_excel("LLMvsPE_arrhythmia_int.xlsx", index=False, index_label=False)
    else:
        results.to_excel("LLMvsPE_arrhythmia.xlsx",index=False, index_label=False)
elif mode == 4:
    results.to_excel("LLMvsPE_tension_pneumothorax.xlsx",index=False, index_label=False)