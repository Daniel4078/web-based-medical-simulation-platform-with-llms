import pandas as pd
import re

titles = ["index", "CoreTemperature(degC) PE", "CoreTemperature(degC) LLM", "RespirationRate(1/min) PE",
          "RespirationRate(1/min) LLM", "HeartRate(1/min) PE", "HeartRate(1/min) LLM", "OxygenSaturation PE",
          "OxygenSaturation LLM", "MeanArterialPressure(mmHg) PE", "MeanArterialPressure(mmHg) LLM", "extra notes"]

titles_hybird = ["index", "RAG", "Signs", "Symptoms", "Body Temperature(degC)", "RespirationRate(1/min)",
                 "HeartRate(1/min)", "AVPU scale", "Systolic arterial pressure(mmHg)",
                 "Diastolic arterial pressure (mmHg)", "extra notes"]


def vs(pe, llm, rp, mode, sp, extra):
    combined = []
    for row in pe.itertuples(index=True, name=None):  # 10 iterations over 1 or 2 minutes intervals
        index = row[0]
        details = getstatedetail(llm.iat[0, index + 1])
        temp = [""] * 12
        temp[0] = index
        if details == "state is not in correct format!":
            print(details)
            print("index: " + str(index))
            temp[-1] = "LLM failed to produce state with correct format;"
            combined.append(temp)
            continue
        notice = ""
        if mode != 0:
            if not sp and float(details[0]) != index:
                notice += "LLM got the time elapsed wrong;"
            elif sp:  # query happened on step 5 and 8
                if index <= 5 and float(details[0]) != index:
                    notice += "LLM got the time elapsed wrong;"
                elif 5 < index and index <= 8 and float(details[0]) != index - 1:
                    notice += "LLM got the time elapsed wrong;"
                elif 8 < index and float(details[0]) != index - 2:
                    notice += "LLM got the time elapsed wrong;"
        else:
            if not sp and float(details[0]) != index * 2:
                notice += "LLM got the time elapsed wrong;"
            elif sp:  # query happened on step 5 and 8
                if index <= 5 and float(details[0]) != index * 2:
                    notice += "LLM got the time elapsed wrong;"
                elif 5 < index and index <= 8 and float(details[0]) != (index - 1) * 2:
                    notice += "LLM got the time elapsed wrong;"
                elif 8 < index and float(details[0]) != (index - 2) * 2:
                    notice += "LLM got the time elapsed wrong;"
        if details[1] != "44" or details[2] != "Male" or details[3] != "European":
            notice += "LLM got the demographics wrong;"
        if extra:
            if details[7] == "" and index > 3:
                notice += "LLM forgot about added treatments;"
        elif sp:
            if mode == 1 and details[8] == "" and index > 5:
                notice += "LLM forgot about added tests;"
        else:
            if details[7] != "" or details[8] != "":
                notice += "LLM added nonexistent treatments/tests;"
        temp[1] = row[2]
        temp[2] = float(details[9])
        temp[3] = row[3]
        temp[4] = float(details[10])
        temp[5] = row[4]
        temp[6] = float(details[11])
        temp[7] = row[5]
        temp[8] = float(details[14])
        temp[9] = row[6]
        temp[10] = float(details[15])
        temp[11] = notice
        print(temp)
        combined.append(temp)
    results = pd.DataFrame(data=combined, columns=titles)
    results.to_excel(rp, index=False, index_label=False)
    print(rp)
    print("__________________")
    return None


def hybird(RAG, LLM, rp, mode, sp, extra):
    combined = []
    # extract the signs and symptoms for quality check, extract the nursing observation numbers for consistency check.
    # extract the RAG conclusion for correctness check.
    for i in range(10):
        temp = [""] * 11
        temp[0] = i
        temp[1] = RAG.iat[0, i]
        raw = LLM.iat[0, i]
        if sp and (i == 5 or i == 8):
            notice = "this step is responding to inspection/question; "
            ans = re.findall(r'<answer>([\S\s]+?)<\/answer>', raw)
            if len(ans) == 0:
                notice += "LLM fails to output the response in the correct format!"
            else:
                temp[2] = ans[-1]
        else:
            notice = "this step is for intervention; "
            if extra:
                if i == 3:
                    if mode == 0: # pressure to bleeding point
                        notice += "expecting Hemorrhage; "
                    elif mode == 1: # CPR
                        notice += "expecting ChestCompressionAutomated; "
                    else: # needle decompression
                        notice += "expecting NeedleDecompression; "
                elif i == 6:
                    if mode == 0: # Blood Transfusion
                        notice += "expecting SubstanceCompoundInfusion; "
                    elif mode == 1: # Inject Epinephrine
                        notice += "expecting SubstanceInfusion; "
                    else: # use mechanical ventilator
                        notice += "expecting MechanicalVentilatorPressureControl; "
            report = getreportdetail(raw)
            if report is None:
                notice += "LLM's per step report is not in correct format!"
            else:
                temp[2:-1] = report
        temp[-1] = notice
        print(temp)
        combined.append(temp)
    results = pd.DataFrame(data=combined, columns=titles_hybird)
    results.to_excel(rp, index=False, index_label=False)
    print(rp)
    print("__________________")
    return None


def getstatedetail(reply):
    s = re.search(
        r'<state>\n +<time_elapsed_since_simulation_starts unit="minute">([\d.]+)<\/time_elapsed_since_simulation_starts>\n +<demographics>\n +<age>(\d+)<\/age>\n +<gender range="Male\/Female">(\w+)<\/gender>\n +<ethnicity>([\S\s]+?)<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">([\S\s]+?)<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">([\S\s]+?)\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">([\S\s]+?)\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">([\S\s]*?)\n +<\/treatments>\n +<medical_tests description="list of medical tests conducted">([\S\s]*?)\n +<\/medical_tests>\n +<nursing_observations>\n +<core_temperature unit="degree Celsius">([\d.]+)<\/core_temperature>\n +<respiratory_rate unit="per minute">([\d.]+)<\/respiratory_rate>\n +<heart_rate unit="per minute">([\d.]+)<\/heart_rate>\n +<pain_score range="integer from 0 to 10"(?: notice= "0 if unconscious")?>([\d.]+)<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">([\S\s]*?)<\/level_of_alertness>\n +<blood_oxygen_saturation>([\d.]+)<\/blood_oxygen_saturation>\n +<mean_arterial_pressure unit="mmHg"(?: notice="0 if heart_rate is 0")?>([\d.]+)<\/mean_arterial_pressure>\n +<\/nursing_observations>\n *<\/state>',
        reply)
    return s.groups() if s is not None else "state is not in correct format!"  # tuple of (time, age, gender, ethnicity, diagnosis, symptoms, signs, treatments, tests, body_temperature,respiratory_rate,heart_rate,pain_score,level_of_alertness,blood_oxygen_saturation,mean_arterial_pressure )


def getreportdetail(reply):
    s = re.findall(
        r'<medical_symptoms description="abnormalities currently or were experienced by virtual patient">([\S\s]+?)<\/medical_symptoms>\n *<medical_signs description="observable indications of medical conditions on virtual patient">([\S\s]+?)<\/medical_signs>\n *<nursing_observations>\n +<body_temperature unit="degree Celsius">([\d.]+)<\/body_temperature>\n +<respiratory_rate unit="per minute">([\d.]+)<\/respiratory_rate>\n +<heart_rate unit="per minute">([\d.]+)<\/heart_rate>\n +<AVPU_scale range="one of Alert\/Verbal\/Pain\/Unresponsive">([\w ]+)<\/AVPU_scale>\n +<systolic_arterial_pressure unit="mmHg">([\d.]+)<\/systolic_arterial_pressure>\n +<diastolic_arterial_pressure unit="mmHg">([\d.]+)<\/diastolic_arterial_pressure>\n *<\/nursing_observations>',
        reply)
    if len(s) != 0:
        out = list(s[-1])
        out[2]= float(out[2])
        out[3]= float(out[3])
        out[4]= float(out[4])
        out[6]= float(out[6])
        out[7]= float(out[7])
        return out
    return None


for mode in [0, 1, 2]:# 0, 1, 2
    for extra, sp in [(False, False), (True, False), (False, True)]: # (False, False), (True, False), 
        for hybrid in [False, True]:
            if hybrid:
                result_path = "Hybrid_results/Hybrid"
                path_rag = "Hybrid_results/Hybrid_RAG"
                path_llm = "Hybrid_results/Hybrid_LLM"
                if mode == 0:
                    path_rag += "_haemorrhage"
                    path_llm += "_haemorrhage"
                    result_path += "_haemorrhage"
                elif mode == 1:
                    path_rag += "_arrhythmia"
                    path_llm += "_arrhythmia"
                    result_path += "_arrhythmia"
                elif mode == 2:
                    path_rag += "_pneumothorax"
                    path_llm += "_pneumothorax"
                    result_path += "_pneumothorax"
                if extra:
                    path_rag += "_int"
                    path_llm += "_int"
                    result_path += "_int"
                if sp:
                    path_rag += "_ins"
                    path_llm += "_ins"
                    result_path += "_ins"
                path_rag += ".xlsx"
                path_llm += ".xlsx"
                RAG_out = pd.read_excel(path_rag, dtype=str)
                LLM_out = pd.read_excel(path_llm, dtype=str)
            else:
                result_path = "LLMvsPE_results/LLMvsPE"
                target = "LLMvsPE_results/LLMvsPE(PE)"
                path = "LLMvsPE_results/LLMvsPE(LLM)"
                if mode == 0:
                    target += "_haemorrhage"
                    path += "_haemorrhage"
                    result_path += "_haemorrhage"
                elif mode == 1:
                    target += "_arrhythmia"
                    path += "_arrhythmia"
                    result_path += "_arrhythmia"
                elif mode == 2:
                    target += "_tension_pneumothorax"
                    path += "_tension_pneumothorax"
                    result_path += "_tension_pneumothorax"
                if extra:
                    target += "_int"
                    path += "_int"
                    result_path += "_int"
                if sp:
                    target += "_que"
                    path += "_que"
                    result_path += "_que"
                target += ".csv"
                path += ".xlsx"
                PE = pd.read_csv(target)
                LLM = pd.read_excel(path, dtype=str)
            result_path += ".xlsx"
            if hybrid:
                hybird(RAG_out, LLM_out, result_path, mode, sp, extra)
            else:
                vs(PE, LLM, result_path, mode, sp, extra)
