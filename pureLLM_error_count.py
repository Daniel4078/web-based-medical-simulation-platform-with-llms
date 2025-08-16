import pandas as pd

final = []
titles = ["scenario", "step", "CoreTemperature error", "CoreTemperature trend", "RespirationRate error",
          "RespirationRate trend", "HeartRate error", "HeartRate trend", "OxygenSaturation error",
          "OxygenSaturation trend", "MeanArterialPressure error", "MeanArterialPressure trend"]
for mode in [0, 1, 2]:
    for extra, sp in [(False, False), (True, False), (False, True)]:
        path = "LLMvsPE_results/LLMvsPE"
        if mode == 0:
            path += "_haemorrhage"
            current = "Haemorrhage"
        elif mode == 1:
            path += "_arrhythmia"
            current = "Coarse Ventricular Fibrillation"
        elif mode == 2:
            path += "_tension_pneumothorax"
            current = "Closed Left Tension Pneumothorax"
        if extra:
            path += "_int"
            current += " with interventions"
        if sp:
            path += "_que"
            current += "with queries"
        path += ".xlsx"
        data = pd.read_excel(path)
        index = 1
        while index <= 10:
            temp = []
            temp.append(current)
            temp.append("step {} to {}".format(index - 1, index))
            for loc in range(5):
                LLM_change = data.iat[index, 2 + loc * 2] - data.iat[index - 1, 2 + loc * 2]
                PE_change = data.iat[index, 1 + loc * 2] - data.iat[index - 1, 1 + loc * 2]
                if PE_change == 0:
                    if LLM_change > 0:
                        temp.append("LLM predicts increase when there is no change.")
                    elif LLM_change < 0:
                        temp.append("LLM predicts decrease when there is no change.")
                    else:
                        temp.append("LLM correctly predicts no change.")
                else:
                    temp.append((LLM_change - PE_change) / PE_change)
                temp.append(PE_change)
            final.append(temp)
            print(temp)
            index += 1
results = pd.DataFrame(data=final, columns=titles)
results.to_excel("PureLLMError.xlsx", index=False, index_label=False)
