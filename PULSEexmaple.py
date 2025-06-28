from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager
from pulse.cdm.patient import eSex, SEPatient, SEPatientConfiguration
from pulse.cdm.io.patient import serialize_patient_from_file
from pulse.cdm.scalars import ElectricPotentialUnit, FrequencyUnit, LengthUnit, MassUnit, MassPerVolumeUnit, \
                              PressureUnit, TemperatureUnit, TimeUnit, VolumeUnit, VolumePerTimeUnit
from pulse.cdm.patient_actions import SEAirwayObstruction

pulse = PulseEngine()

# Data Requests are used to get access to the hundreds of parameters available in Pulse
# To learn more about Data Requests please look at the data request section here:
# https://pulse.kitware.com/_scenario_file.html
data_requests = [
    SEDataRequest.create_physiology_request("HeartRate", unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("ArterialPressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("MeanArterialPressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("SystolicArterialPressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("DiastolicArterialPressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("OxygenSaturation"),
    SEDataRequest.create_physiology_request("EndTidalCarbonDioxidePressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("RespirationRate", unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("SkinTemperature", unit=TemperatureUnit.C),
    SEDataRequest.create_physiology_request("CardiacOutput", unit=VolumePerTimeUnit.L_Per_min),
    SEDataRequest.create_physiology_request("BloodVolume", unit=VolumeUnit.mL),
    SEDataRequest.create_gas_compartment_request("LeftLungPulmonary", "Volume", unit=VolumeUnit.mL),
    SEDataRequest.create_gas_compartment_request("RightLungPulmonary", "Volume", unit=VolumeUnit.L),
    # Unit difference is OK!
    SEDataRequest.create_gas_compartment_substance_request("Carina", "CarbonDioxide", "PartialPressure",
                                                           unit=PressureUnit.mmHg),
    SEDataRequest.create_liquid_compartment_request("Aorta", "Pressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_liquid_compartment_substance_request("Aorta", "Oxygen", "PartialPressure",
                                                              unit=PressureUnit.mmHg),
    SEDataRequest.create_ecg_request("Lead3ElectricPotential", unit=ElectricPotentialUnit.mV),
    SEDataRequest.create_substance_request("Oxygen", "AlveolarTransfer", VolumePerTimeUnit.mL_Per_s),
    SEDataRequest.create_substance_request("CarbonDioxide", "AlveolarTransfer", VolumePerTimeUnit.mL_Per_s),
]
data_req_mgr = SEDataRequestManager(data_requests)
# NOTE: If No data requests are being provided, Pulse will return the default vitals data
# In addition to getting this data back via this API
# You can have Pulse write the data you have requested to a CSV file
data_req_mgr.set_results_filename("./test_results/howto/HowTo_EngineUse.py.csv")

# Create our PatientConfiguration object
pc = SEPatientConfiguration()

# By default, pulse will look for data files in the working directory of your program "./"
# You can change that in your patient configuration
pc.set_data_root_dir("./")

# can load patient definition details from files
pc.set_patient_file("./patients/Soldier.json")
# or create own custom patient
p = pc.get_patient()
# can load up a file from disk (You don't have to start with a file)
serialize_patient_from_file("./data/patients/Soldier.json", p)
# Now let's modify a few properties
p.set_name("Wenye")
p.get_age().set_value(22,TimeUnit.yr)
p.get_height().set_value(72, LengthUnit.inch)
p.get_weight().set_value(180, MassUnit.lb)
p.get_heart_rate_baseline().set_value(72, FrequencyUnit.Per_min)
p.get_systolic_arterial_pressure_baseline().set_value(117, PressureUnit.mmHg)
p.get_diastolic_arterial_pressure_baseline().set_value(72, PressureUnit.mmHg)
p.get_respiration_rate_baseline().set_value(12, FrequencyUnit.Per_min)

# Optionally, add one or more conditions to the patient
ards = pc.get_conditions().get_acute_respiratory_distress_syndrome()
ards.get_left_lung_affected().set_value(0.4)
ards.get_right_lung_affected().set_value(0.1)
ards.get_severity().set_value(0.3)

print("Stabilizing engine, this will take a few minutes...")
# Run to stabilization, this will take a few minutes
if not pulse.initialize_engine(pc, data_req_mgr):
    print("Unable to load stabilize engine")

# else load state straight to engine and no need to wait for stabilization
pulse.serialize_from_file("./states/StandardMale@0s.json", data_req_mgr)


# You can get the initial patient at any time
# But it will not change, so once is good
# All values will be set to what the engine stabilized to
initialPatient = SEPatient()
pulse.get_initial_patient(initialPatient)
print("Sex: " + str(initialPatient.get_sex()))
print("Age: " + str(initialPatient.get_age()))
print("Height: " + str(initialPatient.get_height()))
print("Weight: " + str(initialPatient.get_weight()))

# The results array contains a value for each of the data requests made above
# The order of the array is in the same order as the data requests array is
# NOTE that the results array also contains the simulation time at results[0]
# So the length is Number of Data Requests + 1
# Think of this array as starting at index 1, and in the same order as above
results = pulse.pull_data()
print("\nThe starting patient values")
data_req_mgr.to_console(results)

# start Perform an action
exercise = SEExercise()
exercise.set_comment("Start some star jumps")
exercise.get_intensity().set_value(0.06)
pulse.process_action(exercise)
# Advance some time and print out the vitals
pulse.advance_time_s(30)
results = pulse.pull_data()
print("effect after 30 second of star jumps")
data_req_mgr.to_console(results)
# end an action
exercise.set_comment("Stop star jumps")
exercise.get_intensity().set_value(0)
pulse.process_action(exercise)
# Advance some time and print out the vitals
pulse.advance_time_s(45)
results = pulse.pull_data()
print("effect after 45 second of exercise")
data_req_mgr.to_console(results)

# Completely close off the airway
airway_obstruction = SEAirwayObstruction()
airway_obstruction.set_comment("Patient Airway is obstructed")
# Severity is a scale of [0,1], 0 being no effect, and 1 being the worst
airway_obstruction.get_severity().set_value(1)
pulse.process_action(airway_obstruction)
# Advance time and pull data to see the result.
pulse.advance_time_s(20)
results = pulse.pull_data()
data_req_mgr.to_console(results)

# Save the current binary state file to disk
pulse.serialize_to_file("./data/states/new_state.pbb")

# When we are done with the engine,
# we can clear the engine to release any files it's been writing to
pulse.clear()
