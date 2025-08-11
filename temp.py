import sys
import re
# import logging
sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/engine/src/python')
sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager, SEAction, eSwitch, eSide, eGate, IEventHandler, \
    SEEventChange, eEvent, ILoggerForward
from pulse.cdm.patient import SEPatient, SEPatientConfiguration
import pulse.cdm.patient_actions as actions
import pulse.cdm.bag_valve_mask_actions as BVM
import pulse.cdm.scalars as scalars
from pulse.cdm.physiology import SERespiratoryMechanics, eLungCompartment, \
                                 SECardiovascularMechanicsModifiers, SERespiratoryMechanicsModifiers

from pulse.cdm.engine import IEventHandler, SEEventChange, ILoggerForward, eEvent
import torch.distributed as dist
# class eHeartRhythm(Enum):
#     NormalSinus = 0
#     SinusBradycardia = 1
#     SinusTachycardia = 2
#     SinusPulselessElectricalActivity = 3
#     Asystole = 4
#     CoarseVentricularFibrillation = 5
#     FineVentricularFibrillation = 6
#     PulselessVentricularTachycardia = 7
#     StableVentricularTachycardia = 8
#     UnstableVentricularTachycardia = 9

# All valid states for Enum eEvent: { Antidiuresis, Bradycardia, Bradypnea, BrainOxygenDeficit, CardiacArrest, CardiogenicShock, CardiovascularCollapse, CriticalBrainOxygenDeficit, Diuresis, Fasciculation, Fatigue, FunctionalIncontinence, Hypercapnia, Hyperglycemia, Hypernatremia, Hyperthermia, Hypoglycemia, Hyponatremia, Hypothermia, Hypoxia, HypovolemicShock, IntracranialHypertension, IntracranialHypotension, IrreversibleState, Ketoacidosis, LacticAcidosis, MassiveHemothorax, MaximumPulmonaryVentilationRate, MediumHemothorax, MetabolicAcidosis, MetabolicAlkalosis, MildDehydration, MinimalHemothorax, ModerateDehydration, ModerateHyperoxemia, ModerateHypocapnia, MyocardiumOxygenDeficit, Natriuresis, NutritionDepleted, RenalHypoperfusion, RespiratoryAcidosis, RespiratoryAlkalosis, SevereDehydration, SevereHyperoxemia, SevereHypocapnia, Stabilizing, StartOfCardiacCycle, StartOfExhale, StartOfInhale, Tachycardia, Tachypnea, AnesthesiaMachineOxygenBottleOneExhausted, AnesthesiaMachineOxygenBottleTwoExhausted, AnesthesiaMachineReliefValveActive, MechanicalVentilatorReliefValveActive, SupplementalOxygenBottleExhausted, NonRebreatherMaskOxygenBagEmpty }



pulse = PulseEngine(data_root_dir="/vol/bitbucket/jw2824/Pulse/builds/install/bin")
pc = SEPatientConfiguration()
pc.set_data_root_dir("/vol/bitbucket/jw2824/Pulse/builds/install/bin")
pulse.set_log_filename("Hybrid.log")
# pulse.log_to_console(True)

# capture events happened, prepare to further provide info than pure requested data
class MyEventHandler(IEventHandler):
    __slots__ = ["current"]

    def __init__(self):
        super().__init__()
        self.current = [[eEvent(i), False, None] for i in range(51)]

    def handle_event(self, change: SEEventChange):
        self.current[change.event.value] = [change.event, change.active, change.sim_time]


events = MyEventHandler()

def get_events():
    triggers = events.current
    activated = ""
    for tri in triggers:
        if tri[1]:
            return_text = ("{}").format(str(tri[0])[7:])
            if tri[2].is_valid():
                return_text += (" @ {}; ").format(tri[2])
            else:
                return_text += ("; ")
                activated += return_text
    print("current events: "+activated)


class heart_rhythm_logger(ILoggerForward):
    __slots__ = ["current"]

    def __init__(self):
        super().__init__()
        self.current = "NormalSinus"

    # def forward_debug(self, msg: str):
    #     print(msg)
    def forward_info(self, msg: str):
        t = re.search(r'\[[\S\s]+?\] Switching heart rhythm to ([\w]+)',msg)
        if t is not None:
            self.current = t.group(1)
            print("current heart rythm: "+self.current)
    # def forward_warning(self, msg: str):
    #     print(msg)
    # def forward_error(self, msg: str):
    #     print(msg)
    # def forward_fatal(self, msg: str):
    #     print(msg)


pulse.set_event_handler(events)

pulse.set_log_listener(heart_rhythm_logger())
# NOTE: No data requests are being provided, so Pulse will return the default vitals data
# pulse.serialize_from_file("/vol/bitbucket/jw2824/Pulse/builds/install/bin/states/Soldier@0s.json", None)
pc.set_patient_file("/vol/bitbucket/jw2824/Pulse/builds/install/bin/patients/StandardMale.json")
# pneumonia = pc.get_conditions().get_pneumonia()
# pneumonia.get_severity(eLungCompartment.LeftLung).set_value(1)
# pneumonia.get_severity(eLungCompartment.RightLung).set_value(1)

if not pulse.initialize_engine(pc, None):
    print("Unable to load stabilize engine")

# exacerbation = actions.SEPneumoniaExacerbation()
# exacerbation.set_comment("Patient's Pneumonia is exacerbated")
# exacerbation.get_severity(eLungCompartment.LeftLung).set_value(1)
# exacerbation.get_severity(eLungCompartment.RightLung).set_value(1)
# pulse.process_action(exacerbation)

# pulse.advance_time_s(10)
# exacerbation = actions.SEPneumoniaExacerbation()
# exacerbation.set_comment("Patient's Pneumonia is exacerbated")
# exacerbation.get_severity(eLungCompartment.LeftLung).set_value(0)
# exacerbation.get_severity(eLungCompartment.RightLung).set_value(0)
# pulse.process_action(exacerbation)
dsypnea = actions.SEDyspnea()
dsypnea.set_comment("Patient's dsypnea occurs")
dsypnea.get_respiration_rate_severity().set_value(1.0)
pulse.process_action(dsypnea)
pulse.advance_time_s(120)
results = pulse.pull_data()
pulse.print_results()
ventilation = actions.SEMechanicalVentilation()
ventilation.set_comment("Patient is placed on a mechanical ventilator")
ventilation.get_flow().set_value(50, scalars.VolumePerTimeUnit.mL_Per_s)
ventilation.get_pressure().set_value(.2, scalars.PressureUnit.psi)
ventilation.set_state(eSwitch.On)
pulse.process_action(ventilation)
from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorPressureControl, eMechanicalVentilator_PressureControlMode

# pc_ac = SEMechanicalVentilatorPressureControl()
# pc_ac.set_connection(eSwitch.On)
# pc_ac.set_mode(eMechanicalVentilator_PressureControlMode.AssistedControl)
# pc_ac.get_fraction_inspired_oxygen().set_value(0.21)
# pc_ac.get_inspiratory_period().set_value(1.0, scalars.TimeUnit.s)
# pc_ac.get_inspiratory_pressure().set_value(13.0, scalars.PressureUnit.cmH2O)
# pc_ac.get_positive_end_expired_pressure().set_value(5.0, scalars.PressureUnit.cmH2O)
# pc_ac.get_respiration_rate().set_value(12.0, scalars.FrequencyUnit.Per_min)
# pc_ac.get_slope().set_value(0.1, scalars.TimeUnit.s)
# pulse.process_action(pc_ac)


# Put the BVM on the patiend
# cfg = BVM.SEBagValveMaskConfiguration()
# cfg.get_configuration().set_connection(eSwitch.On)
# pulse.process_action(cfg)
# pulse.advance_time_s(10)
# results = pulse.pull_data()
# pulse.print_results()

# # The automated BVM action can repeat the specified squeeze cycle
# auto_bvm = BVM.SEBagValveMaskAutomated()
# auto_bvm.get_breath_frequency().set_value(12, scalars.FrequencyUnit.Per_min)
# auto_bvm.get_inspiratory_expiratory_ratio().set_value(0.5)
# auto_bvm.get_squeeze_pressure().set_value(9.3, scalars.PressureUnit.cmH2O)
# auto_bvm.get_squeeze_volume().set_value(500, scalars.VolumeUnit.mL)
# pulse.process_action(auto_bvm)
# pulse.advance_time_s(10)
# results = pulse.pull_data()
# pulse.print_results()

# cfg1 = BVM.SEBagValveMaskConfiguration()
# cfg1.get_configuration().set_connection(eSwitch.Off)
# pulse.process_action(cfg1)

# # Manual squeeze (one squeeze)
# squeeze = BVM.SEBagValveMaskSqueeze()
# squeeze.get_expiratory_period().set_value(2, scalars.TimeUnit.s)
# squeeze.get_inspiratory_period().set_value(3, scalars.TimeUnit.s)
# squeeze.get_squeeze_volume().set_value(500, scalars.VolumeUnit.mL)
# pulse.process_action(squeeze)
# # Advance some time and print out the vitals
# pulse.advance_time_s(5)
# results = pulse.pull_data()
# pulse.print_results()
# # Usually used with sensors, you can specify the instantaneous value
# # of the current time step of a squeeze. You should pass over sensor
# # readings at a decent rate continuously
# squeeze_flow = BVM.SEBagValveMaskInstantaneous()
# squeeze_flow.set_comment("Hold specified flow")
# squeeze_flow.get_flow().set_value(15, scalars.VolumePerTimeUnit.L_Per_min)
# pulse.process_action(squeeze_flow)
# pulse.advance_time_s(1)
# results = pulse.pull_data()
# pulse.print_results()
# squeeze_flow.set_comment("Stop flow")
# squeeze_flow.get_flow().set_value(0, scalars.VolumePerTimeUnit.L_Per_min)
# pulse.process_action(squeeze_flow)
# pulse.advance_time_s(3)
# results = pulse.pull_data()
# pulse.print_results()


# arryhthmia =actions.SEArrhythmia()
# arryhthmia.set_rhythm(actions.eHeartRhythm.CoarseVentricularFibrillation)
# pulse.process_action(arryhthmia)

# hemorrhage = actions.SEHemorrhage()
# hemorrhage.set_compartment(actions.eHemorrhage_Compartment.RightLeg)
# hemorrhage.get_severity().set_value(0.8)
# # hemorrhage.get_flow_rate().set_value(value=100.0, units=VolumePerTimeUnit("mL/min")) # constant flow rate not realistic over long time
# pulse.process_action(hemorrhage)

# pneumothorax = actions.SETensionPneumothorax()
# pneumothorax.set_type(eGate.Closed)  # NullGate Open Closed
# pneumothorax.set_side(eSide.Left)  # NullSide Left Right
# pneumothorax.get_severity().set_value(0.8)
# pulse.process_action(pneumothorax)
# Advance some time and print out the vitals
# pulse.advance_time_s(10)
# results = pulse.pull_data()
# print(results)
# pulse.print_results()
# get_events()
# arryhthmia =actions.SEArrhythmia()
# arryhthmia.set_rhythm(actions.eHeartRhythm.SinusPulselessElectricalActivity)
# pulse.process_action(arryhthmia)

# If you are using a sensor, you can directly pass over a force
# You should pass the sensor readings over at a decent rate continuously
# cpr_force = SEChestCompressionInstantaneous()
# cpr_force.set_comment("Press and hold the chest")
# cpr_force.get_force().set_value(450, ForceUnit.N)
# pulse.process_action(cpr_force)
# pulse.advance_time_s(1)
# results = pulse.pull_data()
# pulse.print_results()
# get_events()
# cpr_force.set_comment("Stop pressing")
# cpr_force.get_force().set_value(0, ForceUnit.N)
# pulse.process_action(cpr_force)
# If you are in software, you can pass in a depth value for a time period
# cpr_depth = SEChestCompression()
# cpr_depth.set_comment("Press and hold the chest")
# cpr_depth.get_depth().set_value(5, LengthUnit.cm)
# cpr_depth.get_compression_period().set_value(1, TimeUnit.s)
# pulse.process_action(cpr_depth)
for i in range(3):
    print("advance time \n\n")
    pulse.advance_time_s(20)
    results = pulse.pull_data()
    pulse.print_results()
    get_events()
pulse.clear()