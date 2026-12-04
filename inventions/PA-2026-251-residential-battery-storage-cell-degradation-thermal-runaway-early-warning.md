# System and Method for Early Detection of Lithium-Ion Cell Degradation and Thermal Runaway Precursors in Residential Battery Energy Storage Systems Using Cell Voltage Dispersion Analysis, Acoustic Venting Detection, Off-Gas Sensing, and Fleet-Level Federated Anomaly Modeling

**LITF-PA-2026-251 · Energy Storage / Battery Safety**
**Published:** 2026-12-04
**License:** [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) - Public Domain

> ⚖️ **Prior Art Notice:** This document is published as a printed publication and defensive prior art under [35 U.S.C. § 102(a)(1)](https://www.law.cornell.edu/uscode/text/35/102). It is intended to serve as prior art against later patent claims covering the inventions described herein. This disclosure is dedicated to the public domain under CC0 1.0.

---

A home battery can fail quietly for months before it fails loudly once. Four channels, fused on the inverter, could spot the dying cell while the fix is still a warranty swap instead of a garage fire.

## Abstract

Disclosed is a system and method for early detection of lithium-ion cell degradation and thermal runaway precursors in residential battery energy storage systems. A sensor fusion module installed at the battery inverter or gateway continuously combines four independent channels: (a) cell-level voltage dispersion tracking across charge and discharge cycles, including per-cell voltage divergence rate, differential voltage curve shift, and internal resistance growth inferred from inverter ripple response; (b) acoustic monitoring of the battery enclosure for venting hiss, cell swelling strain emissions, and relay or contactor chatter correlated with fault events; (c) multi-gas sensing inside the enclosure and at the room air return for hydrogen, carbon monoxide, volatile organic compounds from electrolyte vapor, and hydrogen fluoride; and (d) fleet-level federated anomaly modeling that learns per-model baseline behavior across installed systems without transmitting raw telemetry. A staged response escalates from charge derating to string isolation, forced ventilation, homeowner notification, and installer dispatch. The system detects failing cells weeks to months before a thermal event, while the remedy is still a warranty module swap rather than a fire.

## Technical Field

This invention relates to residential energy storage safety, specifically to early detection of lithium-ion cell degradation and thermal runaway precursors in home battery systems using multi-modal sensor fusion and fleet-level anomaly modeling.

## Background

Residential battery storage is growing fast. United States residential storage installations reached 2.7 gigawatts in 2025, a 92 percent increase from 2024, with 1 gigawatt-hour installed in the fourth quarter alone, according to Wood Mackenzie and the American Clean Power Association. A typical modern home battery, such as the Tesla Powerwall 3, stores 13.5 kilowatt-hours using lithium iron phosphate cells, delivers 11.5 kilowatts continuous, and carries a 10-year warranty guaranteeing at least 70 percent capacity retention. Millions of these units now sit in garages, basements, and utility rooms, often within meters of bedrooms and stored fuel.

Current residential battery safety relies almost entirely on the battery management system, which watches pack voltage, current, and a small number of temperature sensors, and on smoke detectors mounted on the ceiling. This leaves three gaps.

- **Cell-level degradation is invisible at the pack level.** A single degrading cell in a series string is masked by the healthy cells around it. Pack voltage and pack temperature can look normal while one cell loses capacity, grows internal resistance, and drifts toward an internal short. By the time pack-level signals move, the cell is often already venting.
- **Gas precedes heat and voltage.** When a lithium-ion cell begins to fail, electrolyte decomposition releases hydrogen, carbon monoxide, carbon dioxide, methane, electrolyte vapor, and, for some chemistries, hydrogen fluoride. Published research shows these gases are detectable significantly earlier than discernible anomalies in temperature or voltage, and sensor arrays have triggered warnings within 10 seconds of gas release with detection limits as low as 0.5 parts per million. No residential system ships with enclosure gas sensing as standard equipment.
- **Chemistry changes the gas signature.** Lithium iron phosphate cells, now the dominant residential chemistry, produce comparatively little hydrogen during failure, so a hydrogen-only detector can miss an event entirely. A practical residential detector needs hydrogen plus carbon monoxide plus volatile organic compound channels, with the warning triggered by a rise in any one channel.

Existing standards frame the problem without solving it. NFPA 855 governs installation clearances, separation distances, and emergency planning for energy storage systems. UL 9540A characterizes fire propagation between cells and modules under test conditions. UL 1973 covers battery safety for stationary applications. None of these requires continuous in-service precursor monitoring of installed residential units, and none fuses cell electrical signals with acoustic and gas channels to catch degradation before venting begins.

Utility-scale battery sites use gas detection, thermal imaging, and rack-level monitoring, but those systems cost thousands of dollars per rack and assume staffed operation. Residential systems need the same physics at a bill of materials under 100 dollars, running on the inverter hardware already installed in the home, with no cloud dependency for the safety decision itself.

The gap in the art is a complete residential system that: (a) tracks cell-level degradation continuously from signals the inverter already measures, (b) adds enclosure acoustic and multi-gas channels that detect venting before smoke, (c) distinguishes benign aging from pre-runaway signatures using fleet-learned baselines, and (d) acts in stages, from derating to isolation to ventilation, without waiting for a human to notice.

## Detailed Description

### 1. System Architecture

Each installation comprises a residential battery unit with a lithium-ion cell pack, a battery management system, a hybrid inverter or gateway, and a sensor fusion module. The fusion module may be integrated into the inverter firmware, the gateway, or a small add-on board mounted on the battery enclosure. It receives cell voltage and temperature telemetry from the battery management system over the existing CAN or RS-485 bus, inverter current and voltage ripple data from the power electronics, acoustic data from a MEMS microphone mounted on or inside the enclosure, and gas concentration data from a multi-gas sensor array. All safety decisions are computed locally on the fusion module. Fleet learning uses federated updates only: local models send gradient summaries, never raw cell telemetry, to a central aggregator.

### 2. Cell Voltage Dispersion Tracking

Cell voltages are sampled at 1 hertz during charge and discharge and at 0.1 hertz during rest. For each cycle, the module computes: the spread between the highest and lowest cell voltage at matched states of charge, the per-cell voltage divergence rate in millivolts per cycle, the shift of each cell's differential voltage curve (dV/dQ) peak position relative to its own 30-day baseline, and the per-cell internal resistance estimated from the voltage response to inverter switching ripple at 10 to 20 kilohertz. A cell is flagged when any two of the following hold for three consecutive cycles: dispersion spread exceeds 50 millivolts at mid-state-of-charge, divergence rate exceeds 2 millivolts per cycle, or internal resistance has grown more than 25 percent above baseline. These thresholds are per-model defaults adjusted by the federated baseline described in section 6.

Rest-period self-discharge is measured during overnight idle windows. A cell whose open-circuit voltage falls more than 10 millivolts relative to its string peers over a 6-hour rest, after temperature compensation, is flagged for internal micro-short suspicion even if its charge-cycle behavior still looks normal.

### 3. Acoustic Venting and Strain Detection

A MEMS microphone mounted on the battery enclosure samples at 16 kilohertz. The module computes a 64-bin mel-frequency spectrogram and watches three acoustic signatures: broadband high-frequency hiss in the 4 to 8 kilohertz band consistent with gas escaping through a cell vent, low-frequency strain emissions in the 100 to 500 hertz band consistent with cell swelling pressing against the enclosure or module frame, and relay or contactor chatter patterns that correlate with battery management system fault retries. A noise gate rejects frames where garage ambient noise dominates, using a second reference microphone mounted outside the enclosure to subtract background sound. An acoustic event is confirmed only when it persists for at least 2 seconds and coincides with either a gas channel rise or a cell voltage anomaly within a 60-second window, which suppresses false alarms from power tools and garage door openers.

### 4. Multi-Gas Sensing

A sensor array inside the enclosure and a second array at the room air return measure hydrogen, carbon monoxide, volatile organic compounds from electrolyte vapor, and hydrogen fluoride. Electrochemical sensors cover hydrogen and carbon monoxide at parts-per-million resolution, a metal-oxide semiconductor sensor covers volatile organic compounds, and an electrochemical hydrogen fluoride sensor covers the toxic-gas channel. Placement follows gas density: hydrogen and electrolyte vapor points sit at the enclosure top and room ceiling, while carbon monoxide points sit between racks and at the return-air grille. Baselines are learned per installation over the first 14 days, with temperature and humidity compensation. A gas warning triggers when any single channel exceeds 3 standard deviations above its compensated baseline for 30 seconds, or when two channels rise together by more than 2 standard deviations. Because lithium iron phosphate chemistry produces little hydrogen, the volatile organic compound and carbon monoxide channels carry equal weight to hydrogen in the fusion logic.

### 5. Staged Response

Detection severity maps to a staged response. Stage 1, watch: charge and discharge rates are derated by 50 percent, cycling is limited to the 20 to 80 percent state-of-charge window, and the homeowner receives a non-urgent app notification with a service scheduling link. Stage 2, isolate: the suspect string or module is electrically isolated by the battery management system contactors, the remaining strings continue at reduced power, and the installer is notified automatically. Stage 3, ventilate and alert: forced ventilation starts, the inverter stops all charging, an audible alarm sounds, and the homeowner receives an urgent notification instructing them to leave the area and call emergency services if smoke or odor is present. Stage 3 triggers immediately on any confirmed gas plus acoustic coincidence, regardless of the voltage channel. Every stage transition is logged with a timestamp, sensor snapshot, and severity score, and the log is retained locally for warranty and incident investigation.

### 6. Fleet-Level Federated Anomaly Modeling

Each fusion module maintains a local anomaly model of its own installation: a per-model baseline of dispersion spread, divergence rate, internal resistance growth, acoustic background, and gas baselines, updated nightly from that installation's own data. Once per week, modules transmit gradient summaries of their local models, with no raw cell voltages, no location, and no homeowner identity, to a central aggregator. The aggregator combines summaries across the fleet to produce updated per-model thresholds and signature templates, which are pushed back to all modules. This lets the fleet learn from rare events: when one installation experiences a genuine cell failure, the signature of its final 30 days becomes a template that raises sensitivity for every other installation of the same model, without any installation revealing its own data. Differential privacy noise is added to gradient summaries before transmission.

### 7. Warranty and Degradation Reporting

The module produces a monthly degradation report for the homeowner: estimated capacity fade per string, worst-cell internal resistance growth, number of Stage 1 events, and a remaining-useful-life estimate derived from the fleet model for the same battery model and climate zone. When the report shows capacity below the warranty threshold, such as 70 percent retention within the 10-year warranty period, it attaches the supporting sensor evidence in a format the installer can submit directly as a warranty claim. This converts a vague homeowner complaint about shorter backup runtime into a documented, sensor-backed claim.

### 8. Figures Description

- **Figure 1:** System architecture showing the battery enclosure, cell modules, battery management system, inverter, sensor fusion module, acoustic microphone, multi-gas sensor array, and the federated aggregator connection.
- **Figure 2:** Cell voltage dispersion over 90 cycles for a healthy string versus a string with one degrading cell, showing divergence rate and differential voltage curve peak shift.
- **Figure 3:** Gas concentration timeline during a staged cell failure, showing volatile organic compound and carbon monoxide rise preceding any temperature or pack voltage anomaly.
- **Figure 4:** Acoustic spectrogram of a venting event, showing broadband hiss in the 4 to 8 kilohertz band against garage background noise.
- **Figure 5:** Staged response flowchart from watch through isolate to ventilate and alert, with the sensor conditions that trigger each transition.

## Claims

1. A system for early detection of lithium-ion cell degradation and thermal runaway precursors in a residential battery energy storage system, comprising: a battery management system providing per-cell voltage and temperature telemetry; a sensor fusion module receiving said telemetry; a MEMS microphone mounted on or inside the battery enclosure; and a multi-gas sensor array measuring hydrogen, carbon monoxide, volatile organic compounds, and hydrogen fluoride; wherein the fusion module combines cell voltage dispersion, acoustic, and gas channels to detect a failing cell before a thermal event.
2. The system of claim 1, wherein the fusion module computes per-cell voltage divergence rate, differential voltage curve peak shift, and internal resistance growth inferred from inverter switching ripple response, and flags a cell when at least two of said metrics exceed per-model thresholds for three consecutive cycles.
3. The system of claim 1, wherein the fusion module measures rest-period self-discharge during overnight idle windows and flags a cell whose open-circuit voltage falls more than 10 millivolts relative to string peers over a 6-hour rest after temperature compensation.
4. The system of claim 1, wherein the acoustic channel detects broadband venting hiss in the 4 to 8 kilohertz band and low-frequency strain emissions in the 100 to 500 hertz band, confirmed only when the acoustic event persists at least 2 seconds and coincides with a gas channel rise or cell voltage anomaly within a 60-second window.
5. The system of claim 1, wherein the multi-gas sensor array places hydrogen and electrolyte vapor sensing points at the enclosure top and room ceiling and carbon monoxide sensing points between racks and at the return-air grille, following gas density.
6. The system of claim 1, wherein a gas warning triggers when any single gas channel exceeds 3 standard deviations above its temperature and humidity compensated baseline for 30 seconds, or when two channels rise together by more than 2 standard deviations, with volatile organic compound and carbon monoxide channels weighted equally to hydrogen for lithium iron phosphate chemistries.
7. The system of claim 1, further comprising a staged response module that derates charge and discharge by 50 percent and limits cycling to a 20 to 80 percent state-of-charge window at a watch stage, electrically isolates the suspect string at an isolate stage, and starts forced ventilation, stops charging, and issues an urgent notification at a ventilate and alert stage.
8. The system of claim 7, wherein the ventilate and alert stage triggers immediately on any confirmed gas plus acoustic coincidence regardless of the voltage channel.
9. The system of claim 1, further comprising a federated anomaly model wherein each installation maintains a local baseline, transmits only differentially private gradient summaries to a central aggregator, and receives updated per-model thresholds and failure signature templates derived from fleet-wide events.
10. The system of claim 9, wherein a genuine cell failure signature from one installation becomes a detection template that raises sensitivity for all other installations of the same battery model without revealing raw telemetry, location, or homeowner identity.
11. The system of claim 1, further comprising a monthly degradation report presenting per-string capacity fade, worst-cell internal resistance growth, and a remaining-useful-life estimate derived from the fleet model for the same battery model and climate zone.
12. The system of claim 11, wherein the degradation report attaches sensor evidence in a warranty claim format when estimated capacity falls below the warranty retention threshold.
13. A method for early detection of lithium-ion cell degradation in a residential battery energy storage system, comprising: sampling per-cell voltages during charge, discharge, and rest; computing voltage dispersion, divergence rate, and ripple-inferred internal resistance; monitoring enclosure acoustics for venting hiss and strain emissions with background subtraction from a reference microphone; sensing hydrogen, carbon monoxide, volatile organic compounds, and hydrogen fluoride inside the enclosure and at the room air return; fusing said channels into a severity score; and executing a staged response from derating to isolation to ventilation based on said severity score.
14. The method of claim 13, wherein all safety decisions are computed locally on the fusion module with no cloud dependency, and fleet learning uses federated gradient summaries only.
15. The system of claim 1, wherein the sensor fusion module is integrated into the battery inverter or gateway firmware and operates on hardware already installed in the home, with a bill of materials for the added sensors below 100 dollars.

## Prior Art References

1. [Wood Mackenzie and American Clean Power Association, U.S. Energy Storage Monitor](https://www.woodmac.com/press-releases/2025-u.s.-energy-storage-installations-set-new-record-surpass-2024-by-52): Residential storage reached 2.7 GW installed in 2025, up 92 percent year over year
2. [EnergySage, Tesla Powerwall 3 review](https://www.energysage.com/energy-storage/best-home-batteries/tesla-powerwall-battery-complete-review/): 13.5 kWh usable capacity, LFP chemistry, 11.5 kW continuous output, 10-year warranty at 70 percent capacity retention
3. [Intelligent early detection of lithium-ion battery thermal runaway via H2/CO sensor arrays and signal processing algorithms, Sensors and Actuators B](https://www.sciencedirect.com/science/article/abs/pii/S0925400525021148): Gas detection precedes temperature and voltage anomalies; warnings within 10 seconds of gas release; detection limits as low as 0.5 ppm
4. [BESS Gas Detection: CO, H2, VOC and Thermal Runaway Warning](https://www.gasnose.com/knowledge/bess-gas-detection/): Failure-stage gas selection; electrolyte vapor as earliest off-gas warning; LFP produces comparatively little hydrogen
5. [BESS Gas Detection: Early Warning of Li-ion Thermal Runaway via H2, CO and VOC](https://www.anchorsensor.com/en/applications/new-energy-storage-safety/): Gas timeline of thermal runaway; sensor placement by gas density; H2 plus CO plus VOC as the practical combination
6. [Tesla Powerwall](https://www.tesla.com/powerwall): Residential battery system specifications and warranty terms
7. NFPA 855, Standard for the Installation of Stationary Energy Storage Systems: Installation clearances, separation distances, and emergency planning requirements
8. UL 9540A, Test Method for Evaluating Thermal Runaway Fire Propagation in Battery Energy Storage Systems: Cell to module to unit fire propagation characterization
9. UL 1973, Standard for Batteries for Use in Stationary and Motive Auxiliary Power Applications: Battery safety requirements for stationary applications
10. UL 9540, Standard for Energy Storage Systems and Equipment: System-level safety certification for residential storage
11. [Electrek, Residential battery storage skyrockets in record-setting 2024](https://www.electrek.co/2025/03/19/residential-battery-storage-skyrockets-in-record-setting-2024/): 1,250 MW of residential storage installed in 2024, up 57 percent
12. [Utility Dive, Forecast uncertainty tempers a banner 2025 for US energy storage](https://www.utilitydive.com/news/forecast-uncertainty-tempers-a-banner-2025-for-us-energy-storage-reports/816236/): Residential installations jumped 92 percent in GW terms in 2025; 500 GWh forecast for 2026 to 2031
13. [Solar Power World, WoodMac: US energy storage deployment increased by 52 percent last year over 2024](https://www.solarpowerworldonline.com/2026/03/woodmac-us-energy-storage-deployment-increased-by-52-in-2025/): 18.9 GW installed in 2025; residential market above 800 MW
14. [EnergySage, Tesla Powerwall 3 specifications](https://www.energysage.com/equipment/solar-batteries/tesla/powerwall-3-853b3215/): LFP chemistry, 13.5 kWh, 11.5 kW continuous, 97.5 percent round-trip efficiency

---

*Original publication: https://liveinthefuture.org/priorart/residential-battery-storage-cell-degradation-thermal-runaway-early-warning.html*
