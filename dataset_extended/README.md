[![CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

# Extended 3W Dataset

This extension of the 3W Dataset version 1.0.0 contains 12 extended time series (three real and nine simulated) linked to 15 original instances of event types 1, 2 and 5. Compared with those original instances, the extended data include additional periods of normal operation at different production levels and transitions between them.

All CSV files in `dataset_extended/` are licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

* [Columns and labels](#columns-and-labels)
* [Suggested evaluation](#suggested-evaluation)
* [Dynamic data](#dynamic-data)
* [Static data](#static-data)
* [Instance mapping](#instance-mapping)

# Columns and labels

| Field | Original 3W Dataset 1.0.0 data | Extended data |
| --- | --- | --- |
| Time | `timestamp`, calendar date and time at one-second intervals | `timestamp (min)`, elapsed minutes from series start |
| Downhole pressure | `P-PDG` | `P-PDG (Pa)` |
| Pressure at the TPT sensor | `P-TPT` | `P-TPT (Pa)` |
| Temperature at the TPT sensor | `T-TPT` | `T-TPT (°C)` |
| Pressure upstream of the production choke | `P-MON-CKP` | `P-MON-CKP (Pa)` |
| Temperature downstream of the production choke | `T-JUS-CKP` | `T-JUS-CKP (°C)` |
| Pressure downstream of the gas-lift choke | `P-JUS-CKGL` | `P-JUS-CKGL (Pa)` |
| Temperature downstream of the gas-lift choke | `T-JUS-CKGL` | `T-JUS-CKGL (°C)` |
| Gas-lift flow rate | `QGL` | `QGL (m³/s)` |
| `STATUS` | Absent | 0 = well shut in, 1 = valves aligned for production |
| `class` | 0 = normal, 100 + type = event transient, type = established event | Four labels as defined below |

| Operating condition | Transient | Established |
| --- | --- | --- |
| Normal | NT | NE |
| Undesirable event | ET | EE |

`STATUS` does not indicate an event. Empty fields indicate unavailable data. A missing class does not imply normal operation.

# Suggested evaluation

The main suggested use is to evaluate fault detection algorithms under greater operating variability. To simulate an **open-world scenario**, users can reserve operating regimes for testing that they excluded from training.

* **False alarms.** NE and NT allow separate comparisons of false positive rates during established normal operation and normal transients. To evaluate only the additional normal periods, select NE and NT segments outside the intervals corresponding to the original 3W Dataset 1.0.0 instances.
* **Detection.** ET and EE allow separate evaluation of detection during the event transient and once the event is established.

For binary evaluation, NE and NT can be grouped as **normal (N)** and ET and EE as **event (E)**. Exclude unlabeled observations from metrics that require a reference class.

Users can also assess whether including NE and NT segments from the extended data in training improves generalization for algorithms trained exclusively on normal operation.

Users choose how to split the data for training and testing. To avoid overlap when combining original and extended data, consult [extended_3w_instance_mapping.csv](extended_3w_instance_mapping.csv). The `start` and `end` columns identify the segment of the extended series corresponding to the original instance named in `3w_instance`.

# Dynamic data

Each [dynamic CSV](dynamic/) contains one extended time series on a one-minute grid. The 12 series extend selected instances from the [3W Dataset version 1.0.0](../dataset/README.md#100).

| Event type | Real well | Real series | Simulated series |
| --- | --- | ---: | ---: |
| 1 — Abrupt Increase of BSW | 00006 | 1 | 3 |
| 2 — Spurious Closure of DHSV | 00009 | 1 | 3 |
| 5 — Rapid Productivity Loss | 00016 | 1 | 3 |

The selection excludes periodic events, production choke restrictions and potentially very long events.

* **Real series** include operating plateaus and transitions from production histories, targeting at least 30 days before the first fault where data were available. The dates in `EXTENDED-3W-WELL-{well}-{start}-{end}.csv` use `YYYYMMDDHHMM`.
* **Simulated series** use the original physics-based models with different choke openings. Each pre-event sequence reaches the original initial operating condition. Where available, post-event sequences simulate recovery after fault removal. In `EXTENDED-3W-SIMULATED-{type}-{id}.csv`, IDs are specific to each event type.

Align records by elapsed minutes. Source gaps and duplicate records are preserved. Well and simulation IDs have five digits.

# Static data

Use of static relationships is optional. This release provides static data for naturally flowing wells. The same representation can be used for gas-lifted wells if the gas injection control variables are held constant at the reference values for that well.

Static relationships describe the well at different steady operating points and may help detectors trained only on normal data generalize to other regimes with known normal steady-state behavior.

Each [static CSV](static/) describes a reference condition for a well. Each row gives steady-state values of the other measurements at a specified pressure upstream of the production choke (`P-MON-CKP`), the independent variable. This pressure appears first, followed by the remaining measurements in dynamic column order. Static rows have no time or class labels.

Each series has one reference in this release. Static references do not count as instances. A real series can span several references, typically associated with official production tests.

* **Real wells.** Match `STATIC-3W-WELL-{well}-{reference}.csv` by well. Reference timestamps use `YYYYMMDDHHMM`. Add elapsed minutes to the dynamic start date and select the latest reference at or before that time. It remains valid until the next reference takes effect.
* **Simulations.** Match `STATIC-3W-SIMULATED-{type}-{id}.csv` by event type and ID.

# Instance mapping

Each row of [extended_3w_instance_mapping.csv](extended_3w_instance_mapping.csv) links a dynamic filename (`extended_instance`) to an original version 1.0.0 filename (`3w_instance`), both without `.csv`. For simulations, use the event type in the extended filename to locate the original.

`start` and `end` are inclusive elapsed minutes in the extended series. They delimit the original record, which may include normal operation. Use `class` to identify event minutes.

Each extended simulation maps to one original instance and may reproduce the original project with corrections. The interval is the overlap after alignment at event onset.

Real intervals round the start down and the end up to whole minutes, capped at the end of the series. Label transfer uses actual time coverage. Where timing was adjusted to align transient onset, the bounds in `extended_3w_instance_mapping.csv` already include that adjustment.

At each covered minute, the original class in effect sets the initial label (0 → NE, 100 + type → ET, type → EE). Undefined classes preserve local labels. Manual revisions take precedence without changing the association.

A real extended series may correspond to several original 3W Dataset 1.0.0 instances.
