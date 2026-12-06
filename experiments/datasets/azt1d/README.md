# AZT1D: type 1 diabetes CGM and insulin pump data (Claude, 2026-12-05)

Requested by the author: "i need data that does not take weeks. find more data" and "and test
them" (2026-12-05). Screened as a medical dose-schedule setting; **verdict: does not fit.**

| Field | Planned value |
|---|---|
| **Dose A** | correction insulin (units) |
| **Score Q** | glucose at the bolus (CGM) |
| **Rule** | bolus calculator: correction = (glucose - target) / sensitivity - insulin on board, with the patient's own target and sensitivity (patients as schedules) |
| **Outcome Y** | glucose 2-3 hours later; hypoglycaemia (binary) |

## Data

`data/raw/azt1d_v1.zip` (776 MB), Mendeley Data `gk9m674wcx` version 1, CC BY 4.0, fetched
2026-12-05 from `https://data.mendeley.com/public-api/zip/gk9m674wcx/download/1`. It holds a nested
zip `AZT1D 2025.zip` with 25 subject CSVs (CGM, basal, bolus, carbohydrates, device mode) and two
raw Tandem t:connect exports. One subject file names the glucose column
`Readings (CGM / BGM)` instead of `CGM`. Git-ignored; nothing in it is executed.

## Screen (scratch scripts, not kept)

- 7,186 correction boluses across the 25 subjects.
- The correction dose is not a fixed function of glucose: within subject, the correlation of
  the correction with glucose is about 0.45-0.49 for manual boluses and 0.02 for the pump's
  automatic boluses. Those are set from predicted glucose and insulin on board, which the files do
  not record.
- The calculator settings (target, sensitivity) appear only in the two raw t:connect exports, so
  the rule cannot be rebuilt for the other 23 subjects.
- DiaTrend (Synapse; 54 subjects) records the calculator's suggested correction and the settings
  and would avoid the last problem. It needs a Synapse account, a quiz and a click-through by
  the author. Manual overrides and automatic boluses would remain.
