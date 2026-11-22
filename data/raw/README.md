# AI4I 2020 Predictive Maintenance Dataset

`ai4i2020.csv` is the public **AI4I 2020 Predictive Maintenance Dataset** from the
UCI Machine Learning Repository (dataset ID 601).

- **Source:** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Rows:** 10,000
- **Columns:** 14
- **Target:** `Machine failure` (339 positives, 3.39%)
- **Failure modes:** TWF, HDF, PWF, OSF, RNF
- **Sensors:** air temperature, process temperature, rotational speed, torque, tool wear

## Attribution

Please cite the dataset in the report:

> Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning
> Repository. https://doi.org/10.24432/C5HS5C

## Important limitations

- The dataset has **no timestamp** column.
- Every `Product ID` is unique, so there is no reusable machine/run identifier.
- The failure labels are generated from deterministic rules on the same five sensors.
- It supports failure **detection/classification**, not validated future-failure
  timing. Early warning in this project is demonstrated on a documented simulator.

Do not commit any other restricted or personal data to this folder.
