# Opioid research data and code

[Browse or download the data, code and table records](Opioid_Research_Data_Code_and_Table_Records.zip) on this branch. The archive contains the 1999–2024 mortality panel with suppression flags, CDC WONDER result-table captures and query settings, Python source, and the principal records listed in Supplementary Table S5.

[Download the full reproducibility archive](https://github.com/SiqiLiu-Math/OpioidGeography/releases/tag/opioid-research-v1) from the versioned GitHub release. Use the full archive to run the analyses offline, including the frozen ancillary inputs and cached numerical outputs. Unzip the archive first. See its README for Python 3.12 dependencies and run instructions.

Full ZIP SHA-256: `aef27bdd263788ca5217f790658d6bf812b3337635360f232e934e9ba05d48b8`

| Material | Path inside the archive |
| --- | --- |
| Frozen mortality panel and retained CDC query records | `cdc_acquisition/` |
| Analysis runner | `code/run_execution.py` |
| Gaussian copula and matched prediction | `code/run_bootstrap.py`, `code/run_future_dependence.py`, `code/run_joint_dependence.py` |
| Logit-residual diagnostics | `code/run_geography.py` |
| Logistic model comparison | `results/execution/primary/model_comparison.csv` |
| ODE controls | `results/execution/geography/ODE_model_comparison.csv` |
| Table S5 outputs and source inventory | `results/execution/`, `audit/source_inventory.json` |
