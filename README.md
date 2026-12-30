# Physical Chemistry Lab Hub

Jupyter notebooks for **CHEM 3376 — Physical Chemistry Laboratory: Data Analysis & Computation** at Temple University.

**Website:** <https://laserchemist.github.io/pchem/>. Each button there opens a notebook on the Temple JupyterHub
(`temple.2i2c.cloud`); nbgitpuller copies this repository into your hub account the first time.

## Labs

| | folder | notebook | topic |
|---|---|---|---|
| **Primers** | `Jupyter_primer/` | `Jupyter.ipynb` | Getting started with Jupyter notebooks |
| | `Python_primer/` | `Python_primer.ipynb` | Introduction to Python for physical chemistry |
| | `Functions_primer/` | `Functions_primer.ipynb` | Writing your own Python functions, step by step, with lab examples, checks and an exit quiz (before the Fuel Cell lab) |
| **Experiments** | `CpCv_adiabatic/` | `CpCv_adiabatic.ipynb` | Heat capacity ratio C<sub>p</sub>/C<sub>v</sub> by adiabatic expansion (Clément–Desormes) |
| | `Conductance/` | `Conductance.ipynb` | Conductance of electrolytes: Kohlrausch's law and the K<sub>a</sub> of acetic acid |
| | `FuelCell/` | `FuelCell.ipynb` | Fuel cells: the H₂/Cl₂ and H₂/O₂ unitized regenerative thin-layer fuel cells |
| | `SurfaceTension/` | `SurfaceTension.ipynb` | Surface tension of *n*-butanol and NaCl solutions by capillary rise: Gibbs isotherm, area per molecule, empty-layer thickness |
| **Computation** | `comp_chem/` | one per part, in `comp01_H2_O2/` … `comp07_project/` | From electrons to infrared spectra: one lab in seven short parts, from the H atom to CO₂ dynamics. See [`comp_chem/README.md`](comp_chem/README.md) and the [introductory slides](https://laserchemist.github.io/pchem/comp_chem/slides/intro.html). |

Each experiment folder has the notebook, example data (`example_*.csv`) and a template for your own data where needed,
plus the question and checking files the notebook uses (`questions*.json`, `answers_*.json`, `pchem_check.py`,
`pchem_entry.py`). `shared-public/` holds helpers shared across the labs (initialization, submission, notebook styling).

## Web pages

- `index.html`: the lab hub (home page)
- `compute.html`: the computational chemistry page

## License

MIT; see [`LICENSE`](LICENSE). © 2026 Jonathan M. Smith.
