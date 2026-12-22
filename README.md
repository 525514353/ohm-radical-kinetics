# OHM · radical reactivity in water

A free web application that predicts second-order rate constants of the hydroxyl radical (•OH) — and, as a beta,
the sulfate radical (SO₄•⁻) — with organic compounds in water, as a function of pH and temperature.

OHM is a graph neural network whose output is computed by the kinetic laws of radical reactions in water. The
network learns only what the laws leave open: for every heavy atom of every protonation state, the rate constant
at 25 °C and the activation barrier of its reaction channel. The laws, fixed and differentiable, then compute the
observable:

* **parallel channels** — the reactive sites of a molecule add up;
* **diffusional encounter in series** — `1/k = 1/k_act + 1/k_D`, with the encounter limit `k_D` from the
  molecular size and the viscosity of water;
* **acid–base speciation** — protonation states are mixed by their equilibrium fractions at the pH.

By construction, no prediction exceeds the computed encounter limit, no pH response appears for a compound that
cannot ionise, and the closer a reaction is to the encounter limit, the more of its temperature dependence comes
from the viscosity of water.

## What the app gives

* the rate constant at the chosen pH and temperature, with the ensemble spread and a similarity-conditional 90%
  prediction interval from cross-validation (cut at 1.25 times the encounter limit, above which no measured value
  of the training data lies);
* the full pH profile with the protonation states, and the temperature dependence from 0 to 100 °C with the
  encounter limit, the chemical step and the apparent activation energy;
* the share of each reactive site in the rate constant (validated on measured site distributions of 48 compounds);
* an applicability-domain check (nearest training compounds, flags), half-lives and oxidant exposures for
  treatment, and batch predictions from a CSV file.

## Accuracy (•OH)

Trained on 2,798 audited aqueous rate constants of 1,195 compounds (275–358 K, pH 0–10.9). On compounds held out
of training (fivefold cross-validation grouped by compound): mean absolute error 0.203 log units, RMSE 0.333,
R² 0.71; 81% of predictions within a factor of two of the measurement. The SO₄•⁻ model (772 rate constants of 394
compounds) reaches 0.41 log units on unseen compounds.

## Run locally

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Use Python 3.12. `requirements.txt` locks every package, direct and indirect, to the version the app was tested with.

Inference uses NumPy only: the PyTorch weights of the paper were exported, and the exported ensembles reproduce
every training-record prediction of the original models to within 2 × 10⁻⁶ log units (the export and
verification scripts are part of the paper's code release). `tools/test_app.py` is a headless smoke test.

## Files

| path | content |
|---|---|
| `streamlit_app.py` | user interface |
| `ohm_web/` | features, kinetic laws, pKa assignment, NumPy network |
| `data/weights_*.npz` | final ensembles: •OH with site observations (default), •OH rate constants only, SO₄•⁻ |
| `data/pka_table_*.json` | protonation states and pKa values of the curated compounds |
| `data/training_*.json` | training compounds for the applicability domain |
| `data/conformal.json` | prediction-interval quantiles by similarity |

## Licences and sources

Code: MIT licence (see `LICENSE`). Model weights: CC BY 4.0.
pKa values and the pKa estimator (`data/iupac_pka_index.json`, `data/pka_knn_train.json`) derive from the IUPAC
Digitized pKa Dataset v2.4a (Zheng & Lafontant-Joseph, doi:10.5281/zenodo.7236452), licensed CC BY-NC 4.0 and
reproduced by permission of the International Union of Pure and Applied Chemistry. Ionisable-site patterns
(`data/site_substructures.smarts`) are from dimorphite-dl (Ropp et al., J. Cheminform. 2019; Apache-2.0).
Compound names are resolved through the PubChem PUG REST service; the app stores no inputs.

## Citation

Please cite the accompanying article (details will be added on publication).
