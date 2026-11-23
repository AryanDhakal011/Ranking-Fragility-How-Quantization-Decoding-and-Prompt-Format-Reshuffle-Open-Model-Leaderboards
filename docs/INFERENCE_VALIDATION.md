# Synthetic inference checks

Run from the repository root with the project environment.

```powershell
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
.venv/Scripts/python.exe scripts/simulate_inference.py
.venv/Scripts/python.exe scripts/simulate_inference.py --tier1-h2 --seed 20261124
```

Each scenario used 200 independent synthetic datasets of 300 paired items with 399 item bootstrap replicates. Items share a latent difficulty draw across cells part of the time. The H2 alternatives plant an orthogonal model-by-quantization interaction while holding the neutral effects fixed. The Tier 1 H2 shape is five models, four quantization levels, four templates, and three scoring methods. These exercises precede preregistration.

## H2 variance threshold

In the Tier 1 simulation, the ordinary percentile interval for the squared-effect ratio had a lower endpoint above five percent in all 200 trials at zero true interaction and in all 200 trials at the five-percent boundary. It therefore cannot be used as the H2 interval. The raw cell-mean decomposition remains descriptive.

The corrected contrast estimates the interaction sum of squares and the remaining sum of squares using only cross-item products, then subtracts five percent of the latter from the former. This removes the diagonal contribution of item-sampling noise from squared effects. With a positive population denominator, a positive contrast is equivalent to a ranking-relevant share over five percent. In the Tier 1 exercise, the corrected basic interval lower bound exceeded zero in 0/200 trials in each null case and 200/200 in the 25-percent case. In the smaller design, corresponding counts were 0/200, 0/200, and 128/200. The test may be conservative, and additional calibration covers weaker signals and benchmark-specific dependence before the freeze. Corrected components can be negative in finite samples. Report them as calculated.

## H3 scoring contrast

The centered bootstrap p-value was below 0.05 in 13/200 and 14/200 sparse equal-scoring trials under the two seeds. The uncentered 95% interval lower endpoint exceeded zero in 1/200 and 0/200 of those trials. The large planted scoring difference was detected in both settings. Near ties and thresholded decisive-pair counts make this a nonregular problem. Treat single-rule p-values as candidates and assess the joint decision rule further before registration.
