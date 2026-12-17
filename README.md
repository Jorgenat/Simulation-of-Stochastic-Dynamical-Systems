# Simulation of Stochastic Dynamical Systems

Numerical studies accompanying the specialization project *Control Barrier Functions and Hybrid Control for Probabilistic Safety of Stochastic Systems in Marine Applications* by Jørgen André Toftegård, NTNU, Department of Marine Technology (2026).

## Contents

- `single_integrator/`: baseline controller comparison, original probability-bound parameter sweep, saved CSV results and figures.
- `double_integrator/`: higher-order stochastic CBF comparison from rest; `initial_velocity_0p5/` contains the saved results for initial velocity (0.5, 0) m/s.
- `hybrid/`: circular and mode-dependent barrier comparisons, hysteresis and disturbance-intensity mismatch study, saved CSV results and figures.

## Requirements

Python 3, NumPy and Matplotlib. From the repository root:

```sh
python3 -m pip install -r requirements.txt
```

## Reproducing the simulations

Run commands from the repository root, unless otherwise indicated. The original saved outputs are included alongside the scripts. Keep these outputs unchanged when reproducing results.

### Single-integrator

```sh
cd single_integrator
python3 single_integrator.py
```

This runs the strict-interior baseline comparison and an additional strict-interior sweep, writing into `single_integrator_results/`. The optional time-step sensitivity study is invoked with `python3 single_integrator.py --sensitivity`.

The **reported parameter sweep** is the earlier run using `original_sweep_script.py`, which uses the closed-safe-set test on the simulation grid. To avoid overwriting the original saved results, run it in a new directory (starting in `single_integrator/`):

```sh
mkdir -p reproduced_sweep
cd reproduced_sweep
python3 ../original_sweep_script.py
```

This generates `bound_sweep.csv`, `bound_sweep_1d.png`, and the corresponding baseline outputs. The standalone sweep plots and safety-probability figures included in the repository were produced from saved numerical results; the supplied simulation scripts need not regenerate every plot in exactly the same layout.

### Mechanical double-integrator

From the repository root:

```sh
cd double_integrator
python3 higher_order.py
```

The default initial velocity is (0, 0), and the output directory is `higher_order_results/`. To reproduce the second initial condition, make a copy of `higher_order.py`, set `v_0 = np.array([0.5, 0.0])`, set `output_folder = Path('higher_order_results_v0p5')`, and run the copy from this directory. The saved results for that case are in `initial_velocity_0p5/`.

### Hybrid controller

From the repository root:

```sh
cd hybrid
python3 hybrid.py
```

The script writes to `hybrid_results/` and runs the baseline comparison and disturbance-intensity study. The design uses k = 0.02 and a matched finite-horizon probability bound of approximately 77.69%.

## Numerical conventions

The principal studies use a horizon of 8 s, a time step of 0.005 s, 10,000 realizations and random seed 20261130. The additional hybrid noise levels use 5,000 realizations. Common Brownian increments are used in controller comparisons. Empirical probabilities describe constraint satisfaction on the simulation grid, not a continuous-time certificate. Theoretical bounds are conditional on the assumptions in the report. The maximum sampled control is not an imposed actuator limit. The effort metrics are mean integrated squared control input and, where reported, mean integrated squared deviation from nominal control.

For the original sweep, the shifted pointwise formulation is compared using its additional finite-horizon trajectory bound. The original saved CSV files and figures are retained for comparison with the report.
