# Entanglement and Noise as Spectral Knobs in Quantum Kernel Vision Models

Code, raw result grids and IBM hardware records for the paper
*Entanglement and Noise as Spectral Knobs in Quantum Kernel Vision Models*
(J. Xu, D. Zeng, J. Paisley, Q. Zhao).

Quantum feature maps `x -> rho(x)` are read out by a kernel classifier on the
Hilbert-Schmidt kernel `k(x,x') = Tr[rho(x) rho(x')]`. The paper studies how
entangling gates and noise channels act on the kernel spectrum, summarized by the
effective dimension `deff = (tr K)^2 / tr(K^2)` at fixed SVM constant `C` and by
the ridge dimension `d_{1/C} = tr[K (K + I/C)^{-1}]` when `C` varies.

## Layout

| Folder | Content | Paper |
|---|---|---|
| `fixed_kernel/` | PennyLane density-matrix experiments at fixed `C=10`: damping sweep, sweet spot, sign flip, cross-ansatz collapse, centering, alignment, depolarizing family up to 12 qubits, datasets, depth/width, kernel ridge, classical baselines, label-free selection | Secs. V B to V I |
| `extended_grid/` | NumPy density-matrix simulator, kernel cache, 25-point `C` grid with cross-validation, entangling-strength `ZZ(phi)` grid, and the analysis of noise versus a tuned regularizer | Secs. V A, V D, V E |
| `trained_models/` | QViT-like and QCNN-like feature maps trained end-to-end with and without injected amplitude damping | Sec. V K |
| `hardware/` | IBM Heron (`ibm_kawasaki`) runs with saved expectation values, bootstrap analysis, FakeTorino simulation | Sec. V J |

Every script starts with a one-line description of what it computes and which
table or figure it feeds; the `.log` next to a script is the output of the run
used in the paper.

## Reproducing the tuned-regularizer and entanglement results

`extended_grid/grid_main.pkl` (3 datasets x 20 seeds x 8 ansatze x 14 damping rates
x 25 values of `C`) and `grid_ent.pkl` (ZZ entangling-strength grid, 20 seeds) hold
every test, training and cross-validation accuracy together with the training-kernel
eigenvalues; `feat_main.csv` / `feat_ent.csv` add spectral descriptors, kernel ridge
and centered-kernel results, and `aniso_*.csv` the isotropic/anisotropic split. The
seven ansatze of one seed share the data split, so `analyze_seeds.py` treats the seed
as the unit of replication (seed-cluster bootstrap, Wilcoxon on per-seed means):

```bash
cd extended_grid
python analyze_seeds.py grid_main.pkl grid_ent.pkl feat_main.csv feat_ent.csv
    # Table X (raw and cosine), KRR, entangled vs product, Table IV, monotonicity,
    # leave-one-ansatz-out R^2, matched-deff pairs
python analyze_aniso.py grid_main.pkl aniso_main.csv aniso_rot_main.csv  # Prop. 3, Sec. V E
python fig_tuned.py grid_main.pkl grid_ent.pkl feat_ent.csv tuned.pdf 0.816  # Fig. 7
python analyze_tuned.py grid_main.pkl            # sweep-level version of Table X
python analyze_ent.py grid_main.pkl grid_ent.pkl # sweep-level entanglement summary
```

To regenerate the grids from scratch:

```bash
NSEED=20 python gen.py main 0 1 && NSEED=20 python gen.py ent 0 1   # kernel cache (about 8 GB)
python feat2.py main 32 && python feat2.py ent 32
python feat.py main 32 && python feat.py ent 32
python aniso.py && python aniso_rot.py           # anisotropy tables from the kernel cache
```

`gen.py` expects Fashion-MNIST (raw IDX files) under `extended_grid/data/FashionMNIST/raw/`
and `bloodmnist.npz` (MedMNIST) under `extended_grid/data/`; Digits comes with
scikit-learn. The fixed-kernel scripts expect the same files under `./data`
relative to the working directory.

## Hardware

`hardware/hw_kawasaki_v2.npz` contains the ideal and hardware feature vectors
(6 `<Z_i>` and 15 `<Z_i Z_j>`, 4096 shots, EstimatorV2), the noisy training labels,
the test labels and the job id. `hw_boot.py` and `hw_fig2.py` reproduce the
interval and Fig. 8 from these values without device access, and `hw_tuned.py` the
tuned-`C` control (C chosen by cross-validation for each kernel). Re-running the
device scripts requires an IBM Quantum account (`IBM_TOKEN` environment variable).

## Environment

Python 3.10+, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pennylane`
(fixed-kernel and trained-model scripts), `qiskit`, `qiskit-aer`,
`qiskit-ibm-runtime` (hardware), `torchvision` (dataset download in some
fixed-kernel scripts). See `requirements.txt`.

## License

MIT
