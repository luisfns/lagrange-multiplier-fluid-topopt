# Lagrange multiplier material model for fluid topology optimization

Code and designs for L. F. N. Sá, *Lagrange Multiplier-Based Material Model
for Fluid Topology Optimization: Relation to Brinkman Penalization and
Comparison at Matched Settings*, Structural and Multidisciplinary Optimization.

| Path | Content |
|---|---|
| `doublechannel.py` | Section 5.2: optimizes one double-channel design and evaluates it as in Tables 3 and 4 |
| `ubend.py` | Section 5.3: the same for the U-bend, Tables 5 and 6 |
| `meshes/` | the meshes of the reported runs (DOLFIN HDF5): double channel 19,712 triangles, U-bend 61,862 (refined around the dividing wall) |
| `designs/` | the final designs of the reported optimizations (CSV) and `index.csv` with the case of each |
| `LICENSE` | MIT License |

Each script is self-contained and commented. It contains the three material
models of the paper (Lagrange multiplier, equivalent Brinkman model, Brinkman
penalization), the optimization and the evaluation, with the forms, solver
options and IPOPT settings of the reported runs (except IPOPT's linear solver,
see below). The obstacle example of Section 5.1 (Tables 1 and 2) is not
included.

## Environment of the reported runs

Ubuntu 18.04 (GCC 7.5), Python 3.6.9, with

- FEniCS (DOLFIN, FFC, UFL, FIAT) 2019.2.0.dev0, DOLFIN commit `f0a90b8`;
- dolfin-adjoint 2019.1.0, commit `a66e714` (28 Feb 2020) of
  <https://github.com/dolfin-adjoint/pyadjoint>;
- PETSc 3.12.3 with MUMPS 5.2.1, petsc4py 3.12.0;
- IPOPT 3.13.1 with the HSL linear solver MA57, cyipopt 0.2.0.dev0;
- MPICH 3.3a2, mpi4py 3.0.3, NumPy 1.13.3, SciPy 1.4.1, OpenBLAS.

The optimizations ran on three MPI processes and the evaluations on two, with
one thread per process.

## Equivalent public environment

Tested on 8 Dec 2026 with conda-forge packages:

    conda create -n lagmult -c conda-forge python=3.9 fenics=2019.1.0 mpich cyipopt=1.5.0 scipy
    conda activate lagmult
    pip install --no-deps git+https://github.com/dolfin-adjoint/pyadjoint.git@a66e714903ee68e41791d938374cb68d032ffdc1

The test resolved DOLFIN 2019.1.0, PETSc 3.23.5 with MUMPS 5.7.3, IPOPT 3.14.19,
cyipopt 1.5.0, MPICH 4.3.2 and NumPy 2.0.2. Two pins are needed:

- Python 3.9: dolfin-adjoint at the commit of the reported runs uses
  `collections.Iterable`, which Python 3.10 removed;
- cyipopt 1.5.0: the last release with `cyipopt.problem` and `addOption`,
  which this dolfin-adjoint calls.

The scripts use IPOPT's linear solver SPRAL (`IPOPT_LINEAR_SOLVER = "spral"`)
and set `OMP_CANCELLATION=TRUE`, which SPRAL needs. IPOPT's MUMPS does not work
here with more than one process: the processes compute different IPOPT steps
and the run stalls. The reported runs used MA57 from HSL; if HSL is available
to IPOPT, `IPOPT_LINEAR_SOLVER = "ma57"` selects it.

On an AMD Ryzen 9 5900X, with both default cases running at once on three
processes each, the double channel took 12 min and the U-bend 18 min in this
environment, against 14 and 19 min in the environment of the reported runs.

## Running

    mpirun -n 3 python3 doublechannel.py                                          # optimization and evaluation
    mpirun -n 3 python3 ubend.py
    mpirun -n 2 python3 doublechannel.py designs/doublechannel/lm_eps1e-6_q0.1_w1e4.csv   # evaluation of a design file

The default cases are the Lagrange multiplier model at q = 0.1: for the double
channel the rows "LM, q = 0.1" of Table 3 and "LM, ε = 10⁻⁶" of Table 4, for
the U-bend the row "LM, μ = 10" of Tables 5 and 6. The other rows use other
values of `MODEL`, `EPS`, `KAPPA_MAX`, `Q`, `W_KAPPA`, `MU` and `MAX_ITER` at
the top of the script; `designs/index.csv` lists them for every reported run.

Each script prints the table rows and writes, in `results/<example>/`, the
design (`design.csv`, the design at the latest gradient evaluation), the
objective at every gradient evaluation (`history.txt`) and the evaluation in
full precision (`evaluation.json`). The evaluation thresholds the design at
α = 0.5 and solves its own state model (Tables 3 and 5), and thresholds it at
the value that keeps its fluid volume and solves its own model and the three
common models (Tables 4 and 6). All evaluations use q = 0.1.

## Designs

`designs/doublechannel/` and `designs/ubend/` hold the final design of every
optimization reported in the paper: the rows of Tables 3–6, the w_κ = 10³ and
10⁵ designs of Fig. 9, and the repeat of the q = 10 run of Section 5.2.1
(31 designs). Each file has the columns `x, y, alpha`: the design field at
every node of the mesh in `meshes/`, written exactly (shortest round-trip
decimal representation). The mesh files are HDF5 files with the datasets
`Mesh/coordinates` and `Mesh/topology`. For example, in Python:

    import numpy
    x, y, alpha = numpy.loadtxt("designs/ubend/lm_eps1e-6_mu10_w1e4.csv", delimiter=",", skiprows=1, unpack=True)

`designs/index.csv` gives, for each file, the case (`model`, `eps`,
`kappa_max`, `q`, `w_kappa`, `mu`, `volume_fraction`), the IPOPT iteration
limit, the number of IPOPT iterations and IPOPT's exit message of the run, and
the tables and figures that report the design. When a script evaluates a file
listed there, it takes the case from the index, so each design is evaluated
with its own model.

## Reproducibility

The evaluation of the 31 designs gives every value printed in Tables 3–6
except the iteration counts (258 values), in both environments above. The
largest relative difference from the values of the reported runs is 5·10⁻¹¹,
the precision to which they were recorded; between the two environments it is
1.4·10⁻¹³.

An optimization does not repeat a reported run exactly: IPOPT's path depends on
round-off, and the meshes are read from file, which distributes them over the
processes differently from the reported runs, which generated them. The two
default cases, re-run on three processes:

| Case | Environment | IPOPT iterations, re-run / reported | Table values of the re-run design |
|---|---|---|---|
| Double channel, LM, q = 0.1 | of the reported runs (MA57) | 169 / 165 | within 0.28 % (Table 3); Φ within 0.09 % (Table 4) |
| | public (SPRAL) | 157 / 165 | within 0.61 % (Table 3); Φ within 0.02 % (Table 4) |
| U-bend, LM, μ = 10 | of the reported runs (MA57) | 118 / 113 | within 0.06 % (Table 5); Table 6 identical (same 0/1 design) |
| | public (SPRAL) | 128 / 113 | within 0.06 % (Table 5); Table 6 identical to 10⁻¹⁴ |

In the reported U-bend optimizations, the mesh was generated and refined on
three processes, and on that distribution DOLFIN did not apply the Dirichlet
condition to one velocity component at the end vertex of the inlet,
(0.3151, 1.0). With the mesh read from `meshes/ubend.h5` every condition is
applied; the objective at the initial design differs by 0.14 % (Brinkman,
κ_max = 10⁴, μ = 10). The table values are evaluations on the mesh read from
file and are not affected.

## AI declaration

This repository accompanies the paper "Lagrange Multiplier-Based Material
Model for Fluid Topology Optimization: Relation to Brinkman Penalization and
Comparison at Matched Settings" (L. F. N. Sá), Structural and
Multidisciplinary Optimization. It was prepared with the help of an AI
assistant (Kiro, with the Claude Opus 5.5 model) from the author's original
research code, adapted for publication: the parts of that code that produced
the reported results were extracted into the two scripts, simplified and
commented; the reported designs were exported to CSV; and this README was
written. The equations, parameters and solver settings are those of the
original code, and the scripts were checked against the original runs as
described under Reproducibility.

## How to cite

If you use this code or the designs, please cite the paper:

L. F. N. Sá, Lagrange Multiplier-Based Material Model for Fluid Topology
Optimization: Relation to Brinkman Penalization and Comparison at Matched
Settings, Structural and Multidisciplinary Optimization.

## License

This repository is released under the MIT License (`LICENSE`). It is provided
as is, without warranty of any kind.
