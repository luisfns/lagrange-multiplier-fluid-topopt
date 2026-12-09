# -*- coding: utf-8 -*-
"""
doublechannel.py -- double-channel example of Section 5.2.

Optimizes one design and evaluates it as in Tables 3 and 4.

    mpirun -n 3 python3 doublechannel.py               # optimization, then evaluation
    mpirun -n 2 python3 doublechannel.py DESIGN.csv    # evaluation of a design file

Default case (CASE block below): the Lagrange multiplier (LM) model with
eps = 1e-6, q = 0.1 and w_kappa = 1e4, i.e. Table 3, row "LM, q = 0.1", and
Table 4, row "LM, eps = 1e-6". The other rows of the two tables differ only in
the CASE values.

A design file is a CSV file with the columns x, y, alpha: the design at every
node of meshes/doublechannel.h5. The designs of the paper are in
designs/doublechannel/; for these, the case values are read from
designs/index.csv, so that each design is evaluated with its own model.

Problem: steady incompressible Navier-Stokes flow (density 1, viscosity 1) in
the unit square, with two inlets on the left and two outlets on the right, each
of width 1/6 and centred at y = 0.25 and y = 0.75. Parabolic inflow with peak
speed 1, zero traction at the outlets, no slip on the other walls. The design
field alpha (P1) is 1 in the fluid and 0 in the solid. The optimization
minimizes J = Phi + w_kappa J_kappa (Eq. 18) with at most 33% fluid, starting
from an all-fluid design, with IPOPT and adjoint gradients (dolfin-adjoint).

Forms, solver options and IPOPT settings are those of the reported runs,
except IPOPT's linear solver (IPOPT_LINEAR_SOLVER below), and
meshes/doublechannel.h5 is the mesh of those runs (19,712 triangles).

Output in results/doublechannel/: design.csv (the design at the latest
gradient evaluation), history.txt (J at every gradient evaluation) and
evaluation.json (the evaluation in full precision).
"""
import csv
import json
import os
import sys

# One thread per MPI process. SPRAL, IPOPT's linear solver in the public
# environment of the README, also needs OMP_CANCELLATION=TRUE.
for _name, _value in (("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"),
                      ("OMP_CANCELLATION", "TRUE")):
    os.environ.setdefault(_name, _value)

import numpy as np
from dolfin import *
from dolfin_adjoint import *
from pyadjoint.tape import no_annotations

# -----------------------------------------------------------------------------
#  CASE
# -----------------------------------------------------------------------------
MODEL = "lm"         # "lm", "equivalent_brinkman" (Section 3.4) or "brinkman"
EPS = 1e-6           # regularization parameter of "lm" and "equivalent_brinkman"
KAPPA_MAX = 1.0      # 1 for "lm" and "equivalent_brinkman"; 1e4 to 1e6 for "brinkman"
Q = 0.1              # q of the interpolation kappa(alpha), Eq. (14)
W_KAPPA = 1e4        # weight of the friction functional J_kappa, Eq. (18)
MAX_ITER = 1000      # IPOPT iteration limit
IPOPT_LINEAR_SOLVER = "spral"   # the reported runs used "ma57" (HSL library, see README)

MU = 1.0             # viscosity
VOLUME_FRACTION = 0.33
OUT = os.path.join("results", "doublechannel")

# -----------------------------------------------------------------------------
#  Settings of the reported runs
# -----------------------------------------------------------------------------
parameters["form_compiler"]["optimize"] = True
parameters["form_compiler"]["cpp_optimize"] = True
parameters["form_compiler"]["cpp_optimize_flags"] = "-O3 -ffast-math -march=native"
parameters["form_compiler"]["representation"] = "uflacs"
parameters["form_compiler"]["quadrature_degree"] = 5
parameters["ghost_mode"] = "shared_facet"          # must be set before the mesh is read
comm = MPI.comm_world

# Newton (PETSc SNES) options of the state solves during the optimization:
# semismooth Newton with full steps; pipelined GCR preconditioned by a one-level
# multigrid whose smoother is a direct MUMPS solve.
NEWTON_OPTIMIZATION = [
    ("snes_type", "vinewtonssls"), ("snes_max_it", 205 if MODEL == "lm" else 300),
    ("snes_atol", 1e-5), ("snes_rtol", 1e-16), ("snes_monitor", None),
    ("snes_linesearch_type", "l2"), ("snes_linesearch_damping", 1.0),
    ("snes_linesearch_maxstep", 1.0), ("snes_linesearch_order", 2),
    ("ksp_type", "pipegcr"), ("pc_type", "mg"), ("pc_mg_levels", 1), ("pc_mg_cycle_type", "v"),
    ("pc_mg_smoothup", 2), ("pc_mg_smoothdown", 2), ("pc_mg_type", "KASKADE"),
    ("mg_levels_0_ksp_type", "richardson"), ("mg_levels_0_esteig_ksp_type", "gmres"),
    ("mg_levels_0_pc_type", "lu"), ("mg_levels_0_pc_factor_shift_type", "POSITIVE_DEFINITE"),
    ("mg_levels_0_pc_factor_mat_solver_type", "mumps")]
# Newton options of the evaluations: backtracking line search, direct MUMPS solve.
NEWTON_EVALUATION = [
    ("snes_type", "newtonls"), ("snes_linesearch_type", "bt"), ("snes_linesearch_order", 2),
    ("snes_linesearch_damping", 1.0), ("snes_max_it", 50), ("snes_atol", 1e-10),
    ("snes_rtol", 0.0), ("snes_stol", 0.0), ("snes_monitor", None),
    ("ksp_type", "preonly"), ("pc_type", "lu"), ("pc_factor_mat_solver_type", "mumps"),
    ("pc_factor_shift_type", "NONE"), ("mat_mumps_icntl_24", 1), ("mat_mumps_cntl_3", 1e-12),
    ("mat_mumps_cntl_1", 0.01), ("mat_mumps_icntl_14", 50)]

# -----------------------------------------------------------------------------
#  Mesh, boundaries and boundary conditions
# -----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
mesh = Mesh()
f = HDF5File(comm, os.path.join(HERE, "meshes", "doublechannel.h5"), "r")
f.read(mesh, "/Mesh", False)
f.close()

H1, H2, H3 = 1, 0.25, 1. / 6     # height; distance of the port centres from the walls; port width
lower_port = lambda y: H2 - H3 / 2 <= y <= H2 + H3 / 2
upper_port = lambda y: H1 - H2 - H3 / 2 <= y <= H1 - H2 + H3 / 2

facets = MeshFunction("size_t", mesh, 1, 0)        # 1 and 4: inlets, 2: walls, 3: outlets
AutoSubDomain(lambda x, on: on).mark(facets, 2)
AutoSubDomain(lambda x, on: near(x[0], 1.0) and on and (lower_port(x[1]) or upper_port(x[1]))).mark(facets, 3)
AutoSubDomain(lambda x, on: near(x[0], 0) and on and lower_port(x[1])).mark(facets, 1)
AutoSubDomain(lambda x, on: near(x[0], 0) and on and upper_port(x[1])).mark(facets, 4)
ds = Measure("ds", domain=mesh, subdomain_data=facets)
mu = Constant(MU)

P1 = FunctionSpace(mesh, "CG", 1)                  # space of the design field
NODES = P1.tabulate_dof_coordinates().reshape(-1, 2)[:Function(P1).vector().local_size()]   # owned nodes


class Parabola(UserExpression):
    """Parabolic inflow: peak speed vmax at the centre c of an inlet of
    half-width R, directed against the outward normal n."""

    def __init__(self, c, R, n, vmax, **kwargs):
        super(Parabola, self).__init__(**kwargs)
        self.c, self.R, self.n, self.vmax = c, R, n, vmax

    def eval_cell(self, value, x, ufc_cell):
        d = pow(pow(x[0] - self.c[0], 2) + pow(x[1] - self.c[1], 2), 0.5)
        v = self.vmax * (1 - pow(d / self.R, 2))
        value[0] = -v * self.n[0]
        value[1] = -v * self.n[1]

    def value_shape(self):
        return (2,)


def boundary_conditions(W):
    """Velocity conditions (the multiplier has none). The order is that of the
    runs: where two conditions share a dof, the last one applies."""
    n = (-1.0, 0.0)
    return [DirichletBC(W.sub(0), Parabola((0, H2), H3 / 2, n, 1.0, degree=2), facets, 1),
            DirichletBC(W.sub(0), Constant((0.0, 0.0)), facets, 2),
            DirichletBC(W.sub(0), Parabola((0, H1 - H2), H3 / 2, n, 1.0, degree=2), facets, 4)]


# -----------------------------------------------------------------------------
#  Material models (Sections 2, 3 and 3.4)
# -----------------------------------------------------------------------------
class Model(object):
    """lm                   unknowns (u, p, lambda) in P2 x P1 x P1, Eq. (13) with u_mat = 0
       equivalent_brinkman  unknowns (u, p) in P2 x P1, drag kappa(alpha)^2 u / eps
       brinkman             unknowns (u, p) in P2 x P1, drag kappa(alpha) u"""

    def __init__(self, kind, eps, kappa_max, q):
        self.kind, self.eps = kind, eps
        self.kmax, self.kmin, self.q = Constant(float(kappa_max)), Constant(0.0), Constant(float(q))

    def kappa(self, alpha):
        """Eq. (14) with kappa_min = 0: kappa_max in the solid (alpha = 0), 0 in the fluid."""
        return self.kmax + (self.kmin - self.kmax) * alpha * (1 + self.q) / (alpha + self.q)

    def space(self):
        cell = mesh.ufl_cell()
        elements = [VectorElement("Lagrange", cell, 2), FiniteElement("Lagrange", cell, 1)]
        if self.kind == "lm":
            elements.append(VectorElement("CG", cell, 1))
        return FunctionSpace(mesh, MixedElement(elements))

    def residual(self, alpha, w):
        """Weak form F(w; alpha) = 0, terms in the order of the runs."""
        if self.kind == "lm":
            (u, p, lam) = split(w)
            (v, q, eta) = TestFunctions(w.function_space())
        else:
            (u, p) = split(w)
            (v, q) = TestFunctions(w.function_space())
        sigma = -p * Identity(2) + 2.0 * mu * sym(grad(u))
        F = (1.0 * inner(dot(grad(u), u), v) * dx       # convection (density 1)
             + inner(sigma, grad(v)) * dx
             - div(u) * q * dx)
        if self.kind == "lm":
            k = self.kappa(alpha)
            F = (F + k * inner(lam, v) * dx                 # reaction force of the multiplier
                 + k * inner(u - as_vector((0., 0)), eta) * dx   # constraint kappa (u - u_mat) = 0
                 + (-self.eps) * inner(lam, eta) * dx)    # regularization
        elif self.kind == "equivalent_brinkman":
            F = F + (1.0 / self.eps) * self.kappa(alpha)**2 * inner(u, v) * dx
        else:
            F = F + self.kappa(alpha) * inner(u, v) * dx
        return F


def dissipation(u):
    """Phi, Eq. (16): 2 mu eps(u):eps(u), written as in the runs."""
    return 0.5 * mu * inner(grad(u) + grad(u).T, grad(u) + grad(u).T) * dx


def solve_state(F, w, bcs, options, annotate=False):
    """Newton solve of F(w) = 0 from the current w. The options go into the
    global PETSc database, so pyadjoint's re-solves use them too."""
    for key, value in options:
        if value is None:
            PETScOptions.set(key)
        else:
            PETScOptions.set(key, value)
    solve(F == 0, w, bcs, solver_parameters={"nonlinear_solver": "snes"}, annotate=annotate)


def read_design(path):
    """Design field from a CSV file with columns x, y, alpha (one row per mesh node)."""
    with open(path) as f:
        rows = csv.reader(f)
        next(rows)                                                  # header: x,y,alpha
        value = dict(((float(x), float(y)), float(a)) for x, y, a in rows)
    try:
        values = [value[(x, y)] for x, y in NODES]
    except KeyError:
        raise ValueError("%s does not give the design at every node of the mesh" % path)
    alpha = Function(P1)
    alpha.vector().set_local(np.array(values))
    alpha.vector().apply("insert")
    return alpha


def write_design(alpha, path):
    """Design field to a CSV file with columns x, y, alpha, one row per mesh node, sorted
    by x and y. The values are written exactly (shortest round-trip representation)."""
    parts = comm.gather(np.column_stack([NODES, alpha.vector().get_local()]), root=0)
    if MPI.rank(comm) == 0:
        rows = np.vstack(parts)
        rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
        with open(path, "w") as f:
            f.write("x,y,alpha\n")
            for x, y, a in rows:
                f.write("%r,%r,%r\n" % (float(x), float(y), float(a)))


def case_of(path):
    """The row of designs/index.csv for a design of the paper (None for other files)."""
    index = os.path.join(HERE, "designs", "index.csv")
    if os.path.exists(index):
        with open(index) as f:
            for row in csv.DictReader(f):
                if row["file"] == "doublechannel/" + os.path.basename(path):
                    return row
    return None


# -----------------------------------------------------------------------------
#  Optimization (Section 4)
# -----------------------------------------------------------------------------
class GradientCallback(object):
    """Called by pyadjoint after every gradient evaluation: saves the design and
    J. As in the reported runs, the gradient is set to zero while the design is
    still within 1e-3 of the initial design."""

    def __init__(self, alpha0):
        self.alpha0, self.k = alpha0, 0
        self.last = Function(P1)                      # design of the latest gradient evaluation
        if MPI.rank(comm) == 0:
            os.makedirs(OUT, exist_ok=True)
            open(os.path.join(OUT, "history.txt"), "w").write("# gradient evaluation k, J\n")
        MPI.barrier(comm)

    @no_annotations
    def __call__(self, j, dj, m):
        self.k += 1
        self.last.vector().set_local(m.vector().get_local())
        self.last.vector().apply("insert")
        write_design(m, os.path.join(OUT, "design.csv"))
        unmoved = float(np.all(np.abs(self.alpha0 - m.vector().get_local()) < 1e-3))
        if MPI.min(comm, unmoved) > 0.5:
            dj.vector()[:] = 0
        if MPI.rank(comm) == 0:
            with open(os.path.join(OUT, "history.txt"), "a") as h:
                h.write("%d %.16e\n" % (self.k, float(j)))


def optimize():
    model = Model(MODEL, EPS, KAPPA_MAX, Q)
    alpha = Function(P1, name="alpha")
    alpha.interpolate(Constant(1.0))                     # initial design: all fluid
    callback = GradientCallback(alpha.vector().get_local().copy())

    # State on the initial design: one Newton solve from zero, then the solve
    # that pyadjoint records (it starts converged) and repeats from zero at
    # every IPOPT evaluation.
    w = Function(model.space())
    bcs = boundary_conditions(w.function_space())
    F = model.residual(alpha, w)
    solve_state(F, w, bcs, NEWTON_OPTIMIZATION)
    solve_state(F, w, bcs, NEWTON_OPTIMIZATION, annotate=True)
    u = split(w)[0]
    J = assemble(dissipation(u)) + W_KAPPA * assemble(model.kappa(alpha) * inner(u, u) * dx)

    control = Control(alpha)
    Jhat = ReducedFunctional(J, control, derivative_cb_post=callback)
    volume = UFLInequalityConstraint((VOLUME_FRACTION - alpha) * dx, control)     # >= 0
    problem = MinimizationProblem(Jhat, bounds=(0.0, 1.0), constraints=[volume])
    IPOPTSolver(problem, parameters={"maximum_iterations": MAX_ITER, "linear_solver": IPOPT_LINEAR_SOLVER,
                                     "tol": 1e-3, "accept_every_trial_step": "yes"}).solve()
    # the design of a run is the one of its last gradient evaluation
    return callback.last


# -----------------------------------------------------------------------------
#  Evaluation (Tables 3 and 4)
# -----------------------------------------------------------------------------
def threshold(alpha, t):
    """Nodal 0/1 design: 1 where alpha >= t."""
    a = Function(alpha.function_space())
    a.vector().set_local((alpha.vector().get_local() >= t).astype(float))
    a.vector().apply("insert")
    return a


def volume_preserving_threshold(alpha):
    """t for which the 0/1 design [alpha >= t] has the fluid volume of alpha (bisection)."""
    target = assemble(alpha * dx)
    volume = lambda t: assemble(threshold(alpha, t) * dx)
    lo, hi = 1e-6, 1.0 - 1e-6
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if volume(mid) > target:
            lo = mid
        else:
            hi = mid
    return hi if abs(volume(hi) - target) <= abs(volume(lo) - target) else lo


def max_u_at_quadrature_points(alpha, u, limits=(0.1, 0.5)):
    """Largest |u| at the quadrature points of the integrals (degree 5) where alpha < limit."""
    from ffc.fiatinterface import create_quadrature
    points = np.asarray(create_quadrature("triangle", 5, "default")[0])
    L = np.column_stack([1.0 - points[:, 0] - points[:, 1], points[:, 0], points[:, 1]])
    X, cells_ = mesh.coordinates(), mesh.cells()[:mesh.topology().ghost_offset(2)]   # owned cells
    alpha_q = alpha.compute_vertex_values(mesh)[cells_].dot(L.T)   # alpha at the points
    mesh.bounding_box_tree()            # collective: build it on every process before u(x)
    largest = dict((a, 0.0) for a in limits)
    for c in np.where(alpha_q.min(axis=1) < max(limits))[0]:
        x_q = L.dot(X[cells_[c]])
        for i in range(len(points)):
            if alpha_q[c, i] < max(limits):
                ux, uy = u(x_q[i])
                speed = float(np.sqrt(ux ** 2 + uy ** 2))
                for a in limits:
                    if alpha_q[c, i] < a:
                        largest[a] = max(largest[a], speed)
    return dict((a, MPI.max(comm, largest[a])) for a in limits)


def measure(model, a):
    """State of model on the fixed design a (Newton from zero) and the table quantities."""
    w = Function(model.space())
    solve_state(model.residual(a, w), w, boundary_conditions(w.function_space()), NEWTON_EVALUATION)
    u = split(w)[0]
    speed = sqrt(dot(u, u))
    total = assemble(speed * dx)
    band = conditional(ge(a, 0.1), conditional(le(a, 0.9), 1.0, 0.0), 0.0)
    peak = max_u_at_quadrature_points(a, w.sub(0, deepcopy=True))
    return {"Phi": assemble(dissipation(u)),
            "fluid": assemble(a * dx),                                       # |Omega| = 1
            "J_kappa/kappa_max": assemble(model.kappa(a) * dot(u, u) * dx) / float(model.kmax),
            "I_s(0.1)": assemble(conditional(lt(a, 0.1), 1.0, 0.0) * speed * dx) / total,
            "I_s(0.5)": assemble(conditional(lt(a, 0.5), 1.0, 0.0) * speed * dx) / total,
            "I_band": assemble(band * speed * dx) / total,
            "max_u_s(0.1)": peak[0.1], "max_u_s(0.5)": peak[0.5]}


def evaluate(alpha):
    """Table 3: the design thresholded at 0.5, under its own state model.
    Table 4: the design after the volume-preserving threshold, under its own
    model and the three common models. Every evaluation uses q = 0.1."""
    PETScOptions.clear()                 # only the evaluation options from here on
    own = Model(MODEL, EPS, KAPPA_MAX, 0.1)
    common = [("LM", Model("lm", 1e-6, 1.0, 0.1)),
              ("Brinkman 1e4", Model("brinkman", None, 1e4, 0.1)),
              ("equivalent Brinkman", Model("equivalent_brinkman", 1e-6, 1.0, 0.1))]
    t3 = measure(own, threshold(alpha, 0.5))
    t = volume_preserving_threshold(alpha)
    a = threshold(alpha, t)
    t4 = [("own model", measure(own, a))] + [(name, measure(m, a)) for name, m in common]
    result = {"fluid (continuous design)": assemble(alpha * dx), "Table 3": t3,
              "volume-preserving threshold": t, "Table 4": dict(t4)}
    if MPI.rank(comm) == 0:
        print("\nTable 3: Phi %.1f | fluid %.3f | J_kappa/kappa_max %.2e | I_s^0.1 %.2e | I_s^0.5 %.2e"
              " | I_band %.2e | max|u|_s^0.1 %.2e | max|u|_s^0.5 %.2e" % tuple(
                  t3[k] for k in ("Phi", "fluid", "J_kappa/kappa_max", "I_s(0.1)", "I_s(0.5)",
                                  "I_band", "max_u_s(0.1)", "max_u_s(0.5)")))
        print("Table 4: fluid %.3f | Phi under %s" % (result["fluid (continuous design)"],
              ", ".join("%s %.1f" % (name, r["Phi"]) for name, r in t4)))
        os.makedirs(OUT, exist_ok=True)
        json.dump(result, open(os.path.join(OUT, "evaluation.json"), "w"), indent=1)
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:                       # evaluation of a design file
        case = case_of(sys.argv[1])
        if case:                                # a design of the paper: its own model
            MODEL = case["model"]
            EPS = float(case["eps"]) if case["eps"] else None
            KAPPA_MAX, Q, W_KAPPA, MU = [float(case[k]) for k in ("kappa_max", "q", "w_kappa", "mu")]
            with stop_annotating():
                mu.assign(MU)
            if MPI.rank(comm) == 0:
                print("Case of %s (designs/index.csv): model %s, eps %s, kappa_max %g, q %g, w_kappa %g, mu %g"
                      % (case["file"], MODEL, EPS, KAPPA_MAX, Q, W_KAPPA, MU))
        alpha = read_design(sys.argv[1])
    else:
        alpha = optimize()
    with stop_annotating():
        evaluate(alpha)
