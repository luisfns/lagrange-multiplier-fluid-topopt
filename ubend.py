# -*- coding: utf-8 -*-
"""
ubend.py -- U-bend example of Section 5.3.

Optimizes one design and evaluates it as in Tables 5 and 6.

    mpirun -n 3 python3 ubend.py               # optimization, then evaluation
    mpirun -n 2 python3 ubend.py DESIGN.csv    # evaluation of a design file

Default case (CASE block below): the Lagrange multiplier (LM) model with
eps = 1e-6, q = 0.1, w_kappa = 1e4 and viscosity mu = 10, i.e. the row
"LM, mu = 10" of Tables 5 and 6. The other rows differ only in the CASE values
(mu = 0.1 for the first block of rows).

A design file is a CSV file with the columns x, y, alpha: the design at every
node of meshes/ubend.h5. The designs of the paper are in designs/ubend/; for
these, the case values (including mu) are read from designs/index.csv, so that
each design is evaluated with its own model.

Problem: steady incompressible Navier-Stokes flow (density 1) in the box
W1 x H1 = 2/3 x 1. Inlet (left) and outlet (right), each of width
L1 = 0.35 W1, lie on the top boundary on either side of a solid dividing wall
of thickness A1 = 0.025 W1 that hangs from the top down to
y = H1/4 + (B1 - A1)/2. The design in the strip of width B1 = 0.05 W1 around
the wall (y >= H1/4) is fixed: the wall is solid, the rest of the strip fluid.
Parabolic inflow with peak speed 1.5/L1, zero traction at the outlet, no slip
on the other walls. The design field alpha (P1) is 1 in the fluid and 0 in the
solid. The optimization minimizes J = dp_tot + w_kappa J_kappa, with dp_tot the
drop of the area-averaged total pressure from inlet to outlet, with at most
50% fluid, starting from an all-fluid design (wall excepted), with IPOPT and
adjoint gradients (dolfin-adjoint).

Forms, solver options and IPOPT settings are those of the reported runs,
except IPOPT's linear solver (IPOPT_LINEAR_SOLVER below), and
meshes/ubend.h5 is the mesh of those runs (61,862 triangles, refined around
the dividing wall).

Output in results/ubend/: design.csv (the design at the latest gradient
evaluation), history.txt (J at every gradient evaluation) and evaluation.json
(the evaluation in full precision).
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
KAPPA_MAX = 1.0      # 1 for "lm" and "equivalent_brinkman"; 1e4 or 1e6 for "brinkman"
Q = 0.1              # q of the interpolation kappa(alpha), Eq. (14)
W_KAPPA = 1e4        # weight of the friction functional J_kappa
MU = 10.0            # viscosity: 0.1 or 10
MAX_ITER = 1000      # IPOPT iteration limit
IPOPT_LINEAR_SOLVER = "spral"   # the reported runs used "ma57" (HSL library, see README)

VOLUME_FRACTION = 0.5
OUT = os.path.join("results", "ubend")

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
# full Newton steps, direct MUMPS solve.
NEWTON_OPTIMIZATION = [
    ("snes_type", "newtonls"), ("snes_linesearch_type", "basic"), ("snes_max_it", 50),
    ("snes_atol", 1e-08), ("snes_rtol", 1e-12), ("snes_stol", 0.0), ("snes_monitor", None),
    ("ksp_type", "preonly"), ("pc_type", "lu"), ("pc_factor_mat_solver_type", "mumps"),
    ("pc_factor_shift_type", "NONE"), ("mat_mumps_icntl_14", 80)]
# Newton options of the evaluations: backtracking line search, direct MUMPS solve.
NEWTON_EVALUATION = [
    ("snes_type", "newtonls"), ("snes_linesearch_type", "bt"), ("snes_linesearch_order", 2),
    ("snes_linesearch_damping", 1.0), ("snes_max_it", 50), ("snes_atol", 1e-10),
    ("snes_rtol", 0.0), ("snes_stol", 0.0), ("snes_monitor", None),
    ("ksp_type", "preonly"), ("pc_type", "lu"), ("pc_factor_mat_solver_type", "mumps"),
    ("pc_factor_shift_type", "NONE"), ("mat_mumps_icntl_24", 1), ("mat_mumps_cntl_3", 1e-12),
    ("mat_mumps_cntl_1", 0.01), ("mat_mumps_icntl_14", 50)]

# -----------------------------------------------------------------------------
#  Mesh, boundaries, boundary conditions, fixed design
# -----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
mesh = Mesh()
f = HDF5File(comm, os.path.join(HERE, "meshes", "ubend.h5"), "r")
f.read(mesh, "/Mesh", False)
f.close()

H1 = 1.0                      # height
W1 = 2 * H1 / 3               # width
L1 = 0.35 * W1                # inlet and outlet width
A1 = 0.025 * W1               # thickness of the dividing wall
B1 = 0.05 * W1                # width of the fixed strip around the wall
AREA = W1 * H1

facets = MeshFunction("size_t", mesh, 1, 0)        # 1: inlet, 2: walls, 3: outlet
AutoSubDomain(lambda x, on: on).mark(facets, 2)
AutoSubDomain(lambda x, on: near(x[1], H1) and on and (W1 / 2 + B1 / 2 <= x[0] <= W1 / 2 + B1 / 2 + L1)).mark(facets, 3)
AutoSubDomain(lambda x, on: near(x[1], H1) and on and (W1 / 2 - B1 / 2 - L1 <= x[0] <= W1 / 2 - B1 / 2)).mark(facets, 1)
ds = Measure("ds", domain=mesh, subdomain_data=facets)
n = FacetNormal(mesh)
mu = Constant(MU)

# design nodes (owned by this process); those in the wall and in the fixed strip
P1 = FunctionSpace(mesh, "CG", 1)
NODES = P1.tabulate_dof_coordinates().reshape(-1, 2)[:Function(P1).vector().local_size()]
X, Y = NODES[:, 0], NODES[:, 1]
IN_WALL = (W1 / 2 - A1 / 2 <= X) & (X <= W1 / 2 + A1 / 2) & (H1 / 4 + (B1 - A1) / 2 <= Y)
IN_STRIP = (W1 / 2 - B1 / 2 <= X) & (X <= W1 / 2 + B1 / 2) & (H1 / 4 <= Y)


def nodal(values):
    """P1 function with the given values at the owned nodes."""
    g = Function(P1)
    g.vector().set_local(values)
    g.vector().apply("insert")
    return g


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
    """Velocity conditions (the multiplier has none), in the order of the runs."""
    inflow = Parabola((W1 / 2 - B1 / 2 - L1 / 2, H1), L1 / 2, (0.0, 1.0), 1.5 / L1, degree=2)
    return [DirichletBC(W.sub(0), inflow, facets, 1),
            DirichletBC(W.sub(0), Constant((0.0, 0.0)), facets, 2)]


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


A_IN = assemble(Constant(1.0) * ds(1), annotate=False)
A_OUT = assemble(Constant(1.0) * ds(3), annotate=False)


def total_pressure_drop(u, p):
    """dp_tot: area-averaged total pressure p + |u|^2/2 at the inlet minus that at the outlet."""
    return ((1.0 / A_IN) * (0.5 * dot(u, u) + p) * ds(1)
            - (1.0 / A_OUT) * (0.5 * dot(u, u) + p) * ds(3))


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
    return nodal(np.array(values))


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
                if row["file"] == "ubend/" + os.path.basename(path):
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
    alpha = nodal(np.where(IN_WALL, 0.0, 1.0))           # initial design: fluid, solid wall
    alpha0 = alpha.vector().get_local().copy()
    callback = GradientCallback(alpha0)

    # State on the initial design: one Newton solve from zero, then the solve
    # that pyadjoint records (it starts converged) and repeats from zero at
    # every IPOPT evaluation.
    w = Function(model.space())
    bcs = boundary_conditions(w.function_space())
    F = model.residual(alpha, w)
    solve_state(F, w, bcs, NEWTON_OPTIMIZATION)
    solve_state(F, w, bcs, NEWTON_OPTIMIZATION, annotate=True)
    u, p = split(w)[0], split(w)[1]
    J = assemble(total_pressure_drop(u, p)) + W_KAPPA * assemble(model.kappa(alpha) * inner(u, u) * dx)

    control = Control(alpha)
    Jhat = ReducedFunctional(J, control, derivative_cb_post=callback)
    volume = UFLInequalityConstraint((VOLUME_FRACTION - alpha) * dx, control)     # >= 0
    # bounds 0 and 1, except in the strip around the wall, where alpha keeps its initial value
    bounds = (nodal(np.where(IN_STRIP, alpha0, 0.0)), nodal(np.where(IN_STRIP, alpha0, 1.0)))
    problem = MinimizationProblem(Jhat, bounds=bounds, constraints=[volume])
    IPOPTSolver(problem, parameters={"maximum_iterations": MAX_ITER, "linear_solver": IPOPT_LINEAR_SOLVER,
                                     "tol": 1e-3, "accept_every_trial_step": "yes"}).solve()
    # the design of a run is the one of its last gradient evaluation
    return callback.last


# -----------------------------------------------------------------------------
#  Evaluation (Tables 5 and 6)
# -----------------------------------------------------------------------------
def threshold(alpha, t):
    """Nodal 0/1 design: 1 where alpha >= t."""
    return nodal((alpha.vector().get_local() >= t).astype(float))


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
    X_, cells_ = mesh.coordinates(), mesh.cells()[:mesh.topology().ghost_offset(2)]   # owned cells
    alpha_q = alpha.compute_vertex_values(mesh)[cells_].dot(L.T)   # alpha at the points
    mesh.bounding_box_tree()            # collective: build it on every process before u(x)
    largest = dict((a, 0.0) for a in limits)
    for c in np.where(alpha_q.min(axis=1) < max(limits))[0]:
        x_q = L.dot(X_[cells_[c]])
        for i in range(len(points)):
            if alpha_q[c, i] < max(limits):
                ux, uy = u(x_q[i])
                speed = float(np.sqrt(ux ** 2 + uy ** 2))
                for a in limits:
                    if alpha_q[c, i] < a:
                        largest[a] = max(largest[a], speed)
    return dict((a, MPI.max(comm, largest[a])) for a in limits)


def wall_flux(u):
    """Flux through the dividing wall: u_x averaged over |x - W1/2| < A1/2,
    integrated above the base of the wall."""
    x = SpatialCoordinate(mesh)
    box = conditional(lt(abs(x[0] - W1 / 2.0), A1 / 2.0), 1.0 / A1, 0.0)
    above = conditional(gt(x[1], H1 / 4.0 + (B1 - A1) / 2.0), 1.0, 0.0)
    return assemble(u[0] * box * above * dx)


def measure(model, a):
    """State of model on the fixed design a (Newton from zero) and the table quantities."""
    w = Function(model.space())
    solve_state(model.residual(a, w), w, boundary_conditions(w.function_space()), NEWTON_EVALUATION)
    u, p = split(w)[0], split(w)[1]
    speed = sqrt(dot(u, u))
    total = assemble(speed * dx)
    band = conditional(ge(a, 0.1), conditional(le(a, 0.9), 1.0, 0.0), 0.0)
    peak = max_u_at_quadrature_points(a, w.sub(0, deepcopy=True))
    return {"dp_tot": assemble(total_pressure_drop(u, p)),
            "Phi": assemble(dissipation(u)),
            "fluid": assemble(a * dx) / AREA,
            "J_kappa/kappa_max": assemble(model.kappa(a) * dot(u, u) * dx) / float(model.kmax),
            "I_s(0.1)": assemble(conditional(lt(a, 0.1), 1.0, 0.0) * speed * dx) / total,
            "I_s(0.5)": assemble(conditional(lt(a, 0.5), 1.0, 0.0) * speed * dx) / total,
            "I_band": assemble(band * speed * dx) / total,
            "max_u_s(0.1)": peak[0.1], "max_u_s(0.5)": peak[0.5],
            "Q_w/Q_in": wall_flux(u) / -assemble(dot(u, n) * ds(1))}


def evaluate(alpha):
    """Table 5: the design thresholded at 0.5, under its own state model.
    Table 6: the design after the volume-preserving threshold, under its own
    model and the three common models. Every evaluation uses q = 0.1."""
    PETScOptions.clear()                 # only the evaluation options from here on
    own = Model(MODEL, EPS, KAPPA_MAX, 0.1)
    common = [("LM", Model("lm", 1e-6, 1.0, 0.1)),
              ("Brinkman 1e4", Model("brinkman", None, 1e4, 0.1)),
              ("equivalent Brinkman", Model("equivalent_brinkman", 1e-6, 1.0, 0.1))]
    t5 = measure(own, threshold(alpha, 0.5))
    t = volume_preserving_threshold(alpha)
    a = threshold(alpha, t)
    t6 = [("own model", measure(own, a))] + [(name, measure(m, a)) for name, m in common]
    result = {"fluid (continuous design)": assemble(alpha * dx) / AREA, "Table 5": t5,
              "volume-preserving threshold": t, "Table 6": dict(t6)}
    if MPI.rank(comm) == 0:
        num = lambda v: "{:,.0f}".format(v) if abs(v) >= 1000 else "%.1f" % v
        print("\nTable 5: dp_tot %s | Phi %s | fluid %.3f | I_s^0.1 %.2e | I_s^0.5 %.2e | I_band %.2e"
              " | max|u|_s^0.1 %.2f | max|u|_s^0.5 %.2f | Q_w/Q_in %.2f" % (
                  num(t5["dp_tot"]), num(t5["Phi"]), t5["fluid"], t5["I_s(0.1)"], t5["I_s(0.5)"],
                  t5["I_band"], t5["max_u_s(0.1)"], t5["max_u_s(0.5)"], t5["Q_w/Q_in"]))
        print("Table 6: dp_tot (Q_w/Q_in) under %s" % ", ".join(
            "%s %s (%.2f)" % (name, num(r["dp_tot"]), r["Q_w/Q_in"]) for name, r in t6))
        os.makedirs(OUT, exist_ok=True)
        json.dump(result, open(os.path.join(OUT, "evaluation.json"), "w"), indent=1)
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:                       # evaluation of a design file
        case = case_of(sys.argv[1])
        if case:                                # a design of the paper: its own model and viscosity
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
