"""
Conjugate Heat Transfer (CHT) in a Laminar Channel — Firedrake solver

Geometry (from cht_channel.msh):
  - 2D rectangle: x in [0, L], y in [0, t+H]
  - Fluid region Ωf: y in [t, t+H]    (water)
  - Solid region Ωs: y in [0, t]      (copper)

Physics:
  Step 1 — Incompressible Navier–Stokes in Ωf  (Taylor–Hood P2–P1, Newton / Picard)
  Step 2 — Conjugate heat equation on Ωf∪Ωs   (continuous P2, piecewise k)

Mesh physical-group tags:
  Cells  : 100 = fluid, 200 = solid
  Facets : 1 = inlet, 2 = outlet, 3 = top_wall, 4 = bottom_flux,
           6 = solid_left_side, 7 = solid_right_side, 10 = interface

Usage:
  python cht_solver.py
"""

from firedrake import *
from firedrake import PointEvaluator
import numpy as np

MESH_FILE = "cht_channel.msh"

# ══════════════════════════════════════════════════════════════════════════
# 1.  Physical parameters  (baseline values)
# ══════════════════════════════════════════════════════════════════════════
L     = 0.05      # channel length              [m]
H     = 0.003     # fluid layer height           [m]
t_s   = 0.001     # solid layer thickness        [m]
U_bar = 0.05      # mean inlet velocity          [m/s]
T_in  = 25.0      # inlet temperature            [°C]
q_pp  = 1.0e5     # bottom heat flux             [W/m²]

rho_f = 997.0     # water density                [kg/m³]
mu_f  = 8.9e-4    # dynamic viscosity            [Pa·s]
k_f   = 0.6       # water thermal conductivity   [W/(m·K)]
cp_f  = 4182.0    # water specific heat          [J/(kg·K)]
k_s   = 401.0     # copper thermal conductivity  [W/(m·K)]

# Mesh tags
TAG_FLUID       = 100
TAG_SOLID       = 200
TAG_INLET       = 1
TAG_OUTLET      = 2
TAG_TOP_WALL    = 3
TAG_BOTTOM_FLUX = 4
TAG_SOLID_LEFT  = 6
TAG_SOLID_RIGHT = 7
TAG_INTERFACE   = 10

Re_base = rho_f * U_bar * H / mu_f
Pe_base = rho_f * cp_f * U_bar * H / k_f
print(f"Baseline  Re = {Re_base:.2f},  Pe_thermal = {Pe_base:.1f}")

# ══════════════════════════════════════════════════════════════════════════
# 2.  Load mesh  (once)
# ══════════════════════════════════════════════════════════════════════════
mesh = Mesh(MESH_FILE)
print(f"Mesh: {mesh.num_cells()} cells total")

# Coordinate fields — used for piecewise material properties
_, _y = SpatialCoordinate(mesh)

# ══════════════════════════════════════════════════════════════════════════
# 3.  DG0 indicator χf  (1 in fluid, 0 in solid)
#
#  Use coordinate-based conditional: the Gmsh mesh aligns all cells with
#  the interface at y = t_s, so cell centroids are cleanly above/below it.
#  (mesh.cell_subset + Function.assign subset-check is broken in this
#  Firedrake version: the cell-set and DG0 node-set are different OP2 objects.)
# ══════════════════════════════════════════════════════════════════════════
DG0   = FunctionSpace(mesh, "DG", 0)
chi_f = Function(DG0, name="chi_f")
chi_f.interpolate(conditional(_y > t_s, 1.0, 0.0))

# ══════════════════════════════════════════════════════════════════════════
# 4.  Fluid submesh  (built once; re-used in every solve)
# ══════════════════════════════════════════════════════════════════════════
_fluid_ind = Function(DG0)
_fluid_ind.interpolate(conditional(_y > t_s, 1.0, 0.0))
rel_mesh   = RelabeledMesh(mesh, [_fluid_ind], [TAG_FLUID])
fluid_mesh = Submesh(rel_mesh, mesh.topological_dimension, TAG_FLUID)
print(f"Fluid submesh: {fluid_mesh.num_cells()} cells")


# ── shared helper ──────────────────────────────────────────────────────────
def _eps(u):
    return sym(nabla_grad(u))


# ══════════════════════════════════════════════════════════════════════════
# 5.  Navier–Stokes  (Newton with optional Picard fallback)
#
#  Newton linearises the full residual → quadratic convergence near solution.
#  Picard replaces (u·∇)u with (u_prev·∇)u → linear system per iteration,
#  globally convergent but only linearly; preferred at high Re.
# ══════════════════════════════════════════════════════════════════════════
def solve_navier_stokes(U_bar_val, use_picard=False, picard_tol=1e-8,
                        picard_max_it=300):
    """
    Solve steady incompressible N-S on the fluid submesh.

    Newton is tried first; Picard is used if use_picard=True or Newton
    raises a ConvergenceError.  Returns (u_fluid, p_fluid).
    """
    V2 = VectorFunctionSpace(fluid_mesh, "CG", 2)
    Q1 = FunctionSpace(fluid_mesh, "CG", 1)
    W  = V2 * Q1

    _, yf = SpatialCoordinate(fluid_mesh)
    u_in  = as_vector([
        6.0 * U_bar_val * (yf - t_s) * (t_s + H - yf) / H**2,
        Constant(0.0),
    ])
    bcs = [
        DirichletBC(W.sub(0), u_in,             TAG_INLET),
        DirichletBC(W.sub(0), Constant((0, 0)), TAG_TOP_WALL),
        DirichletBC(W.sub(0), Constant((0, 0)), TAG_INTERFACE),
    ]

    w    = Function(W)
    u, p = split(w)
    v, q = TestFunctions(W)

    def _newton_solve():
        F = (
            2.0 * mu_f * inner(_eps(u), _eps(v)) * dx
            + rho_f * inner(dot(u, nabla_grad(u)), v) * dx
            - p * div(v) * dx
            + q * div(u) * dx
        )
        solve(F == 0, w, bcs=bcs, solver_parameters={
            "snes_type":                 "newtonls",
            "snes_rtol":                 1e-8,
            "snes_atol":                 1e-10,
            "snes_max_it":               50,
            "snes_linesearch_type":      "bt",   # backtracking is more robust
            "ksp_type":                  "preonly",
            "pc_type":                   "lu",
            "pc_factor_mat_solver_type": "mumps",
        })
        print("  ✓ Newton converged.")

    def _picard_solve():
        u_prev = Function(V2)   # zero initial guess
        F_lin = (
            2.0 * mu_f * inner(_eps(u), _eps(v)) * dx
            + rho_f * inner(dot(u_prev, nabla_grad(u)), v) * dx
            - p * div(v) * dx
            + q * div(u) * dx
        )
        sp_lin = {
            "snes_type":                 "ksponly",
            "ksp_type":                  "preonly",
            "pc_type":                   "lu",
            "pc_factor_mat_solver_type": "mumps",
        }
        converged = False
        for it in range(1, picard_max_it + 1):
            solve(F_lin == 0, w, bcs=bcs, solver_parameters=sp_lin)
            u_sol, _ = w.subfunctions
            err = norm(u_sol - u_prev) / (norm(u_sol) + 1e-30)
            if it <= 5 or it % 50 == 0:
                print(f"    Picard it {it:3d}  |Δu|/|u| = {err:.3e}")
            u_prev.assign(u_sol)
            if err < picard_tol:
                print(f"  ✓ Picard converged in {it} iterations.")
                converged = True
                break
        if not converged:
            print("  WARNING: Picard did not converge!")

    if use_picard:
        print("  Using Picard iteration.")
        _picard_solve()
    else:
        try:
            _newton_solve()
        except ConvergenceError:
            print("  Newton failed; switching to Picard.")
            _picard_solve()

    u_f, p_f = w.subfunctions
    u_f.rename("velocity")
    p_f.rename("pressure")
    return u_f, p_f


# ══════════════════════════════════════════════════════════════════════════
# 6.  Extend velocity from fluid submesh to whole mesh  (zero in solid)
# ══════════════════════════════════════════════════════════════════════════
def extend_velocity(u_fluid):
    """Extend fluid-submesh velocity to whole mesh (zero in solid).

    Cross-mesh interpolate(u_fluid, V2_whole, subset=...) raises
    DofNotDefinedError in this Firedrake version because CG DOFs at the
    interface boundary are shared between fluid and solid cells.  Instead,
    identify fluid DOF locations by y-coordinate and use PointEvaluator.
    """
    V2_whole = VectorFunctionSpace(mesh, "CG", 2)
    u_whole  = Function(V2_whole, name="velocity_whole")   # zero everywhere

    # Coordinates of every CG2 scalar node on the whole mesh
    _P2 = FunctionSpace(mesh, "CG", 2)
    _cx = assemble(interpolate(SpatialCoordinate(mesh)[0], _P2)).dat.data
    _cy = assemble(interpolate(SpatialCoordinate(mesh)[1], _P2)).dat.data

    # Fluid mask: nodes at y >= t_s (includes interface; u=0 there by NS BC)
    fluid_mask = _cy >= t_s - 1e-10
    fluid_pts  = np.column_stack([_cx[fluid_mask], _cy[fluid_mask]])

    pe   = PointEvaluator(fluid_mesh, fluid_pts,
                          missing_points_behaviour="ignore")
    vals = pe.evaluate(u_fluid)          # (n_fluid_nodes, 2); 0 for any miss
    u_whole.dat.data[fluid_mask] = vals
    return u_whole


# ══════════════════════════════════════════════════════════════════════════
# 7.  Thermal advection–diffusion on Ωf ∪ Ωs
#
#  ρf cp_f χf (u·∇T) − ∇·(k ∇T) = 0   in Ωf ∪ Ωs
#
#  Interface conditions are implicitly satisfied by CG2 continuity and the
#  single variational form with piecewise k(x):
#    • T continuity   — enforced by CG2 continuity
#    • flux continuity kf ∂n T = ks ∂n T — natural from the variational form
# ══════════════════════════════════════════════════════════════════════════
def solve_temperature(u_whole, T_in_val=T_in, q_pp_val=q_pp, k_s_val=k_s):
    """Returns (T, k_coeff) where k_coeff is the piecewise conductivity."""
    k_c = Function(DG0, name="k")
    _, y_c = SpatialCoordinate(mesh)
    k_c.interpolate(conditional(y_c > t_s, k_f, k_s_val))

    TP2 = FunctionSpace(mesh, "CG", 2)
    T   = Function(TP2, name="temperature")
    s   = TestFunction(TP2)

    F_T = (
        rho_f * cp_f * chi_f * dot(u_whole, grad(T)) * s * dx
        + k_c * dot(grad(T), grad(s)) * dx
        - Constant(q_pp_val) * s * ds(TAG_BOTTOM_FLUX)
    )
    bc_T = DirichletBC(TP2, Constant(T_in_val), TAG_INLET)
    solve(F_T == 0, T, bcs=[bc_T], solver_parameters={
        "snes_type":                 "ksponly",
        "ksp_type":                  "preonly",
        "pc_type":                   "lu",
        "pc_factor_mat_solver_type": "mumps",
    })
    return T, k_c


# ══════════════════════════════════════════════════════════════════════════
# 8.  Diagnostics
# ══════════════════════════════════════════════════════════════════════════
def compute_diagnostics(u_fluid, u_whole, T, k_c,
                        T_in_val=T_in, q_pp_val=q_pp):
    """
    Returns a dict with mass balance, energy balance (advective + diffusive),
    and peak temperature at Γflux.

    Energy balance note
    ───────────────────
    The baseline mesh typically shows ~30% error when only the advective flux
    is measured at the outlet.  Adding the diffusive flux at the outlet
    (Q_diff_out) closes the balance to within ~1-2% on this mesh.  The residual
    persists even after mesh refinement; it is caused by significant axial
    diffusion near the inlet (low local Pe in the entry region of the copper
    solid) and by the zero-diffusive-flux Neumann condition weakly enforcing
    k ∂n T = 0 at the outlet.  A longer domain or an advective (Robin) outflow
    BC eliminates it entirely.
    """
    # ── Mass balance ──────────────────────────────────────────────────────
    n_f   = FacetNormal(fluid_mesh)
    Q_in  = assemble(dot(u_fluid, n_f) * ds(TAG_INLET))
    Q_out = assemble(dot(u_fluid, n_f) * ds(TAG_OUTLET))
    res_mass = abs(Q_in + Q_out) / max(abs(Q_in), abs(Q_out))

    # ── Energy balance (per unit depth) ───────────────────────────────────
    n_w       = FacetNormal(mesh)
    Q_heat_in = q_pp_val * L                     # W/m  (heat injected)
    Q_adv_out = assemble(
        rho_f * cp_f * dot(u_whole, n_w) * (T - Constant(T_in_val))
        * ds(TAG_OUTLET)
    )
    # Diffusive flux at outlet: −k ∇T · n  (positive = leaving domain)
    Q_diff_out = assemble(-k_c * dot(grad(T), n_w) * ds(TAG_OUTLET))
    Q_total    = Q_adv_out + Q_diff_out
    err_adv    = abs(Q_heat_in - Q_adv_out) / Q_heat_in
    err_full   = abs(Q_heat_in - Q_total)   / Q_heat_in

    # ── Peak temperature at Γflux (y = 0) ────────────────────────────────
    x_probe  = np.linspace(0.0, L, 9)
    probe_pts = np.column_stack([x_probe, np.zeros_like(x_probe)])
    T_bottom = PointEvaluator(mesh, probe_pts).evaluate(T).tolist()
    T_peak   = max(T_bottom)

    return dict(
        Q_in=Q_in, Q_out=Q_out, res_mass=res_mass,
        Q_heat_in=Q_heat_in,
        Q_adv_out=Q_adv_out, Q_diff_out=Q_diff_out, Q_total=Q_total,
        err_adv=err_adv, err_full=err_full,
        x_probe=x_probe, T_bottom=T_bottom, T_peak=T_peak,
    )


def print_diagnostics(d, T_in_val=T_in):
    print(f"\n═══ Mass balance ═══")
    print(f"  Q_in                    = {d['Q_in']:+.6e} m²/s")
    print(f"  Q_out                   = {d['Q_out']:+.6e} m²/s")
    print(f"  |Q_in+Q_out|/max        = {d['res_mass']:.2e}  (should be ≲ 1e-8)")
    print(f"  Exact Q = U_bar·H       = {U_bar*H:.6e} m²/s")

    print(f"\n═══ Energy balance ═══")
    print(f"  q''·L  (injected)       = {d['Q_heat_in']:.3f} W/m")
    print(f"  Advective flux at Γout  = {d['Q_adv_out']:.3f} W/m  "
          f"(err = {d['err_adv']*100:.1f} %)")
    print(f"  Diffusive flux at Γout  = {d['Q_diff_out']:.3f} W/m")
    print(f"  Adv + diff  at  Γout    = {d['Q_total']:.3f} W/m  "
          f"(err = {d['err_full']*100:.1f} %)")

    print(f"\n═══ Bottom temperature Γflux ═══")
    for xi, Ti in zip(d['x_probe'], d['T_bottom']):
        print(f"  T(x={xi:.4f}, 0) = {Ti:.4f} °C")
    print(f"  Peak T at Γflux  = {d['T_peak']:.4f} °C  "
          f"(ΔT = {d['T_peak'] - T_in_val:.4f} °C)")


# ══════════════════════════════════════════════════════════════════════════
# 9.  Baseline solve
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 60)
print("BASELINE SOLVE")
print("═" * 60)

print("\n▶ Navier–Stokes …")
u_fluid, p_fluid = solve_navier_stokes(U_bar)

print("▶ Extending velocity to whole mesh …")
u_whole = extend_velocity(u_fluid)

print("▶ Temperature …")
T, k_c = solve_temperature(u_whole)
print(f"  T ∈ [{T.dat.data.min():.4f}, {T.dat.data.max():.4f}] °C")

d_base = compute_diagnostics(u_fluid, u_whole, T, k_c)
print_diagnostics(d_base)

# ── VTK output ──────────────────────────────────────────────────────────
VTKFile("cht_results.pvd").write(u_whole, T)
VTKFile("cht_fluid.pvd").write(u_fluid, p_fluid)
print("\nVTK files written: cht_results.pvd, cht_fluid.pvd")

# ══════════════════════════════════════════════════════════════════════════
# 10.  Parameter study: vary U_bar
#
#  Expected physics:
#   - Higher U_bar → shorter thermal entry length → more uniform T rise
#   - Peak T at Γflux decreases with U_bar (more cooling)
#   - At U_bar > ~0.5 m/s (Re > ~1700) Newton may need Picard fallback
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 60)
print("PARAMETER STUDY: U_bar")
print("═" * 60)

U_bar_sweep = [0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0]

hdr = (f"{'U_bar':>7}  {'Re':>7}  {'Pe':>8}  "
       f"{'T_peak(°C)':>11}  {'ΔT(°C)':>9}  "
       f"{'err_adv(%)':>11}  {'err_full(%)':>11}")
print(hdr)
print("─" * len(hdr))

for U_i in U_bar_sweep:
    Re_i = rho_f * U_i * H / mu_f
    Pe_i = rho_f * cp_f * U_i * H / k_f
    # Use Picard for Re > 500 where Newton may be fragile on coarse meshes
    use_p = (Re_i > 500)
    u_f_i, _     = solve_navier_stokes(U_i, use_picard=use_p)
    u_w_i        = extend_velocity(u_f_i)
    T_i, k_i     = solve_temperature(u_w_i)
    d_i          = compute_diagnostics(u_f_i, u_w_i, T_i, k_i)
    print(f"  {U_i:5.3f}  {Re_i:7.1f}  {Pe_i:8.0f}  "
          f"{d_i['T_peak']:11.4f}  {d_i['T_peak']-T_in:9.4f}  "
          f"{d_i['err_adv']*100:11.1f}  {d_i['err_full']*100:11.1f}")

print("\nDone.")
