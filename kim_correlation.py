"""
Kim et al. flow-boiling heat transfer correlation for cryogens.

Implements the flow-boiling correlation of Kim et al. (2024) / Kim (2025, Ph.D.
dissertation, Purdue University). It supplies HTC_Kim for the residual Deep
Ensemble (``denn_htc_residual.pkl``):

* saturated boiling (x_e > 0): asymptotic sum h = sqrt(h_NB^2 + h_CB^2) with
  - convective boiling  h_CB = 7 h_sp(Re_f) (1/X_tt)^0.39 (rho_f/rho_g)^-0.34,
    Re_f = G D (1 - x_e) / mu_f (x_e limited to [1e-4, 0.995], Re_f >= 10);
  - nucleate boiling    h_NB = C h_PB tanh(g_e/g) S, with C = 1.36 and
    S = [1 + exp(10^3 Bo^2 We_fo)]^-0.475 for P_R <= 0.41, and C = 1.20, S = 1
    otherwise; h_PB is the Forster-Zuber pool-boiling term evaluated with the
    wall superheat q''/h (Clausius-Clapeyron for the pressure difference), so h
    is found by damped fixed-point iteration;
* subcooled boiling (x_e <= 0):
  h = h_sp(Re_fo) 6.58 Bo^0.68 (0.1 + Ja)^-1.3 (rho_g/rho_f)^-0.4 Pr_f^0.46
      (M_N2 / M_fluid)^0.42, with Ja = c_p,f dT_sc / h_fg.

h_sp is the Gnielinski correlation (4.36 k_f/D in laminar flow, Re < 2300).

Only fluid properties are needed (no property library is imported here); the
web app supplies them from CoolProp (``app/features.py``). All inputs are SI.
"""
import math

G_EARTH = 9.81          # m s^-2, reference gravity g_e
M_NITROGEN = 28.0134    # g/mol

# molar masses [g/mol] used by the subcooled term
MOLAR_MASS = {
    "Nitrogen": 28.0134,
    "Helium": 4.0026,
    "Argon": 39.948,
    "Methane": 16.0428,
    "Neon": 20.180,
}

# property keys expected in `props`
PROPERTY_KEYS = ("rho_f", "rho_g", "mu_f", "mu_g", "k_f", "cp_f", "sigma",
                 "h_fg", "T_sat", "P_crit")


def gnielinski(Re, Pr, k, D):
    """Single-phase liquid HTC [W m^-2 K^-1]: Gnielinski, laminar 4.36 k/D."""
    if Re < 2300.0:
        return 4.36 * k / D
    f8 = (0.7904 * math.log(Re) - 1.64) ** -2 / 8.0
    return f8 * (Re - 1000.0) * Pr / (1.0 + 12.7 * math.sqrt(f8) * (Pr ** (2.0 / 3.0) - 1.0)) * k / D


def kim_htc(props, G, q, P, D, xe, Tsc=0.0, g=G_EARTH, molar_mass=M_NITROGEN,
            tol=0.5, max_iter=50, return_terms=False):
    """Kim et al. (2024) flow-boiling HTC [W m^-2 K^-1].

    Parameters
    ----------
    props : dict of saturated properties at pressure P (SI units):
            rho_f, rho_g [kg/m3], mu_f, mu_g [Pa s], k_f [W/m K], cp_f [J/kg K],
            sigma [N/m], h_fg [J/kg], T_sat [K], P_crit [Pa].
    G     : mass flux [kg m^-2 s^-1]
    q     : wall heat flux [W m^-2]
    P     : local pressure [Pa]
    D     : tube inner diameter [m]
    xe    : thermodynamic equilibrium quality [-]; x_e <= 0 uses the subcooled form
    Tsc   : liquid subcooling [K] (subcooled form only)
    g     : local gravitational acceleration [m s^-2]
    molar_mass : fluid molar mass [g/mol] (subcooled form only)
    tol, max_iter : fixed-point tolerance [W m^-2 K^-1] and iteration cap
    return_terms : also return a dict of the component terms
    """
    missing = [k for k in PROPERTY_KEYS if k not in props]
    if missing:
        raise ValueError(f"missing properties: {missing}")
    if min(G, q, P, D, g) <= 0:
        raise ValueError("G, q, P, D and g must be positive")
    rho_f, rho_g = props["rho_f"], props["rho_g"]
    mu_f, mu_g = props["mu_f"], props["mu_g"]
    k_f, cp_f = props["k_f"], props["cp_f"]
    sigma, h_fg, T_sat = props["sigma"], props["h_fg"], props["T_sat"]
    Pr_f = cp_f * mu_f / k_f
    P_r = P / props["P_crit"]
    Bo = q / (G * h_fg)

    if xe > 0:
        xe_c = min(max(xe, 1e-4), 0.995)
        if xe < 1:
            X_tt = ((1 - xe) / xe) ** 0.9 * (rho_g / rho_f) ** 0.5 * (mu_f / mu_g) ** 0.1
        else:
            X_tt = 0.01
        We_fo = G ** 2 * D / (rho_f * sigma)
        Re_f = max(G * D * (1 - xe_c) / mu_f, 10.0)
        h_sp = gnielinski(Re_f, Pr_f, k_f, D)
        h_CB = 7.0 * h_sp * (1.0 / X_tt) ** 0.39 * (rho_f / rho_g) ** -0.34
        S = (1.0 / (1.0 + math.exp(1000.0 * Bo ** 2 * We_fo))) ** 0.475
        grav = math.tanh(G_EARTH / g)
        c_pb = 0.00122 * (k_f ** 0.79 * cp_f ** 0.45 * rho_f ** 0.49) / (
            sigma ** 0.5 * mu_f ** 0.29 * h_fg ** 0.24 * rho_g ** 0.24)
        c_dp = (h_fg * rho_f * rho_g) / (T_sat * (rho_f - rho_g))

        h_guess = h_CB
        for _ in range(max_iter):
            dT = q / h_guess
            h_PB = c_pb * dT ** 0.24 * (c_dp * dT) ** 0.75
            h_NB = (1.36 * h_PB * grav * S) if P_r <= 0.41 else (1.20 * h_PB * grav)
            h_new = math.sqrt(h_NB ** 2 + h_CB ** 2)
            if abs(h_new - h_guess) < tol:
                break
            h_guess = 0.5 * h_guess + 0.5 * h_new
        terms = dict(regime="saturated", h_sp=h_sp, h_CB=h_CB, h_PB=h_PB, h_NB=h_NB,
                     S=S, gravity_factor=grav)
        h = h_new
    else:
        Re_fo = G * D / mu_f
        Ja = cp_f * max(Tsc, 0.0) / h_fg
        h_sp = gnielinski(Re_fo, Pr_f, k_f, D)
        h = (h_sp * 6.58 * Bo ** 0.68 * (0.1 + Ja) ** -1.3 * (rho_g / rho_f) ** -0.4
             * Pr_f ** 0.46 * (M_NITROGEN / molar_mass) ** 0.42)
        terms = dict(regime="subcooled", h_sp=h_sp, Ja=Ja)
    return (h, terms) if return_terms else h
