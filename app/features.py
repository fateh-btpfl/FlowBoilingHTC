"""
Raw operating conditions -> 26 dimensionless groups for the DENN HTC model.

Faithful Python/CoolProp port of the study's MATLAB/REFPROP feature pipeline
(paml_features.m). Saturated fluid properties are evaluated at the local
pressure; the groups follow the exact definitions and edge rules used in
training (e.g. X_tt clipped to 100 for x_e <= 0 and 0.01 for x_e >= 1).

Note: training used NIST REFPROP; this port uses CoolProp (free, redistributable).
Property differences between the two are small for these fluids and conditions.
"""
import math

from CoolProp.CoolProp import PropsSI

# model fluid name -> CoolProp fluid name
FLUIDS = {
    "Nitrogen": "Nitrogen",
    "Helium": "Helium",
    "Argon": "Argon",
    "Methane": "Methane",
    "Neon": "Neon",
    "Hydrogen": "Hydrogen",  # normal hydrogen, as in REFPROP 'HYDROGEN'
}

# orientation presets -> flow angle from horizontal (deg)
ORIENTATIONS = {
    "vertical-up": 90.0,
    "45-up": 45.0,
    "horizontal": 0.0,
    "45-down": -45.0,
    "vertical-down": -90.0,
}

G_EARTH = 9.81           # m/s^2
G_MICRO = 0.00098        # m/s^2 (parabolic-flight level used in the database)

# CoolProp has no transport (viscosity/conductivity) model for Neon.
# All neon training data sits at a single pressure (150 kPa), so we anchor
# neon transport to REFPROP-derived saturation values at that condition.
# The API flags neon requests away from ~150 kPa as extrapolation anyway.
NEON_TRANSPORT_150KPA = {
    "mu_f": 114.44e-6,  # Pa s  (saturated liquid)
    "mu_g": 4.37e-6,    # Pa s  (saturated vapor)
    "k_f": 93.74e-3,    # W/m K
    "k_g": 6.82e-3,     # W/m K
}
NEON_ANCHOR_P_KPA = 150.0


def saturation_properties(fluid, P_pa):
    """Saturated liquid/vapor properties at pressure P [Pa]."""
    cp_name = FLUIDS[fluid]
    f = {}
    f["rho_f"] = PropsSI("D", "P", P_pa, "Q", 0, cp_name)
    f["cp_f"] = PropsSI("C", "P", P_pa, "Q", 0, cp_name)
    f["sigma"] = PropsSI("I", "P", P_pa, "Q", 0, cp_name)
    f["rho_g"] = PropsSI("D", "P", P_pa, "Q", 1, cp_name)
    f["cp_g"] = PropsSI("C", "P", P_pa, "Q", 1, cp_name)
    if fluid == "Neon":
        f["mu_f"] = NEON_TRANSPORT_150KPA["mu_f"]
        f["mu_g"] = NEON_TRANSPORT_150KPA["mu_g"]
        f["k_f"] = NEON_TRANSPORT_150KPA["k_f"]
        f["k_g"] = NEON_TRANSPORT_150KPA["k_g"]
    else:
        f["mu_f"] = PropsSI("V", "P", P_pa, "Q", 0, cp_name)
        f["k_f"] = PropsSI("L", "P", P_pa, "Q", 0, cp_name)
        f["mu_g"] = PropsSI("V", "P", P_pa, "Q", 1, cp_name)
        f["k_g"] = PropsSI("L", "P", P_pa, "Q", 1, cp_name)
    h_f = PropsSI("H", "P", P_pa, "Q", 0, cp_name)
    h_g = PropsSI("H", "P", P_pa, "Q", 1, cp_name)
    f["h_fg"] = h_g - h_f
    f["P_crit"] = PropsSI("PCRIT", cp_name)
    f["T_sat"] = PropsSI("T", "P", P_pa, "Q", 0, cp_name)
    return f


def compute_features(
    fluid,          # one of FLUIDS
    G,              # mass flux [kg/m^2 s]
    q,              # wall heat flux [W/m^2]
    P_kpa,          # local pressure [kPa]
    D_mm,           # tube inner diameter [mm]
    L_mm,           # heated length [mm]
    xe=0.0,         # thermodynamic equilibrium quality [-]
    Tsc=0.0,        # inlet subcooling [K]
    g=G_EARTH,      # gravitational acceleration [m/s^2]
    angle_deg=90.0, # flow angle from horizontal (+90 = vertical up)
):
    """Return (features_dict, properties_dict). features_dict holds the 26
    continuous inputs keyed exactly as the model expects."""
    if fluid not in FLUIDS:
        raise ValueError(f"fluid must be one of {sorted(FLUIDS)}")
    if min(G, q, P_kpa, D_mm, L_mm) <= 0:
        raise ValueError("G, q, P, D and L must all be positive")
    if g <= 0:
        raise ValueError("g must be positive (use 0.00098 for microgravity)")

    D = D_mm / 1000.0
    L = L_mm / 1000.0
    P = P_kpa * 1000.0
    p = saturation_properties(fluid, P)
    rho_f, rho_g = p["rho_f"], p["rho_g"]
    mu_f, mu_g = p["mu_f"], p["mu_g"]
    k_f, k_g = p["k_f"], p["k_g"]
    cp_f, cp_g = p["cp_f"], p["cp_g"]
    sigma, h_fg = p["sigma"], p["h_fg"]

    ft = {}
    ft["L_D"] = L / D
    ft["Re_fo"] = G * D / mu_f
    ft["Re_go"] = G * D / mu_g
    ft["Pr_f"] = cp_f * mu_f / k_f
    ft["Pr_g"] = cp_g * mu_g / k_g
    ft["We_fo"] = G**2 * D / (rho_f * sigma)
    ft["We_go"] = G**2 * D / (rho_g * sigma)
    ft["Bd"] = g * (rho_f - rho_g) * D**2 / sigma
    ft["Fr_fo"] = G**2 / (rho_f**2 * g * D)
    ft["Fr_go"] = G**2 / (rho_g**2 * g * D)
    ft["Su_f"] = rho_f * sigma * D / mu_f**2
    ft["Su_g"] = rho_g * sigma * D / mu_g**2
    ft["Ja"] = cp_f * Tsc / h_fg
    ft["Fa"] = (rho_f - rho_g) * sigma / (G**2 * D)
    ft["Co"] = (1.0 / D) * math.sqrt(sigma / (g * (rho_f - rho_g)))
    ft["Ca"] = mu_f * (G / rho_f) / sigma
    ft["Bo"] = q / (G * h_fg)
    if 0.0 < xe < 1.0:
        ft["X_tt"] = ((1 - xe) / xe) ** 0.9 * (rho_g / rho_f) ** 0.5 * (mu_f / mu_g) ** 0.1
    elif xe <= 0.0:
        ft["X_tt"] = 100.0
    else:
        ft["X_tt"] = 0.01
    ft["P_reduced"] = P / p["P_crit"]
    ft["Rho_ratio"] = rho_f / rho_g
    ft["Mu_ratio"] = mu_f / mu_g
    ft["k_ratio"] = k_f / k_g
    ft["Cp_ratio"] = cp_f / cp_g
    ft["Sin"] = math.sin(math.radians(angle_deg))
    ft["xe"] = xe
    ft["gge"] = g / G_EARTH  # gravity ratio g/g_e (1.0 Earth, ~1e-4 microgravity)
    return ft, p
