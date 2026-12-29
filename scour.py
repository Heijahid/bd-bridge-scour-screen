"""Bangladesh bridge pier scour screening (HEC-18 CSU equation).

Screening/educational tool only -- not a substitute for a site hydraulic
study or professional design.

Method: FHWA Hydraulic Engineering Circular No. 18 (HEC-18),
*Evaluating Scour at Bridges*, 5th edition, CSU pier-scour equation:

    ys = 2.0 * K1 * K2 * K3 * y1 * (a / y1)**0.65 * Fr1**0.43
    Fr1 = V1 / sqrt(g * y1),  g = 9.81 m/s^2

K1  pier nose shape: sharp 0.9, round 1.0, circular 1.0, square 1.1.
    If the angle of attack exceeds 5 degrees, K1 = 1.0 for all shapes.
K2  angle of attack: (cos(theta) + (L/a) * sin(theta))**0.65,
    with L/a capped at 12. For a circular pier L = a, so K2 ~= 1.
K3  bed condition: clear-water / plane bed / small dunes 1.1,
    medium dunes 1.2, large dunes 1.3.

The 5th edition dropped the old K4 armoring factor, so K4 is not used.

Rule-of-thumb cap (round/circular nose aligned with the flow, i.e.
angle of attack = 0 degrees): ys <= 2.4*a when Fr1 <= 0.8, else
ys <= 3.0*a. The cap is applied only in that aligned round/circular
case and is flagged when it bites.

Total scour at the pier = long-term degradation (user input, m)
    + contraction-scour allowance (user input, m -- supplied by the
      user's own hydraulic study; no contraction formula is invented
      here) + local pier scour ys.

Foundation margin = foundation depth below bed - total scour.
A negative margin means the estimated total scour reaches below the
foundation level: a screening red flag, not a failure prediction.

Pure standard library. Synthetic example data is labelled synthetic.
"""

from __future__ import annotations

import csv
import math
import os
import random
from dataclasses import dataclass, field, replace

G = 9.81  # m/s^2

K1_BY_SHAPE = {"sharp": 0.9, "round": 1.0, "circular": 1.0, "square": 1.1}
K3_BY_BED = {
    "clear_water": 1.1,
    "plane_bed": 1.1,
    "small_dunes": 1.1,
    "medium_dunes": 1.2,
    "large_dunes": 1.3,
}
K3_LEVELS = [1.1, 1.2, 1.3]


@dataclass
class PierInputs:
    """Inputs for one pier. Lengths in metres, velocity in m/s."""

    pier_width_a: float = 1.8        # a: pier width (m)
    pier_length_L: float = 9.0       # L: pier length along flow (m)
    nose_shape: str = "round"        # sharp | round | circular | square
    angle_deg: float = 10.0          # angle of attack of flow (degrees)
    flow_depth_y1: float = 6.0       # y1: upstream flow depth (m)
    velocity_V1: float = 2.8         # V1: upstream mean velocity (m/s)
    bed_condition: str = "medium_dunes"
    degradation_m: float = 0.5       # long-term degradation (user input)
    contraction_m: float = 0.8       # contraction allowance (user input)
    foundation_depth_m: float = 7.5  # foundation depth below bed (m)

    def validate(self) -> "PierInputs":
        if self.pier_width_a <= 0:
            raise ValueError("pier_width_a must be > 0")
        if self.pier_length_L <= 0:
            raise ValueError("pier_length_L must be > 0")
        if self.nose_shape not in K1_BY_SHAPE:
            raise ValueError(
                f"nose_shape must be one of {sorted(K1_BY_SHAPE)}, "
                f"got {self.nose_shape!r}"
            )
        if self.nose_shape != "circular" and self.pier_length_L < self.pier_width_a:
            raise ValueError("pier_length_L should be >= pier_width_a")
        if not 0.0 <= self.angle_deg <= 90.0:
            raise ValueError("angle_deg must be between 0 and 90")
        if self.flow_depth_y1 <= 0:
            raise ValueError("flow_depth_y1 must be > 0")
        if self.velocity_V1 < 0:
            raise ValueError("velocity_V1 must be >= 0")
        if self.bed_condition not in K3_BY_BED:
            raise ValueError(
                f"bed_condition must be one of {sorted(K3_BY_BED)}, "
                f"got {self.bed_condition!r}"
            )
        if self.degradation_m < 0:
            raise ValueError("degradation_m must be >= 0")
        if self.contraction_m < 0:
            raise ValueError("contraction_m must be >= 0")
        if self.foundation_depth_m <= 0:
            raise ValueError("foundation_depth_m must be > 0")
        return self


def _as_inputs(inputs) -> PierInputs:
    if isinstance(inputs, PierInputs):
        return inputs.validate()
    if isinstance(inputs, dict):
        return PierInputs(**inputs).validate()
    raise TypeError("inputs must be a PierInputs or a dict of its fields")


def k1_factor(nose_shape: str, angle_deg: float) -> float:
    """HEC-18 K1; angle of attack > 5 degrees forces K1 = 1.0."""
    if nose_shape not in K1_BY_SHAPE:
        raise ValueError(f"unknown nose_shape {nose_shape!r}")
    if angle_deg > 5.0:
        return 1.0
    return K1_BY_SHAPE[nose_shape]


def k2_factor(pier_width_a: float, pier_length_L: float,
              nose_shape: str, angle_deg: float) -> float:
    """HEC-18 K2 with L/a capped at 12; circular pier has L = a."""
    length = pier_width_a if nose_shape == "circular" else pier_length_L
    ratio = min(length / pier_width_a, 12.0)
    theta = math.radians(angle_deg)
    return (math.cos(theta) + ratio * math.sin(theta)) ** 0.65


def k3_factor(bed_condition: str) -> float:
    if bed_condition not in K3_BY_BED:
        raise ValueError(f"unknown bed_condition {bed_condition!r}")
    return K3_BY_BED[bed_condition]


def froude(velocity_V1: float, flow_depth_y1: float) -> float:
    return velocity_V1 / math.sqrt(G * flow_depth_y1)


def pier_scour(inputs, k3_override: float | None = None) -> dict:
    """Local pier scour ys (m) by the HEC-18 CSU equation.

    ``k3_override`` lets the Monte Carlo / intervention layers vary K3
    numerically; normal callers leave it as None.
    """
    p = _as_inputs(inputs)
    fr = froude(p.velocity_V1, p.flow_depth_y1)
    k1 = k1_factor(p.nose_shape, p.angle_deg)
    k2 = k2_factor(p.pier_width_a, p.pier_length_L, p.nose_shape, p.angle_deg)
    k3 = k3_factor(p.bed_condition) if k3_override is None else k3_override
    ys = (2.0 * k1 * k2 * k3 * p.flow_depth_y1
          * (p.pier_width_a / p.flow_depth_y1) ** 0.65
          * fr ** 0.43)
    ys_uncapped = ys
    cap = None
    capped = False
    # Rule-of-thumb cap: round/circular nose aligned with the flow only.
    if p.nose_shape in ("round", "circular") and p.angle_deg == 0.0:
        cap = (2.4 if fr <= 0.8 else 3.0) * p.pier_width_a
        if ys > cap:
            ys = cap
            capped = True
    return {
        "ys_m": ys,
        "ys_uncapped_m": ys_uncapped,
        "froude": fr,
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "cap_m": cap,
        "capped": capped,
    }


def risk_category(margin_m: float, p_exceed: float | None = None) -> str:
    """Illustrative screening bands (not HEC-18 categories).

    Base band from the deterministic margin; a high Monte Carlo
    exceedance probability can raise (never lower) the band.
    """
    if margin_m < 0.0:
        band = "Critical"
    elif margin_m < 0.5:
        band = "High"
    elif margin_m < 2.0:
        band = "Moderate"
    else:
        band = "Low"
    if p_exceed is not None:
        order = ["Low", "Moderate", "High", "Critical"]
        if p_exceed >= 0.50:
            floor = "High"
        elif p_exceed >= 0.20:
            floor = "Moderate"
        else:
            floor = "Low"
        if order.index(floor) > order.index(band):
            band = floor
    return band


def total_scour(inputs, ys_factor: float = 1.0,
                extra_foundation_m: float = 0.0) -> dict:
    """Total scour, foundation margin and risk band for one pier.

    ``ys_factor`` / ``extra_foundation_m`` exist for the intervention
    layer (illustrative assumptions, labelled as such there).
    """
    p = _as_inputs(inputs)
    local = pier_scour(p)
    ys_effective = local["ys_m"] * ys_factor
    total = p.degradation_m + p.contraction_m + ys_effective
    foundation = p.foundation_depth_m + extra_foundation_m
    margin = foundation - total
    return {
        **local,
        "ys_effective_m": ys_effective,
        "degradation_m": p.degradation_m,
        "contraction_m": p.contraction_m,
        "total_scour_m": total,
        "foundation_depth_m": foundation,
        "margin_m": margin,
        "risk": risk_category(margin),
    }


@dataclass
class MonteCarloConfig:
    """Editable uncertainty assumptions (illustrative defaults).

    V1 ~ Normal(mean=V1, sd=cv_velocity*V1), truncated at > 0.05 m/s.
    y1 ~ Normal(mean=y1, sd=cv_depth*y1), truncated at > 0.2 m.
    angle ~ Normal(mean=angle, sd=sd_angle_deg), truncated to [0, 60].
    K3 steps one bed-condition level down/up with probability
    ``k3_step_prob`` each way (clamped to the 1.1-1.3 levels).
    """

    n: int = 5000
    seed: int = 42
    cv_velocity: float = 0.15
    cv_depth: float = 0.10
    sd_angle_deg: float = 3.0
    k3_step_prob: float = 0.25


def monte_carlo(inputs, config: MonteCarloConfig | None = None) -> dict:
    """Seeded Monte Carlo of the foundation margin.

    Returns P(total scour > foundation depth), margin percentiles and
    the raw margin samples (for histogramming).
    """
    p = _as_inputs(inputs)
    cfg = config or MonteCarloConfig()
    if cfg.n <= 0:
        raise ValueError("Monte Carlo n must be > 0")
    rng = random.Random(cfg.seed)
    base_k3_index = K3_LEVELS.index(k3_factor(p.bed_condition))
    margins = []
    for _ in range(cfg.n):
        v = max(0.05, rng.gauss(p.velocity_V1,
                                cfg.cv_velocity * p.velocity_V1))
        y = max(0.2, rng.gauss(p.flow_depth_y1,
                               cfg.cv_depth * p.flow_depth_y1))
        angle = min(60.0, max(0.0, rng.gauss(p.angle_deg,
                                             cfg.sd_angle_deg)))
        r = rng.random()
        step = -1 if r < cfg.k3_step_prob else (
            1 if r > 1.0 - cfg.k3_step_prob else 0)
        k3 = K3_LEVELS[min(2, max(0, base_k3_index + step))]
        sample = replace(p, velocity_V1=v, flow_depth_y1=y, angle_deg=angle)
        ys = pier_scour(sample, k3_override=k3)["ys_m"]
        total = p.degradation_m + p.contraction_m + ys
        margins.append(p.foundation_depth_m - total)
    margins_sorted = sorted(margins)

    def pct(q: float) -> float:
        idx = min(cfg.n - 1, max(0, int(q * cfg.n)))
        return margins_sorted[idx]

    p_exceed = sum(1 for m in margins if m < 0.0) / cfg.n
    deterministic = total_scour(p)
    return {
        "n": cfg.n,
        "seed": cfg.seed,
        "p_exceed": p_exceed,
        "margin_mean_m": sum(margins) / cfg.n,
        "margin_p10_m": pct(0.10),
        "margin_p50_m": pct(0.50),
        "margin_p90_m": pct(0.90),
        "risk": risk_category(deterministic["margin_m"], p_exceed),
        "margins": margins,
    }


def sensitivity(inputs) -> list[dict]:
    """One-at-a-time sensitivity of the margin (tornado data).

    Each factor is moved low/high around the base case; rows are sorted
    by margin swing, largest first.
    """
    p = _as_inputs(inputs)
    base_margin = total_scour(p)["margin_m"]

    def margin_of(**changes) -> float:
        return total_scour(replace(p, **changes))["margin_m"]

    bed_keys = ["clear_water", "medium_dunes", "large_dunes"]
    bed_idx = K3_LEVELS.index(k3_factor(p.bed_condition))
    cases = [
        ("Velocity V1 ±20%",
         margin_of(velocity_V1=p.velocity_V1 * 0.8),
         margin_of(velocity_V1=p.velocity_V1 * 1.2)),
        ("Flow depth y1 ±20%",
         margin_of(flow_depth_y1=p.flow_depth_y1 * 0.8),
         margin_of(flow_depth_y1=p.flow_depth_y1 * 1.2)),
        ("Pier width a ±20%",
         margin_of(pier_width_a=p.pier_width_a * 0.8),
         margin_of(pier_width_a=p.pier_width_a * 1.2)),
        ("Angle of attack ∓5°",
         margin_of(angle_deg=max(0.0, p.angle_deg - 5.0)),
         margin_of(angle_deg=min(90.0, p.angle_deg + 5.0))),
        ("Bed condition K3 one step",
         margin_of(bed_condition=bed_keys[max(0, bed_idx - 1)]),
         margin_of(bed_condition=bed_keys[min(2, bed_idx + 1)])),
        ("Foundation depth ±1 m",
         margin_of(foundation_depth_m=p.foundation_depth_m - 1.0)
         if p.foundation_depth_m > 1.0 else base_margin,
         margin_of(foundation_depth_m=p.foundation_depth_m + 1.0)),
    ]
    rows = []
    for label, low, high in cases:
        rows.append({
            "factor": label,
            "margin_low_m": min(low, high),
            "margin_high_m": max(low, high),
            "base_margin_m": base_margin,
            "swing_m": abs(high - low),
        })
    rows.sort(key=lambda r: r["swing_m"], reverse=True)
    return rows


@dataclass
class InterventionCosts:
    """Illustrative, editable costs in lakh taka (1 lakh = 100,000 BDT).

    These are placeholders for screening discussion, NOT estimates.
    """

    clearing_lakh: float = 3.0
    flow_training_lakh: float = 25.0
    riprap_lakh: float = 18.0
    deepening_lakh: float = 45.0
    riprap_ys_factor: float = 0.60   # illustrative protection factor on ys
    deepening_extra_m: float = 2.0


def interventions(inputs, costs: InterventionCosts | None = None) -> list[dict]:
    """Rank candidate interventions by margin gain per lakh taka.

    Assumptions are illustrative and editable: debris clearing / bed
    smoothing takes K3 to 1.1; flow training (guide bund) brings the
    angle of attack to <= 5 degrees; a riprap apron is represented by
    an editable protection factor on ys; foundation deepening /
    underpinning adds depth. Costs are placeholders, not estimates.
    """
    p = _as_inputs(inputs)
    c = costs or InterventionCosts()
    base = total_scour(p)
    base_margin = base["margin_m"]

    cleared = replace(p, bed_condition="clear_water")
    trained = replace(p, angle_deg=min(p.angle_deg, 5.0))

    options = [
        ("Debris clearing + bed smoothing (K3 → 1.1)",
         total_scour(cleared)["margin_m"], c.clearing_lakh,
         "Assumes clearing returns bed to clear-water/plane-bed K3."),
        ("Flow training / guide bund (angle → ≤5°)",
         total_scour(trained)["margin_m"], c.flow_training_lakh,
         "Assumes training works bring flow in line with the pier."),
        (f"Riprap apron (ys × {c.riprap_ys_factor:.2f}, illustrative)",
         total_scour(p, ys_factor=c.riprap_ys_factor)["margin_m"],
         c.riprap_lakh,
         "Protection factor is an illustrative assumption, not HEC-18."),
        (f"Foundation deepening / underpinning (+{c.deepening_extra_m:.1f} m)",
         total_scour(p, extra_foundation_m=c.deepening_extra_m)["margin_m"],
         c.deepening_lakh,
         "Adds founding depth; major works, cost is a placeholder."),
    ]
    rows = []
    for name, new_margin, cost, note in options:
        gain = new_margin - base_margin
        rows.append({
            "intervention": name,
            "new_margin_m": new_margin,
            "margin_gain_m": gain,
            "cost_lakh_taka": cost,
            "gain_per_lakh_m": gain / cost if cost > 0 else 0.0,
            "note": note,
        })
    rows.sort(key=lambda r: r["gain_per_lakh_m"], reverse=True)
    return rows


def rank_portfolio(rows: list[dict]) -> list[dict]:
    """Rank a portfolio of piers worst-margin first.

    Each row is a dict with a ``name`` plus PierInputs fields (numeric
    strings from a CSV are coerced). Intended for screening a list of
    bridges to decide which deserve a full hydraulic study first.
    """
    numeric = {
        "pier_width_a", "pier_length_L", "angle_deg", "flow_depth_y1",
        "velocity_V1", "degradation_m", "contraction_m",
        "foundation_depth_m",
    }
    ranked = []
    for row in rows:
        fields = {}
        for key, value in row.items():
            if key == "name":
                continue
            fields[key] = float(value) if key in numeric else value
        result = total_scour(PierInputs(**fields))
        ranked.append({
            "name": row.get("name", "(unnamed)"),
            "ys_m": result["ys_m"],
            "total_scour_m": result["total_scour_m"],
            "margin_m": result["margin_m"],
            "risk": result["risk"],
        })
    ranked.sort(key=lambda r: r["margin_m"])
    return ranked


def load_synthetic_portfolio(path: str | None = None) -> list[dict]:
    """Load the bundled SYNTHETIC example bridges (not real bridges)."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "synthetic_bridges.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def worked_example() -> PierInputs:
    """Plausible Bangladesh monsoon case (illustrative, not a real bridge)."""
    return PierInputs(
        pier_width_a=1.8, pier_length_L=9.0, nose_shape="round",
        angle_deg=10.0, flow_depth_y1=6.0, velocity_V1=2.8,
        bed_condition="medium_dunes", degradation_m=0.5,
        contraction_m=0.8, foundation_depth_m=7.5,
    )


def main() -> None:
    p = worked_example()
    r = total_scour(p)
    print("Bangladesh bridge pier scour screening -- worked example")
    print("(illustrative monsoon case, not a real bridge; HEC-18 CSU)")
    print(f"  Pier: a={p.pier_width_a} m, L={p.pier_length_L} m, "
          f"{p.nose_shape} nose, angle={p.angle_deg} deg")
    print(f"  Flow: y1={p.flow_depth_y1} m, V1={p.velocity_V1} m/s, "
          f"bed={p.bed_condition}")
    print(f"  Froude Fr1      = {r['froude']:.3f}")
    print(f"  K1={r['k1']:.2f}  K2={r['k2']:.3f}  K3={r['k3']:.2f}"
          f"  capped={r['capped']}")
    print(f"  Local pier scour ys = {r['ys_m']:.2f} m")
    print(f"  + degradation {r['degradation_m']:.2f} m "
          f"+ contraction allowance {r['contraction_m']:.2f} m")
    print(f"  Total scour     = {r['total_scour_m']:.2f} m")
    print(f"  Foundation depth= {r['foundation_depth_m']:.2f} m below bed")
    print(f"  Margin          = {r['margin_m']:.2f} m  -> risk: {r['risk']}")

    mc = monte_carlo(p)
    print(f"\nMonte Carlo (n={mc['n']}, seed={mc['seed']}): "
          f"P(total scour > foundation) = {mc['p_exceed']:.1%}, "
          f"margin p10/p50/p90 = {mc['margin_p10_m']:.2f} / "
          f"{mc['margin_p50_m']:.2f} / {mc['margin_p90_m']:.2f} m, "
          f"risk: {mc['risk']}")

    print("\nSensitivity (margin swing, largest first):")
    for row in sensitivity(p):
        print(f"  {row['factor']:<32} margin "
              f"{row['margin_low_m']:.2f} .. {row['margin_high_m']:.2f} m "
              f"(swing {row['swing_m']:.2f} m)")

    print("\nInterventions ranked by margin gain per lakh taka "
          "(illustrative costs):")
    for row in interventions(p):
        print(f"  {row['intervention']:<52} gain "
              f"{row['margin_gain_m']:.2f} m, cost "
              f"{row['cost_lakh_taka']:.0f} lakh, "
              f"{row['gain_per_lakh_m']:.3f} m/lakh")

    try:
        portfolio = rank_portfolio(load_synthetic_portfolio())
    except FileNotFoundError:
        portfolio = []
    if portfolio:
        print("\nSynthetic portfolio ranking (SYNTHETIC data, worst first):")
        for row in portfolio:
            print(f"  {row['name']:<28} ys={row['ys_m']:.2f} m  "
                  f"total={row['total_scour_m']:.2f} m  "
                  f"margin={row['margin_m']:.2f} m  {row['risk']}")


if __name__ == "__main__":
    main()
