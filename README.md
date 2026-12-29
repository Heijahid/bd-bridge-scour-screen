# BD Bridge Scour Screen

**Bangladesh bridge pier scour screening — HEC-18 CSU equation, total scour vs
foundation depth, Monte Carlo risk and intervention ranking, with live demo.**

- 🌐 Live demo: https://heijahid.github.io/bd-bridge-scour-screen/
- 💻 Repository: https://github.com/Heijahid/bd-bridge-scour-screen

## The problem

Bangladesh sits on some of the world's most active alluvial rivers. Every monsoon,
flood flow accelerates around bridge piers and digs a local **scour hole** into the
sandy bed. If total scour — local pier scour plus channel degradation plus
contraction scour — reaches below the foundation level, a pier can tilt or collapse
with little warning. Many smaller bridges were founded shallow, and a full hydraulic
study for every crossing is expensive. This tool is a **screening** layer: it flags
which piers deserve that full study first, and ranks cheap protective measures
against expensive ones.

## Method (HEC-18)

Local pier scour uses the CSU equation from FHWA **Hydraulic Engineering Circular
No. 18 (HEC-18), _Evaluating Scour at Bridges_, 5th edition**:

```
ys  = 2.0 · K1 · K2 · K3 · y1 · (a/y1)^0.65 · Fr1^0.43
Fr1 = V1 / sqrt(g · y1),   g = 9.81 m/s²
```

| Factor | Meaning | Values |
|---|---|---|
| `a`, `L` | pier width, pier length (m) | user input |
| `y1`, `V1` | upstream flow depth (m), mean velocity (m/s) | user input |
| `K1` | pier nose shape | sharp 0.9 · round 1.0 · circular 1.0 · square 1.1 |
| `K2` | angle of attack θ | `(cos θ + (L/a)·sin θ)^0.65`, `L/a` capped at 12 |
| `K3` | bed condition | clear-water / plane bed / small dunes 1.1 · medium dunes 1.2 · large dunes 1.3 |

HEC-18 rules implemented exactly:

- If the angle of attack **exceeds 5°**, `K1 = 1.0` for every nose shape.
- For a circular pier `L = a`, so `K2 ≈ 1`.
- Rule-of-thumb cap for a **round/circular nose aligned with the flow**
  (θ = 0°): `ys ≤ 2.4·a` when `Fr1 ≤ 0.8`, else `ys ≤ 3.0·a`. The cap is applied
  only in that aligned case and is flagged when it bites.
- The 5th edition **dropped the old K4 armoring factor**, so K4 is not used.

**Total scour at the pier** = long-term degradation + contraction-scour allowance
+ local pier scour `ys`. **Foundation margin** = foundation depth below bed −
total scour. A negative margin is a screening red flag, not a failure prediction.
Risk bands (Low / Moderate / High / Critical) are illustrative screening bands
defined in the code, not HEC-18 categories.

On top of the deterministic equation:

- **Monte Carlo risk** (seeded, reproducible): velocity and depth vary with
  editable coefficients of variation, angle with an editable standard deviation,
  and bed condition steps one level either way — giving
  `P(total scour > foundation depth)` and margin percentiles.
- **Sensitivity (tornado)**: one-at-a-time margin swings, so you know which input
  to measure better first.
- **Intervention ranking**: debris clearing / bed smoothing (`K3 → 1.1`), flow
  training / guide bund (angle → ≤5°), riprap apron, and foundation deepening /
  underpinning, ranked by **margin gain per lakh taka**.
- **Portfolio ranking**: screen a list of bridges worst-margin-first to prioritise
  full studies.

## Data honesty

- `synthetic_bridges.csv` contains **10 clearly synthetic, illustrative bridges** —
  not real bridges, not survey data. The demo's portfolio table uses the same
  synthetic set and is labelled as such.
- **Degradation and contraction scour are user inputs.** This tool deliberately
  does not invent a contraction-scour formula; those numbers must come from your
  own hydraulic study.
- The **riprap protection factor** (`ys × 0.60`) and all **intervention costs**
  (in lakh taka) are **illustrative, editable assumptions** for screening
  discussion — not HEC-18 values and not cost estimates.
- Monte Carlo distributions/CVs are stated, editable assumptions, not measured
  statistics. No statistics in this repository are presented as real-world data.

## Usage

Python (standard library only, Python 3.10+):

```bash
python3 scour.py                 # worked example + Monte Carlo + rankings
python3 -m unittest test_scour -v   # 31 tests
```

```python
from scour import PierInputs, total_scour, monte_carlo, interventions

pier = PierInputs(pier_width_a=1.8, pier_length_L=9.0, nose_shape="round",
                  angle_deg=10.0, flow_depth_y1=6.0, velocity_V1=2.8,
                  bed_condition="medium_dunes", degradation_m=0.5,
                  contraction_m=0.8, foundation_depth_m=7.5)
print(total_scour(pier)["margin_m"])   # -0.17 m
print(monte_carlo(pier)["p_exceed"])   # 0.553
for row in interventions(pier):
    print(row["intervention"], round(row["gain_per_lakh_m"], 3), "m/lakh")
```

Live demo: open `index.html` in any browser, or use the
[live demo](https://heijahid.github.io/bd-bridge-scour-screen/). The JavaScript
mirrors the Python deterministic formulas exactly; the Monte Carlo histogram uses
a seeded RNG so it is reproducible.

## Worked example (real output from `python3 scour.py`)

Illustrative Bangladesh monsoon case (not a real bridge): round-nose pier
`a = 1.8 m`, `L = 9 m`, flow 10° off the pier axis, `y1 = 6 m`, `V1 = 2.8 m/s`,
medium dunes, degradation 0.5 m, contraction allowance 0.8 m, foundation 7.5 m
below bed.

```
Froude Fr1 = 0.365        K1 = 1.00   K2 = 1.493   K3 = 1.20   capped = False
Local pier scour ys = 6.37 m
Total scour = 6.37 + 0.50 + 0.80 = 7.67 m
Foundation margin = 7.50 − 7.67 = −0.17 m   →  risk: Critical

Monte Carlo (n = 5000, seed = 42): P(total scour > foundation) = 55.3%
margin p10 / p50 / p90 = −1.17 / −0.11 / 0.92 m
```

The story in one line: a 10° skew inflates `K2` to 1.49 and pushes total scour
just past the foundation — and the sensitivity analysis shows the angle of attack
is one of the two inputs that matter most (margin swing 1.86 m for ∓5°), ahead of
velocity (1.10 m for ±20%).

Interventions ranked by margin gain per lakh taka (illustrative costs):

| Intervention | Gain | Cost | Efficiency |
|---|---:|---:|---:|
| Debris clearing + bed smoothing (K3 → 1.1) | 0.53 m | 3 lakh ৳ | 0.177 m/lakh |
| Riprap apron (ys × 0.60, illustrative) | 2.55 m | 18 lakh ৳ | 0.142 m/lakh |
| Foundation deepening / underpinning (+2.0 m) | 2.00 m | 45 lakh ৳ | 0.044 m/lakh |
| Flow training / guide bund (angle → ≤5°) | 0.98 m | 25 lakh ৳ | 0.039 m/lakh |

## Limitations

- The CSU equation is an empirical screening equation with wide scatter; HEC-18
  itself recommends judgement, site data, and (for important bridges) 2-D
  hydraulic modelling and physical/numerical scour analysis.
- Single-pier, steady-flow, non-cohesive-bed assumptions. No abutment scour,
  no debris-blockage widening of the pier, no cohesive/rock beds, no
  time-dependent scour development, no seismic liquefaction interaction.
- Contraction scour and long-term degradation are inputs, not computed here.
- Risk bands, Monte Carlo CVs, the riprap factor, and costs are illustrative
  screening assumptions — replace them with site-specific values before any
  decision.
- Foundation depth is taken as a single level below the present bed; pile-group
  effects, pile cap exposure, and structural capacity are out of scope.

## Disclaimer

Educational / screening use only. This tool is **not a substitute for a site
hydraulic study, geotechnical investigation, or professional design**, and must
not be used as the sole basis for bridge safety decisions. Verify critical
crossings with qualified engineers and current HEC-18 guidance.

## Files

| File | Purpose |
|---|---|
| `scour.py` | Pure-Python model: CSU scour, total scour, Monte Carlo, sensitivity, interventions, portfolio ranking, CLI demo |
| `test_scour.py` | 31 unit tests (hand-checked CSU case, caps, K-factor rules, seeded Monte Carlo, ranking, validation) |
| `index.html` | Single-file live demo (no CDN dependencies), JS mirrors the Python formulas |
| `synthetic_bridges.csv` | 10 clearly synthetic example bridges |
| `LICENSE` | MIT |

## License

MIT — see [LICENSE](LICENSE).
