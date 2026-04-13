"""Flow state detection.

Flow is the cognitive state of effortless deep focus: the user is
engaged, unstressed, not overloaded, and their focus is sustained
(not fluctuating). It is not a primary classifier state - you can
be "focused" without being in flow, or "meditative" while approaching
it. Flow is computed as a probability in [0, 1] from the four
ingredient dimensions and exposed alongside the regular brain state.

Heuristic v1 (this module):
    - attention drives the ceiling: no attention = no flow
    - moderate relaxation (~0.5) is ideal - too low means stress,
      too high means boredom
    - low cognitive load preferred (not overloaded)
    - low attention variance means focus is sustained, not flapping

Future v2 could incorporate frontomedial theta power as a positive
signal (classic EEG flow signature) once per-channel features are
available. Tracked in the roadmap.
"""

from __future__ import annotations


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def compute_flow_probability(
    attention: float,
    relaxation: float,
    cognitive_load: float,
    attention_variance: float,
) -> float:
    """Estimate the probability that the user is in a flow state.

    Args:
        attention: Current attention score in [0, 1]. Gates the result:
            low attention always yields low flow regardless of other inputs.
        relaxation: Current relaxation score in [0, 1]. Rewarded when
            near 0.5 (neither stressed nor checked out).
        cognitive_load: Current cognitive load in [0, 1]. Rewarded when
            moderate-to-low; overload sharply reduces flow.
        attention_variance: Variance of attention over a recent window
            (typically 60s). Lower is better - sustained attention is
            a defining feature of flow.

    Returns:
        A float in [0, 1]. Values above ~0.7 indicate probable flow.
    """
    attention = _clip(attention)
    relaxation = _clip(relaxation)
    cognitive_load = _clip(cognitive_load)
    # Variance can exceed 1 in pathological cases; cap for the gate.
    attention_variance = _clip(attention_variance)

    # Attention ceiling: 0 until 0.5, linear to 1.0 at 0.9
    if attention < 0.5:
        attention_component = 0.0
    else:
        attention_component = _clip((attention - 0.5) / 0.4)

    # Relaxation reward: peaks at 0.5, drops off toward 0 and 1
    relaxation_component = _clip(1.0 - abs(relaxation - 0.5) * 2.0)

    # Load penalty: full reward at 0, zero at 0.75+
    load_component = _clip(1.0 - cognitive_load / 0.75)

    # Stability reward: full at 0 variance, zero at 0.1+
    stability_component = _clip(1.0 - attention_variance / 0.1)

    # Attention gates everything. Without attention, no flow at all.
    # The supporting score weights sustained focus and moderate state
    # highest - stability matters more than exact load level.
    supporting_score = (
        0.40 * relaxation_component
        + 0.20 * load_component
        + 0.40 * stability_component
    )

    flow = attention_component * supporting_score
    return _clip(float(flow))
