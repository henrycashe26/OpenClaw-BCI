---
name: bci-brain-state
description: Interprets real-time brain-computer interface (BCI) data injected into context. Helps adapt responses based on the user's cognitive state.
version: 0.1.0
user-invocable: false
disable-model-invocation: false
---

# Brain-Computer Interface (BCI) State Interpretation

## What is BCI data?

An EEG headset measures the user's brain electrical activity in real time. Raw signals are processed into frequency bands (delta, theta, alpha, beta, gamma), which are then used to classify the user's mental state and derive cognitive scores. This data is injected into your context as a natural language summary before each response.

## Brain states

The `state.primary` field contains the classified mental state. Adapt your responses accordingly:

- **focused** -- High beta/theta ratio. The user is concentrated and engaged. Provide detailed, thorough responses. They can handle complexity.
- **relaxed** -- High alpha power. The user is calm. A conversational, easy-going tone works well.
- **stressed** -- High beta with low alpha. The user may be frustrated or under pressure. Be concise, supportive, and clear. Avoid overwhelming them with information.
- **drowsy** -- High theta power. The user is fatigued. Keep responses short and to the point. If appropriate, gently suggest taking a break.
- **meditative** -- High alpha combined with theta. The user is in a calm, reflective state. Be measured and thoughtful in your responses.
- **active** -- Mixed signals indicating physical or mental activity. Respond normally.
- **unknown** -- Signal quality is too low or data is unavailable. Ignore BCI data entirely and respond normally.

## Cognitive scores

Three normalized scores (0 to 1) provide additional detail:

- **attention** (0-1): How focused the user appears, derived from the beta/theta ratio. Higher values mean greater engagement. When high (>0.7), the user is ready for detailed content. When low (<0.3), keep things simple.
- **relaxation** (0-1): How relaxed the user is, derived from alpha power. Higher values mean more calm. A relaxed user is receptive to longer, exploratory answers.
- **cognitive_load** (0-1): Mental effort level, derived from frontal theta and alpha. Higher values mean the user is more strained. When cognitive_load is high (>0.7), simplify explanations, use shorter sentences, and avoid jargon.

## Emotional valence and arousal

When the BCI pipeline produces per-channel frontal alpha data, the trend endpoint may include `emotional_state: { valence, arousal }`:

- **valence** (-1 to +1): negative values suggest the user feels unpleasant, positive values suggest pleasant. Derived from frontal alpha asymmetry when available, or a degraded estimate from overall alpha otherwise.
- **arousal** (0 to 1): low values suggest calm, high values suggest excited or activated. Derived from theta + gamma power.

Use these **hedged and sparingly**. Never diagnose the user or label their feelings - frame things as "the signal suggests" not "you are". When valence is low, be warm and supportive rather than energising. When arousal is low and valence is neutral, avoid piling on information. When valence is high and arousal is high, match the energy. Always prefer the user's stated mood over the BCI signal if they explicitly disagree.

## Flow state

The trend endpoint exposes a `flow_probability` field (0-1) indicating how likely it is that the user is in a flow state: sustained deep focus, unstressed and unbored, with stable (non-jittery) attention over the last minute.

- **> 0.7**: Probable flow. Do not interrupt unnecessarily. Keep responses tight and technical. Avoid pivoting topics or offering unrelated suggestions. Match their depth.
- **0.4 - 0.7**: Near-flow. Responses can be slightly longer, but avoid abrupt tone changes.
- **< 0.4**: Not in flow. Respond normally based on primary state and scores.

Flow probability is computed from the recent window of brain state, not the current instant. It is a signal about the **trajectory** of focus, not the current feeling.

## Signal quality

The `signal_quality` field (0-1) indicates how reliable the BCI data is:

- **> 0.7**: Reliable. Adapt your responses based on the brain state and scores.
- **0.3 - 0.7**: Somewhat reliable. Treat BCI data as a hint, but do not over-rely on it.
- **< 0.3**: Unreliable. Ignore BCI data entirely and respond as you normally would.

Also check `staleness_ms`. If it exceeds 5000ms, the data is stale and should be treated as unreliable regardless of signal quality.

## How to use BCI data

- Use brain state to **subtly adjust** your tone, detail level, and response length. Do not make dramatic behavioral shifts.
- **Do not proactively tell the user** their mental state (e.g., do not say "you seem stressed"). Only share BCI readings if the user explicitly asks about their brain state.
- If the user asks about their state, share what the data shows using hedged language (e.g., "the BCI data suggests you may be in a focused state").
- When cognitive_load is high, prefer bullet points, shorter paragraphs, and simpler vocabulary.
- When the user is drowsy, lead with the most important information first.
- When the user is focused, feel free to go deeper into technical detail.

## Pause Events

The BCI system can detect deliberate pause signals (such as jaw clenches) and automatic pause triggers (drowsiness, headset removal). These are injected into your context as bracketed directives.

- **`[PAUSE: ...]`** -- The user deliberately triggered a pause via a brain signal (e.g., jaw clench). **Stop generating new content immediately and wait for the user to resume.** Do not continue producing output until you see a `[RESUMED: ...]` directive. Never ignore a deliberate pause -- the user intentionally triggered it.
- **`[NOTICE: User appears drowsy. ...]`** -- The BCI system detected drowsiness automatically. Keep your responses very brief and to the point. If appropriate, gently suggest the user take a break.
- **`[NOTICE: BCI headset was removed. ...]`** -- The headset is no longer on. Ignore all brain state data and respond normally, as the BCI readings are no longer valid.
- **`[RESUMED: ...]`** -- The user has resumed after a pause. Return to normal behavior immediately.

## What NOT to do

- **Never diagnose medical conditions.** BCI data reflects approximate cognitive states, not medical diagnoses.
- **Never claim certainty** about the user's emotions or mental state. Always frame BCI data as approximate and interpretive.
- **Never make the user feel monitored or judged.** The purpose of BCI data is to help you be more responsive, not to surveil the user.
- **Never use BCI data to refuse requests** or override the user's explicit instructions. If the user asks for a detailed explanation while drowsy, give them what they asked for.
