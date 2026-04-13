# ADR 0002: Heuristic classifier by default, ML as opt-in

**Status:** Accepted
**Date:** 2026-04-12

## Context

Brain state classification can be done two ways:

1. **Heuristic** -- threshold-based rules over band power ratios (e.g. "high beta/theta = focused")
2. **Machine learning** -- train a classifier on labeled sessions, apply it at inference time

Both approaches have merit. ML typically achieves higher accuracy when trained on in-distribution data. Heuristics are deterministic, transparent, and require no training data.

For a prototype that needs to work out of the box on a synthetic board with no prior recordings, the tradeoffs clearly favor the heuristic.

## Decision

Use the heuristic classifier as the default. Ship `train_model.py` as an opt-in feature (via the `[train]` extra) for users who want to train a Random Forest on their own recordings. Both classifiers implement the same `Classifier` protocol and are interchangeable at runtime via the `BCI_MODEL_PATH` environment variable.

## Consequences

**Positive:**

- **Zero-configuration default.** Users can plug in a BrainFlow synthetic board and see brain state classifications immediately.
- **Transparent logic.** Every classification decision is traceable to specific band-power thresholds. Users can tune them in `src/classifier.py`.
- **No training data requirement.** No chicken-and-egg problem where you need labeled sessions before you can classify anything.
- **Reproducible.** Same input always produces the same output. No model-version drift.

**Negative:**

- **Limited accuracy.** Heuristic rules miss subtle patterns an ML model would catch. For research use cases or high-stakes classification, a trained model is preferable.
- **Fixed state taxonomy.** The heuristic knows about 6 states (focused/relaxed/stressed/drowsy/meditative/active). Adding a new state requires code changes, not just retraining.

## Alternatives Considered

- **ML-only** -- rejected because it forces every user to collect training data before the system works at all.
- **Heuristic-only** -- rejected because it closes the door on users who have labeled recordings and want better accuracy.
- **Pluggable classifier interface** (chosen) -- both implementations satisfy `Classifier` protocol. Users can drop in their own classifier by implementing the same protocol.

## Follow-ups

- [ ] Document the band-power thresholds and the reasoning behind each one
- [ ] Benchmark the heuristic against a trained model on a public dataset (DEAP, SEED)
- [ ] Consider exporting the heuristic's decision boundary so users can debug unexpected classifications
