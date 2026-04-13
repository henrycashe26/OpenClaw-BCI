import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  buildContext,
  buildContextFromState,
  deriveLLMConfig,
  STALE_THRESHOLD_MS,
} from "../src/index.js";
import type { BCIStateResponse, BCIState } from "../src/index.js";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function makeStateResponse(overrides: Partial<BCIStateResponse> = {}): BCIStateResponse {
  return {
    available: true,
    timestamp_unix_ms: Date.now(),
    bci_state: {
      timestamp_unix_ms: Date.now(),
      session_id: "test-session",
      device_id: "synthetic-0",
      state: { primary: "focused", confidence: 0.85 },
      scores: { attention: 0.8, relaxation: 0.2, cognitive_load: 0.6 },
      signal_quality: 0.9,
      staleness_ms: 100,
      natural_language_summary:
        "User brain state: FOCUSED (confidence: 0.85, attention: 0.80, relaxation: 0.20, signal quality: good)",
    },
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// buildContext
// ---------------------------------------------------------------------------

describe("buildContext", () => {
  it("returns natural_language_summary when state is available and fresh", () => {
    const resp = makeStateResponse();
    const ctx = buildContext(resp);
    expect(ctx).toContain("FOCUSED");
    expect(ctx).not.toContain("WARNING");
  });

  it("prepends staleness warning when staleness_ms > threshold", () => {
    const resp = makeStateResponse({
      bci_state: {
        ...makeStateResponse().bci_state!,
        staleness_ms: STALE_THRESHOLD_MS + 1000,
      },
    });
    const ctx = buildContext(resp);
    expect(ctx).toContain("WARNING");
    expect(ctx).toContain("stale");
    expect(ctx).toContain("FOCUSED");
  });

  it("returns device-not-connected when available is false", () => {
    const resp = makeStateResponse({ available: false, bci_state: undefined });
    const ctx = buildContext(resp);
    expect(ctx).toBe("BCI: device not connected");
  });

  it("returns device-not-connected when bci_state is missing", () => {
    const resp: BCIStateResponse = {
      available: true,
      timestamp_unix_ms: Date.now(),
    };
    const ctx = buildContext(resp);
    expect(ctx).toBe("BCI: device not connected");
  });
});

// ---------------------------------------------------------------------------
// fetch integration (mock global fetch)
// ---------------------------------------------------------------------------

describe("before_prompt_build hook behavior", () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it("returns summary on successful fetch", async () => {
    const resp = makeStateResponse();
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: () => Promise.resolve(resp),
    });

    // Simulate what the hook does
    const { fetchState } = await import("../src/index.js");
    const data = await fetchState("http://127.0.0.1:7680");
    const ctx = buildContext(data);
    expect(ctx).toContain("FOCUSED");
  });

  it("throws on network failure (hook catches this)", async () => {
    globalThis.fetch = vi.fn().mockRejectedValue(new Error("ECONNREFUSED"));

    const { fetchState } = await import("../src/index.js");
    await expect(fetchState("http://127.0.0.1:7680")).rejects.toThrow("ECONNREFUSED");
  });

  it("throws on non-ok HTTP status", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 503,
      json: () => Promise.resolve({}),
    });

    const { fetchState } = await import("../src/index.js");
    await expect(fetchState("http://127.0.0.1:7680")).rejects.toThrow("HTTP 503");
  });
});

// ---------------------------------------------------------------------------
// Pause / Resume events
// ---------------------------------------------------------------------------

function makeBaseBCIState(overrides: Partial<BCIState> = {}): BCIState {
  return {
    timestamp_unix_ms: Date.now(),
    session_id: "test-session",
    device_id: "synthetic-0",
    state: { primary: "focused", confidence: 0.85 },
    scores: { attention: 0.8, relaxation: 0.2, cognitive_load: 0.6 },
    signal_quality: 0.9,
    staleness_ms: 100,
    natural_language_summary:
      "User brain state: FOCUSED (confidence: 0.85, attention: 0.80, relaxation: 0.20, signal quality: good)",
    ...overrides,
  };
}

describe("buildContext with pause events", () => {
  it("prepends deliberate pause message when pause_event is deliberate", () => {
    const resp = makeStateResponse({
      bci_state: makeBaseBCIState({
        pause_event: {
          pause_type: "deliberate",
          trigger: "jaw_clench",
          confidence: 0.95,
          timestamp_unix_ms: Date.now(),
          recommended_action: "pause",
        },
      }),
    });
    const ctx = buildContext(resp);
    expect(ctx).toContain("[PAUSE: User deliberately paused via brain signal (jaw clench). Wait for resume before continuing.]");
    expect(ctx).toContain("FOCUSED");
  });

  it("prepends drowsiness notice when trigger is drowsiness", () => {
    const resp = makeStateResponse({
      bci_state: makeBaseBCIState({
        pause_event: {
          pause_type: "automatic",
          trigger: "drowsiness",
          confidence: 0.8,
          timestamp_unix_ms: Date.now(),
          recommended_action: "slow_down",
        },
      }),
    });
    const ctx = buildContext(resp);
    expect(ctx).toContain("[NOTICE: User appears drowsy. Keep responses very brief. Consider suggesting a break.]");
    expect(ctx).toContain("FOCUSED");
  });

  it("prepends headset removed notice when trigger is headset_removed", () => {
    const resp = makeStateResponse({
      bci_state: makeBaseBCIState({
        pause_event: {
          pause_type: "automatic",
          trigger: "headset_removed",
          confidence: 1.0,
          timestamp_unix_ms: Date.now(),
          recommended_action: "stop",
        },
      }),
    });
    const ctx = buildContext(resp);
    expect(ctx).toContain("[NOTICE: BCI headset was removed. Ignore brain state data.]");
  });

  it("prepends resume message when resume_event is present", () => {
    const resp = makeStateResponse({
      bci_state: makeBaseBCIState({
        resume_event: {
          timestamp_unix_ms: Date.now(),
          reason: "jaw_clench_release",
        },
      }),
    });
    const ctx = buildContext(resp);
    expect(ctx).toContain("[RESUMED: User has resumed. Continue normally.]");
    expect(ctx).toContain("FOCUSED");
  });

  it("does not prepend pause or resume messages when neither event is present", () => {
    const resp = makeStateResponse();
    const ctx = buildContext(resp);
    expect(ctx).not.toContain("[PAUSE:");
    expect(ctx).not.toContain("[NOTICE:");
    expect(ctx).not.toContain("[RESUMED:");
    expect(ctx).toContain("FOCUSED");
  });
});

describe("buildContextFromState with pause events", () => {
  it("prepends deliberate pause message", () => {
    const state = makeBaseBCIState({
      pause_event: {
        pause_type: "deliberate",
        trigger: "jaw_clench",
        confidence: 0.95,
        timestamp_unix_ms: Date.now(),
        recommended_action: "pause",
      },
    });
    const ctx = buildContextFromState(state);
    expect(ctx).toContain("[PAUSE: User deliberately paused via brain signal (jaw clench). Wait for resume before continuing.]");
  });

  it("prepends drowsiness notice", () => {
    const state = makeBaseBCIState({
      pause_event: {
        pause_type: "automatic",
        trigger: "drowsiness",
        confidence: 0.8,
        timestamp_unix_ms: Date.now(),
        recommended_action: "slow_down",
      },
    });
    const ctx = buildContextFromState(state);
    expect(ctx).toContain("[NOTICE: User appears drowsy. Keep responses very brief. Consider suggesting a break.]");
  });

  it("prepends resume message", () => {
    const state = makeBaseBCIState({
      resume_event: {
        timestamp_unix_ms: Date.now(),
        reason: "user_action",
      },
    });
    const ctx = buildContextFromState(state);
    expect(ctx).toContain("[RESUMED: User has resumed. Continue normally.]");
  });
});

// ---------------------------------------------------------------------------
// deriveLLMConfig: adaptive temperature + length
// ---------------------------------------------------------------------------

describe("deriveLLMConfig", () => {
  it("maps focused state to low temperature", () => {
    const state = makeBaseBCIState({
      state: { primary: "focused", confidence: 0.9 },
      scores: { attention: 0.8, relaxation: 0.4, cognitive_load: 0.4 },
    });
    const cfg = deriveLLMConfig(state);
    expect(cfg.temperature).toBeLessThan(0.4);
  });

  it("maps relaxed state to higher temperature", () => {
    const state = makeBaseBCIState({
      state: { primary: "relaxed", confidence: 0.8 },
      scores: { attention: 0.3, relaxation: 0.8, cognitive_load: 0.2 },
    });
    const cfg = deriveLLMConfig(state);
    expect(cfg.temperature).toBeGreaterThan(0.6);
  });

  it("maps stressed state to very low temperature", () => {
    const state = makeBaseBCIState({
      state: { primary: "stressed", confidence: 0.85 },
      scores: { attention: 0.5, relaxation: 0.1, cognitive_load: 0.85 },
    });
    const cfg = deriveLLMConfig(state);
    expect(cfg.temperature).toBeLessThanOrEqual(0.2);
  });

  it("maps unknown state to neutral temperature", () => {
    const state = makeBaseBCIState({
      state: { primary: "unknown", confidence: 0.0 },
    });
    const cfg = deriveLLMConfig(state);
    expect(cfg.temperature).toBeGreaterThanOrEqual(0.4);
    expect(cfg.temperature).toBeLessThanOrEqual(0.6);
  });

  it("returns brief length category when cognitive load is high", () => {
    const state = makeBaseBCIState({
      scores: { attention: 0.5, relaxation: 0.3, cognitive_load: 0.85 },
    });
    const cfg = deriveLLMConfig(state);
    expect(cfg.maxLengthCategory).toBe("brief");
    expect(cfg.directives.some((d) => /cognitive load/i.test(d))).toBe(true);
  });

  it("returns full length category when cognitive load is low", () => {
    const state = makeBaseBCIState({
      scores: { attention: 0.6, relaxation: 0.5, cognitive_load: 0.2 },
    });
    const cfg = deriveLLMConfig(state);
    expect(cfg.maxLengthCategory).toBe("full");
  });

  it("returns normal length category when cognitive load is moderate", () => {
    const state = makeBaseBCIState({
      scores: { attention: 0.6, relaxation: 0.5, cognitive_load: 0.5 },
    });
    const cfg = deriveLLMConfig(state);
    expect(cfg.maxLengthCategory).toBe("normal");
  });

  it("handles missing scores gracefully", () => {
    const state: BCIState = {
      timestamp_unix_ms: Date.now(),
      session_id: "t",
      device_id: "d",
      state: { primary: "focused", confidence: 0.7 },
      scores: {},
      signal_quality: 0.8,
      natural_language_summary: "",
    };
    const cfg = deriveLLMConfig(state);
    expect(cfg.temperature).toBeGreaterThan(0);
    expect(cfg.temperature).toBeLessThan(1);
    expect(["brief", "normal", "full"]).toContain(cfg.maxLengthCategory);
  });

  it("temperature is always in [0, 1]", () => {
    const primaries = ["focused", "relaxed", "stressed", "drowsy", "meditative", "active", "unknown"];
    for (const primary of primaries) {
      const state = makeBaseBCIState({
        state: { primary, confidence: 0.8 },
      });
      const cfg = deriveLLMConfig(state);
      expect(cfg.temperature).toBeGreaterThanOrEqual(0);
      expect(cfg.temperature).toBeLessThanOrEqual(1);
    }
  });

  it("returns directives array (may be empty)", () => {
    const state = makeBaseBCIState({
      scores: { attention: 0.6, relaxation: 0.5, cognitive_load: 0.2 },
    });
    const cfg = deriveLLMConfig(state);
    expect(Array.isArray(cfg.directives)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Environment variable config
// ---------------------------------------------------------------------------

describe("getBaseUrl", () => {
  const originalEnv = process.env.BCI_STATE_SERVER_URL;

  afterEach(() => {
    if (originalEnv === undefined) {
      delete process.env.BCI_STATE_SERVER_URL;
    } else {
      process.env.BCI_STATE_SERVER_URL = originalEnv;
    }
  });

  it("returns default URL when env var is not set", async () => {
    delete process.env.BCI_STATE_SERVER_URL;
    const { getBaseUrl } = await import("../src/index.js");
    expect(getBaseUrl()).toBe("http://127.0.0.1:7680");
  });

  it("returns custom URL from env var", async () => {
    process.env.BCI_STATE_SERVER_URL = "http://10.0.0.5:9000";
    const { getBaseUrl } = await import("../src/index.js");
    expect(getBaseUrl()).toBe("http://10.0.0.5:9000");
  });
});
