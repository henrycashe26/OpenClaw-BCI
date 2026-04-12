# openclaw-bci-plugin

OpenClaw plugin that injects real-time brain-computer interface (BCI) state into the LLM's context before every AI turn.

## What it does

- **`before_prompt_build` hook** -- fetches current brain state from the BCI state server (`GET /state`) and injects a one-line summary via `prependSystemContext`. Also surfaces pause/resume events (jaw clench, drowsiness, headset removal).
- **`bci.status` tool** -- returns the full BCI state JSON for detailed inspection when the agent asks about brain state.

The plugin degrades gracefully: if the state server is unreachable, stale, or the device isn't connected, it injects a clear warning instead of failing the prompt build.

## Installation

This plugin requires the companion **BCI signal processor** to be running (see the main repository README). Then:

```bash
# From your OpenClaw plugins directory
cd ~/.openclaw/plugins
git clone https://github.com/henrycashe26/OpenClaw-BCI.git
cd OpenClaw-BCI/openclaw-plugin
npm install
npm run build
```

Or install as a local path dependency in your OpenClaw config.

## Configuration

In your OpenClaw config:

```json
{
  "plugins": {
    "entries": {
      "bci": {
        "enabled": true,
        "config": {
          "BCI_STATE_SERVER_URL": "http://127.0.0.1:7680",
          "BCI_USE_WEBSOCKET": false
        }
      }
    }
  }
}
```

| Key | Default | Description |
| --- | --- | --- |
| `BCI_STATE_SERVER_URL` | `http://127.0.0.1:7680` | HTTP base URL of the BCI signal processor |
| `BCI_USE_WEBSOCKET` | `false` | Use persistent WebSocket streaming instead of per-turn HTTP polling |

Environment variables with the same names also work.

## Skill file

The `skill/SKILL.md` in the main repository tells the agent how to interpret the injected BCI state (what each primary state means, when to adapt responses, what to ignore under low signal quality). Copy it to your OpenClaw skills directory:

```bash
cp skill/SKILL.md ~/.openclaw/skills/bci-brain-state.md
```

## How the context is injected

On every `before_prompt_build`, the hook returns something like:

```
User brain state: FOCUSED (confidence: 0.82, attention: 0.79, relaxation: 0.23, signal quality: good)
```

When a pause event fires, the summary is prefixed with a directive the agent should follow:

```
[PAUSE: User deliberately paused via brain signal (jaw clench). Wait for resume before continuing.] User brain state: ...
```

See `skill/SKILL.md` for the full list of directives and how the agent should respond.

## Testing

```bash
npm test           # run test suite once
npm run test:watch # watch mode
```

The test suite covers:
- `buildContext()` with and without stale data
- `fetchState()` with mocked network failures
- Pause/resume event handling
- Environment variable configuration

## License

GPL-3.0-or-later. See the main repository LICENSE.
