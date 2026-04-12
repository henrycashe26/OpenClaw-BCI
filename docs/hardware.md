# Hardware Compatibility

OpenClaw-BCI uses [BrainFlow](https://brainflow.org/) as its data acquisition layer, which supports 200+ EEG/biosensor boards. The table below documents which boards have been tested with OpenClaw-BCI specifically.

## Tested Boards

| Board | BrainFlow ID | Channels | Sample Rate | Status | Notes |
| --- | --- | --- | --- | --- | --- |
| Synthetic Board | `-1` | 8 EEG | 250 Hz | Fully tested | Default, no hardware required. Use `--synthetic` flag. |
| Galea | `11` | EEG + EMG + EDA + PPG | 250-1000 Hz | Architecture target | Intended primary hardware; requires Galea drivers. |

## Untested but Supported (via BrainFlow)

Any board supported by BrainFlow should work by passing `--board-id <id>` on startup. The following boards are documented by BrainFlow but have not been explicitly validated with OpenClaw-BCI:

- **OpenBCI Cyton** (`0`) -- 8-channel, 250 Hz, ~$500
- **OpenBCI Ganglion** (`1`) -- 4-channel, 200 Hz, ~$200
- **OpenBCI Cyton Daisy** (`2`) -- 16-channel, 125 Hz
- **Muse 2** (`22`) -- 4-channel, 256 Hz (via Bluetooth)
- **Muse S** (`21`) -- 4-channel, 256 Hz
- **Unicorn** (`8`) -- 8-channel, 250 Hz
- **NeuroSity Crown** (`23`) -- 8-channel, 256 Hz

See the full board list in the [BrainFlow documentation](https://brainflow.readthedocs.io/en/stable/SupportedBoards.html).

## Running with Non-Synthetic Hardware

```bash
# Start with a specific BrainFlow board ID
python -m src --board-id 0   # OpenBCI Cyton

# Via Docker
docker compose run -e BCI_BOARD_ID=0 bci-signal-processor
```

## Signal Quality Expectations

Different headsets produce different signal quality. The `signal_quality` field (0-1) in `/state` responses is computed from signal variance and artifact detection. Rough baselines:

| Headset Class | Typical signal_quality | Notes |
| --- | --- | --- |
| Research-grade (Galea, OpenBCI with gel) | 0.7-0.95 | Clean bandpower estimates, reliable classification |
| Consumer wet electrodes | 0.5-0.8 | Usable, may need impedance check |
| Consumer dry electrodes (Muse, Crown) | 0.3-0.7 | Higher artifact rates, especially at frontal sites |
| No contact / poor placement | 0-0.3 | State reported as `unknown`, data should be ignored |

## Troubleshooting

### Device not detected

- Ensure drivers are installed (check BrainFlow per-board setup docs)
- Check USB/Bluetooth permissions (Linux users may need `dialout` group)
- Try BrainFlow's `brainflow_get_board_descr` to validate installation

### Noisy signals

- Check electrode contact and impedance
- Re-apply conductive gel or saline (wet electrodes)
- Reduce mains interference (unplug laptop chargers during recording)
- Ensure subject is not near strong EM sources

### High artifact_probability

- The DSP pipeline automatically flags windows with NaN/Inf or out-of-range values
- Persistent high artifact usually indicates jaw clenching, blinking, or headset movement
- The pause detector treats these as potential pause signals

## Contributing Hardware Reports

If you've successfully run OpenClaw-BCI with a board not in the "Tested" list, please open an issue or PR documenting:

- Board name and BrainFlow ID
- Sample rate and channel count used
- Observed signal_quality ranges
- Any setup quirks
