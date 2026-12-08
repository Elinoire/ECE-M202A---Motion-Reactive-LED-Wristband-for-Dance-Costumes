# Reproducing the results

Setup is in the Quick start of `README.md`. This file covers everything after it: reproducing the results, the data, the hardware, flashing, tuning, and troubleshooting.

Sections 1 to 6 run on a laptop from the recordings in `data/`, with no hardware. The evaluation scripts (`train.py`, `sim_latency.py`) are **replay and simulation** on recorded data, not measurements taken on the board. Hardware is only needed for sections 7 to 10.

## 1. Tested environment

| item | version |
|---|---|
| OS | macOS and Windows |
| Python | 3.11.0 |
| Python packages | numpy 2.4.6, pandas 3.1.0, scikit-learn 1.9.1, pyserial 3.5 (the versions we ran; `requirements.txt` does not pin them) |
| PlatformIO | PlatformIO IDE extension for VS Code; platform `nordicnrf52`; library `Arduino_BMI270_BMM150` |
| Hardware | Arduino Nano 33 BLE Sense Rev2, SparkFun APA102 strip, USB power bank |

No credentials, paid services, or special access are needed.

**Operating system differences.** On Windows, use `python` instead of `python3` in every command. Also on Windows: activate the environment with `venv\Scripts\activate`; on PowerShell use Tee-Object instead of tee; pass `--port COM3` (or your port) to `collect.py`, which only auto-detects macOS and Linux port names. On macOS, if Python or pip is very slow, the repo may be in an iCloud-synced folder.

## 2. Smoke test (about 1 minute)

```bash
mkdir -p results
python3 -c "import numpy, pandas, sklearn, serial; print('imports ok')"
ls data/*.csv | wc -l          # expect 60
python3 src/train/train.py | head -3
```

The first lines of `train.py` should read:

```
Computing features (including augmented copies)...
60 files | 12130 windows | 90 candidate features | classes: [... 'diagonal', 'push', 'rainbow', 'roll', 'still', 'sweep']
```

## 3. Reproduce the main results

| result | command | output | time |
|---|---|---|---|
| Leave-one-session-out accuracy and flicker for the four recipes, confusion pairs, weakest sessions, soft-vote sweep | `python3 src/train/train.py \| tee results/train_output.txt` | `results/train_output.txt` | about 42 s |
| Exported model (the shipped `+gravity+aug` recipe) | `python3 tools/export_model.py` | `src/model.h` | about 15 s |
| Simulated latency of the color and the official switch | `python3 tools/sim_latency.py --csv results/sim_trials.csv \| tee results/sim_latency_output.txt` | `results/sim_latency_output.txt`, `results/sim_trials.csv` | about 56 s |

Notes:
- `train.py` prints detailed diagnostics for the recipe with the best raw accuracy, which is `base+shape`, not the shipped `+gravity+aug`. The four recipes are within about 0.2 points.
- `sim_latency.py` must stay in `tools/`. It finds the repo root from its own path and imports `src/train/train.py`.

## 4. Expected output

From our run of `train.py`:

```
recipe                    LOSO  LOSO+soft  flips/min raw  -> soft
base+shape               0.988      0.999            8.3      0.3
+gravity                 0.986      0.999            9.1      0.3
+gravity+aug             0.987      0.999            8.1      0.3
+gravity+phase+aug       0.987      0.999            8.6      0.3
```

The shipped recipe is `+gravity+aug`: 98.7% raw accuracy on held-out sessions, 99.9% after the soft vote, and 8.1 to 0.3 label flips per minute during steady movement.

From our run of `sim_latency.py` (3600 simulated transitions, ms after a movement starts; 10th / median / 90th percentile):

| event | 10th | median | 90th |
|---|---|---|---|
| color target switches | 169 | 329 | 425 |
| color 90% of the way to the new color | 393 | 553 | 650 |
| official switch | 326 | 438 | 551 |

The color target was earlier than the official switch in 86% of trials. It briefly pointed at a wrong class in 20% of trials, and the official movement did in 2%. Results may differ slightly with other scikit-learn or NumPy versions.

## 5. Seeds, splits, and settings

- **Split:** leave-one-session-out. Each of the 10 sessions is held out once, and the model is trained on the other 9.
- **Seeds:** `SEED = 0` for the augmentation random generator, `random_state = 0` for the forest.
- **Windowing:** 30 samples (about 0.34 s) with a stride of 12 samples (about 0.135 s), at about 89 Hz.
- **Model:** random forest, 50 trees, depth 12, `min_samples_leaf = 2`, balanced class weights. 74 features with the shipped recipe.
- **Augmentation (`+aug` recipes):** 2 rotated copies per window, up to ±30° yaw and ±15° tilt.
- **Soft vote:** `SOFT_*` constants in `train.py`, which must equal the constants at the top of `src/main.cpp`.
- **Exclusions:** `EXCLUDE` in `train.py` is empty, so all 60 recordings are used.
- **Latency simulation:** splices the end of one movement onto the start of another within the same held-out session, for all 30 ordered pairs, at all 12 stride phases. The `COLOR_*` constants in `tools/sim_latency.py` must equal those in `main.cpp`.

## 6. Replay and simulation versus the physical device

| claim | how it was produced |
|---|---|
| Accuracy and flips per minute | Replay of recorded data (`train.py`), with the soft vote simulated in Python |
| Latency of color and official switch | Simulation on spliced recordings (`sim_latency.py`) |
| The strip changes color when a movement is performed | Observed on the device. 
| Time to classify one window on the board, end-to-end latency, battery life, use by dancers | Not measured |

## 7. Data

- **Contents:** 60 CSV files, 6 movements × 10 sessions (`s1` to `s10`). Labels: `diagonal`, `push`, `rainbow`, `roll`, `still`, `sweep`. Each file is one 30 s recording at about 89 samples per second.
- **Source:** recorded by Aditi with `src/train/collect.py` and the logger firmware.
- **Sessions:** a session is one sitting in which all six movements were recorded. 
- **File names:** `label_session_timestamp.csv`, for example `push_s3_1794710971.csv`.

| column | meaning | unit |
|---|---|---|
| `ms` | board time since start (not used by the training scripts) | milliseconds |
| `ax`, `ay`, `az` | accelerometer | g |
| `gx`, `gy`, `gz` | gyroscope | degrees per second |
| `label` | movement name | |
| `session` | session tag | |

- **Preprocessing:** the first and last 100 samples of each file are dropped (`TRIM`). The rest is cut into windows of 30 samples with a stride of 12. This gives 12,130 windows: 2,020 per movement, and 2,030 for `still`. Features are computed when the scripts run and are not stored.
- **Raw, processed, generated:** raw recordings are `data/*.csv`. The generated model is `src/model.h`. Generated results are in `results/`.
- **Split:** leave-one-session-out (section 5).
- **Sharing:** data can be shared
- **Limitations:** each recording is one steady movement, with no transitions, and all sessions come from one person, hand, and day.

## 8. Hardware

| part | detail |
|---|---|
| Microcontroller | Arduino Nano 33 BLE Sense Rev2 (onboard IMU) |
| LED strip | [SparkFun addressable RGB LED strip, 1 m (APA102)](https://www.sparkfun.com/led-rgb-strip-addressable-1m-apa102.html); 60 LEDs used (`NUM_LEDS = 60`) |
| Power | USB power bank connected to the Arduino by USB. |

Solder the two VBUS pads on either the top or the bottom of the Nano 33 BLE Sense Rev2 together, so the 5V pin supplies power.

| APA102 | Arduino pin |
|---|---|
| CLK | D13 |
| Data | D11 |
| Ground | Ground |
| 5 V power | 5V |

- **Power.** The strip is powered through the Arduino's 5V pin from the power bank. Brightness is limited (`BRIGHTNESS = 30` in `tools/export_model.py`, and `MAX_BRIGHTNESS = 160` in `main.cpp`).
- **Handheld.** The project began as a wrist-worn band. The wiring between the Arduino and the strip made a wearable form factor impractical.
- **Testing the LEDs alone:** install the Arduino IDE, select the board, install the Adafruit DotStar library, and run Files > Examples > Adafruit DotStar > onboard.

## 9. Build and flash

In VS Code, pick the environment in the PlatformIO toolbar and click Upload:

- `logger`: the data logger (`src/train/main.cpp`). Only needed to record new data.
- `wireless`: the classifier firmware (`src/main.cpp`). This is the default environment. The name is left over from a dropped Bluetooth feature, and the firmware does not use Bluetooth.

Equivalent command line, from the repo root:

```bash
pio run -e logger -t upload
pio run -e wireless -t upload
```

The IDE extension does not always put `pio` on your shell's path. If the command is not found, open a terminal from the PlatformIO toolbar, or call it directly (usually `~/.platformio/penv/bin/pio` on macOS and Linux).

## 10. Record new data, retrain, and export

1. Flash the `logger` environment, check in the PlatformIO serial monitor that numbers are streaming, then **close the serial monitor** so `collect.py` can use the port.
2. Record each movement. Each run counts down 5 s, then records 30 s. Do the movement continuously until it says `Saved`.

   ```bash
   python3 src/train/collect.py push --session s11
   ```

3. Use a new `--session` tag for each sitting, and record **every movement in every session**, because the evaluation assumes each session contains all classes. Keep the device held the same way within a session.
4. Re-run `train.py`, then `tools/export_model.py` (which writes `src/model.h`), then flash the `wireless` environment. Commit `src/model.h` after exporting.

- **Replace one bad recording:** record it again, then delete the bad CSV or add its file name to `EXCLUDE` in `train.py`.
- **Class names:** they come from the `label` column and must match the keys of `DEFAULTS` in `tools/export_model.py`, which holds the LED colors. Classes without an entry get a fallback color.
- **Colors and brightness:** edit `DEFAULTS` and `BRIGHTNESS` in `export_model.py`, export, and upload again.

## 11. How the firmware works and what to tune

1. The IMU is read at about 89 Hz, paced by a timer to match the recordings.
2. The latest 30 samples sit in a ring buffer. Every 12 samples (about 0.135 s) the window is classified.
3. `wb::compute_features()` in `wb_features.h` computes the same features as `train.py`.
4. `treeVotes()` walks the 50 trees and returns the fraction of trees voting for each movement.
5. **Soft vote:** the fractions are averaged over time (`score[]`). The shown movement changes when a new one leads by `SWITCH_MARGIN` with at least `MIN_SCORE` after `HOLD_PREDS` predictions (slow path), or has at least `FAST_SCORE` and leads by `FAST_MARGIN` (fast path).
6. **Color:** the strip shows one solid color and fades between two at a time. A faster average (`cscore[]`) picks the target color, so the fade can start before the official switch. When the official movement changes, the target jumps to it. The displayed color eases toward the target about 60 times per second.
7. If the IMU does not start, the strip turns solid red and stops.

| constant (top of `main.cpp`) | value | effect |
|---|---|---|
| `NUM_LEDS` | 60 | strip length |
| `MAX_BRIGHTNESS` | 160 | brightness cap |
| `EMA_ALPHA` | 0.63 | higher = smoother, more delay |
| `SWITCH_MARGIN` | 0.15 | higher = fewer false switches, more delay |
| `MIN_SCORE` | 0.3 | minimum support for a slow-path switch |
| `HOLD_PREDS` | 2 | predictions between switches |
| `FAST_SCORE`, `FAST_MARGIN` | 0.55, 0.15 | confident switches skip the hold (set `FAST_SCORE` above 1.0 to disable) |
| `COLOR_ALPHA` | 0.25 | color-score smoothing (lower = faster color, more jitter) |
| `COLOR_SWITCH`, `COLOR_LEAD` | 0.45, 0.10 | when the color target changes |
| `COLOR_EASE` | 0.15 | per-frame fade speed |

These constants only need a firmware upload, not a re-export.

**Keeping Python and C++ in sync:**
- `WIN` in `train.py` must equal `WIN` in `wb_features.h`. `static_assert`s in `main.cpp` stop the build if the window length, feature count, or `DOM_BINS` disagree. After changing `WIN` or `STRIDE`, re-run `export_model.py` and re-upload.
- If you change a feature in `train.py`, change it identically in `wb_features.h`. The `static_assert`s check sizes, not values, and there is no automated comparison, so a mismatch would show up as poor accuracy on the board.
- The `SOFT_*` constants in `train.py` must equal the soft-vote constants in `main.cpp`.

## 12. Troubleshooting and known issues

- **No serial port, or it hangs:** close the serial monitor, or unplug and replug the board. If upload fails, double-tap the reset button and retry.
- **Build error `model.h is missing`:** run `python3 tools/export_model.py`.
- **Build error about `DEFAULT_PATTERNS` or `patterns.h`:** `model.h` was generated by an older `export_model.py`. Re-run it.
- **Build error from a `static_assert`:** `wb_features.h` and `model.h` disagree on window length, feature count, or `DOM_BINS`. Fix `wb_features.h` and re-export.
- **Strip turns solid red:** the IMU did not initialize. Unplug and replug the board.
- **Colors look wrong (red and blue swapped, for example):** swap the byte order in `Apa102::show()` in `apa102.h`.
- **LEDs flicker or react slowly:** see the constants above. If they flicker between movements, raise `EMA_ALPHA` or `SWITCH_MARGIN`. If switching feels slow, lower them or `HOLD_PREDS`, or raise `COLOR_EASE`.
- **Accuracy is fine in `train.py` but poor on the device:** the device is held differently from how it was held in the recordings. Record a new session the way it is actually held.