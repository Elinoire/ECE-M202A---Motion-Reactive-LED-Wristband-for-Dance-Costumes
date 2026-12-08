# Motion-Reactive LED Wristband for Dance Costumes

**Project 3**, ECE M202A, Fall 2026
**Team:** Riya Gupta, Aditi Katragadda
**Project website:** https://elinoire.github.io/ECE-M202A---Motion-Reactive-LED-Wristband-for-Dance-Costumes/

A handheld device that makes LED lighting follow a dancer's movement. An Arduino Nano 33 BLE Sense Rev2 reads its IMU, a random-forest classifier running on the board recognizes six movements (push, roll, rainbow, sweep, diagonal, still), and an APA102 LED strip fades to a different color for each one. Stage lighting is usually timed to a fixed track or triggered by an operator, so it falls out of sync when a dancer improvises or runs a beat late. Here the lights respond to the movement itself, with no operator and no laptop at performance time.

### Main findings

- On held-out recording sessions (leave-one-session-out over 10 sessions), the shipped model classifies 98.7% of 0.34 s windows correctly, and 99.9% after the soft-vote smoothing.
- Smoothing cuts label flips during steady movement from 8.1 to 0.3 per minute.
- In simulation on spliced recordings, the color starts changing a median of about 0.33 s after a movement begins, and the official switch comes at about 0.44 s.
- The four feature recipes we compared are within about 0.2 points of each other, so the simplest one would likely perform similarly.

### Implemented and tested

- **Working:** data collection, offline evaluation, model export, and fully on-board classification with LED output. The board needs only power once flashed.
- **Evaluated by replay or simulation, not on the device:** accuracy, flicker, and latency numbers (see `REPRODUCING.md`).

### Limitations

- Recordings contain one steady movement each, so the numbers do not cover transitions.
- All 10 recording sessions were made by one person, with the same hand, on the same day. 
- Not measured on the device: the time to classify one window, end-to-end latency, battery life, and use by dancers
- The form factor changed from a wrist-worn band to a handheld device because of the wiring between the Arduino and the strip.
- Bluetooth was dropped. We planned a Bluetooth interface (transmitting IMU readings, and letting users change the color of each movement), but it added too much compute and latency. Colors are set at export time.

### Where to find things

| need | location |
|---|---|
| Install, run, reproduce results | `REPRODUCING.md` |
| Who did what | `CONTRIBUTIONS.md` |
| Dataset description | `data/README.md` |
| Wiring, parts, power | `hardware/README.md` |
| Saved outputs | `results/` |
| Slides | project website |
| Firmware | `src/main.cpp` and the headers beside it |
| Training and evaluation | `src/train/train.py` |
| Export to the board | `tools/export_model.py` |
| Latency simulation | `tools/sim_latency.py` |

---

An Arduino Nano 33 BLE Sense Rev2 held in the hand reads its IMU, a random-forest classifier running on the board recognizes six movements, and an APA102 LED strip changes color for each one.

| movement | default LED color | RGB |
|---|---|---|
| `still` | white | (255, 255, 255) |
| `push` | red | (255, 0, 0) |
| `roll` | orange | (255, 160, 0) |
| `rainbow` | green | (0, 255, 0) |
| `sweep` | cyan | (0, 255, 255) |
| `diagonal` | purple | (160, 0, 255) |

`still` is white because it is the rest state and fades cleanly into any other color. Class names come from the `label` column of the recordings and must match the keys of `DEFAULTS` in `tools/export_model.py`; a class without an entry there gets a fallback color and a note is printed at export time.

**Status:** data collection, offline evaluation, model export and fully on-board classification with LED output all work. The board needs only power once flashed. All LEDs show one solid color at a time, and the color fades between movements.

---

## Repo layout

| path | what it does |
|---|---|
| `src/main.cpp` | firmware: IMU sampling, feature extraction, forest, smoothing, LED output |
| `src/model.h` | **generated** by `tools/export_model.py` (trees, class names, default colors, window constants). Never edit by hand. Commit it after exporting |
| `src/wb_features.h` | C++ port of the feature code in `train.py`. Must compute the same numbers as Python |
| `src/color.h`, `src/apa102.h` | RGB helpers (`fill_solid`) and the APA102 strip driver |
| `src/train/train.py` | feature definitions, training recipes, evaluation (and imported by the export script) |
| `src/train/collect.py` | records one labeled 30 s IMU recording to `data/` |
| `tools/export_model.py` | trains the final model and writes `src/model.h` |
| `data/*.csv` | recordings, one file per movement per session |

---

## Setup (once)

1. Install VS Code and Python 3.
2. Open this folder in VS Code and install the recommended extensions (PlatformIO IDE, Python).
3. Create the Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

In each new terminal, run `source venv/bin/activate` from the repo folder.

---

## Workflow at a glance

```
record data  ->  train.py (evaluate)  ->  export_model.py  ->  flash firmware
collect.py       pick RECIPE              writes src/model.h   board runs on its own
```

Re-run the last three steps whenever you add recordings, change `EXCLUDE`, change features, or change the window settings.

---

## 1. Record data

Flash the **logger** build (it streams raw IMU data over USB), click the plug icon in VS Code to check that numbers are streaming, then **close the Serial Monitor** so the next step can use the port.

One command records one movement:

```bash
python3 src/train/collect.py still --session s1
python3 src/train/collect.py push --session s1
python3 src/train/collect.py roll --session s1
```

- Each run counts down 5 seconds, then records 30 seconds. Do the movement continuously until it says `Saved`.
- Use a **new `--session` tag every time the band is taken off and put back on**. 
- Keep the board mounted the same way every time within a session.
- Record **every movement in every session**. The evaluation assumes each session contains all classes.

### Data format

Each file in `data/` is a CSV with columns `ms, ax, ay, az, gx, gy, gz, label, session` (acceleration in g, gyro in deg/s, about 89 samples per second). File names look like `push_s3_1794710971.csv` (label, session, timestamp), so recording the same movement twice in a session adds a file instead of overwriting.

The first and last 100 samples (`TRIM`) of every recording are dropped, so you can start the movement a little early or stop a little late.

### Replacing or adding data

- **Add data:** record with a new session tag, then re-run training and export.
- **Replace everything:** move or delete the old CSVs in `data/`, record the new ones, then re-run training and export. Update `DEFAULTS` in `export_model.py` if the class names changed.
- **Replace one bad recording:** record it again (same label and session tag), then either delete the bad CSV or add its file name to `EXCLUDE`.

---

## 2. Train and evaluate

```bash
python3 src/train/train.py
```

It reads every CSV in `data/`, cuts it into overlapping windows, computes features, runs leave-one-session-out evaluation for every recipe, and prints a summary table:

```
recipe                    LOSO  LOSO+soft  flips/min raw  -> soft
base+shape                0.xxx      0.xxx           xx.x     xx.x
+gravity                  0.xxx      0.xxx           xx.x     xx.x
+gravity+aug              0.xxx      0.xxx           xx.x     xx.x
+gravity+phase+aug        0.xxx      0.xxx           xx.x     xx.x
```

### What the numbers mean

| column | meaning |
|---|---|
| `LOSO` | leave-one-session-out: train on all sessions but one, test on the held-out one, one forest prediction per window. **The number that matters.** It measures performance on a recording session the model never saw. |
| `LOSO+soft` | the same predictions passed through the soft vote the board uses (see below), so it shows what the LEDs would actually do |
| `flips/min raw`, `-> soft` | label changes per minute before and after the soft vote. Each recording holds one gesture, so every change is flicker |

Accuracy is per window (30 samples, about 0.34 s each). A big gap between a recipe's LOSO and what you see on the wrist usually means the training sessions were too similar to how the band is really worn, so more varied data is needed.

### Recipes

| recipe | features |
|---|---|
| `base+shape` | 56 basic statistics + 13 motion-shape features |
| `+gravity` | adds 13 gravity-frame features (rotation-invariant about gravity) |
| `+gravity+aug` | same features, training also uses randomly rotated copies of each window |
| `+gravity+phase+aug` | adds 8 phase features (extra DFT work on the board) |

Choose the recipe with the best LOSO, but only accept a bigger feature group if it helps by several points. The detailed diagnostics are printed for the recipe with the best raw accuracy (`base+shape`). The shipped recipe is `+gravity+aug`; all four are within about 0.2 points The dominant-frequency features (`domfreq_*`) are left out of every recipe by `DROP_PREFIXES` in `train.py`. The firmware implements the phase features too, but skips that computation when the exported forest doesn't use them (`MODEL_USES_PHASE` in `model.h`).

### Diagnostics

After the table, `train.py` prints details for the best recipe: confusion matrices for the overall run and the soft vote, the **most confused pairs** of movements (use this when choosing colors: confusable movements look better on neighboring hues, so a wrong call fades instead of flashing), the weakest sessions, the worst individual recordings, a sweep of soft-vote settings, and the top feature importances.

### Other settings in `train.py`

| setting | meaning |
|---|---|
| `WIN`, `STRIDE` | window length and step in samples (currently `WIN = 30`, `STRIDE = 12`; about 89 samples per second). **Must match the firmware**, see below |
| `SOFT_*` | the soft-vote constants. Keep equal to the matching constants in `main.cpp` so the evaluation simulates the board |
| `AUG_COPIES`, `YAW_DEG`, `TILT_DEG` | augmentation for the `+aug` recipes. Yaw is kept small on purpose because movements can depend on direction in the horizontal plane |
| `make_model()` | random forest, 50 trees, depth 12 |

---

## 3. Export to the board

```bash
python3 tools/export_model.py
```

It trains the final model on all (non-excluded) data with the `RECIPE` set at the top of the file, flattens the trees into arrays, and writes `src/model.h`. That file contains the trees, the class names (in alphabetical order: `diagonal, push, rainbow, roll, still, sweep`), the default LED colors (`DEFAULT_COLORS`), and the window constants (`MODEL_WIN`, `MODEL_STRIDE`, `MODEL_SAMPLE_HZ`, ...). Then upload the classifier firmware. **Commit `src/model.h` after exporting.**

`pio run -e logger -t upload` and `pio run -e wireless -t upload`

### LED color mapping

Colors live in `DEFAULTS` in `tools/export_model.py` and are baked into `model.h` at export time (see the table at the top). `BRIGHTNESS = 30` (0 to 255) sets the brightness for all of them. The firmware also caps brightness at `MAX_BRIGHTNESS = 160` in `main.cpp`.

To change colors or brightness, edit `export_model.py`, export, and upload again.

---

## 4. How the firmware works (`src/main.cpp`)

1. **Sampling.** The IMU is read at about 89 Hz (`MODEL_SAMPLE_HZ`), paced by a timer so the rate matches the recordings. The I2C bus runs at 400 kHz.
2. **Window.** The latest `WIN` samples (30, about 0.34 s) sit in a ring buffer. Every `STRIDE` samples (12, about 0.13 s) the window is classified.
3. **Features.** `wb::compute_features()` (in `wb_features.h`) computes the same features as `train.py`.
4. **Forest.** `treeVotes()` walks all 50 trees; the result is the fraction of trees voting for each movement.
5. **Soft vote.** The fractions are averaged over time (an exponential moving average, `score[]`). The shown movement changes only when a new movement is clearly ahead:
   - *slow path:* leads the current movement by `SWITCH_MARGIN`, has at least `MIN_SCORE`, and `HOLD_PREDS` predictions have passed since the last switch;
   - *fast path:* has at least `FAST_SCORE` and leads by `FAST_MARGIN`, with no hold. It lets clear changes through sooner.
6. **LED color.** The strip shows one solid color and fades between **two** colors at a time (a blend of several looks muddy). A second, faster-smoothed score (`cscore[]`) picks the target color, so the strip can start fading toward a new movement before the official switch, which hides some latency. When the official movement changes, the target jumps to it. The displayed color eases toward the target each frame (about 60 per second). Brightness follows the official movement.
7. **Failure.** If the IMU does not start, the strip turns solid red and stops.

### Tunable constants (top of `main.cpp`)

| constant | value | effect |
|---|---|---|
| `NUM_LEDS` | 60 | set to your strip's length |
| `MAX_BRIGHTNESS` | 160 | brightness cap to protect the battery and regulator |
| `EMA_ALPHA` | 0.63 | higher = smoother, more delay |
| `SWITCH_MARGIN` | 0.15 | higher = fewer false switches, more delay |
| `MIN_SCORE` | 0.3 | minimum support for a slow-path switch |
| `HOLD_PREDS` | 2 | predictions between switches (2 = about 0.27 s) |
| `FAST_SCORE`, `FAST_MARGIN` | 0.55, 0.15 | confident switches skip the hold. Set `FAST_SCORE` above 1.0 to disable |
| `COLOR_ALPHA` | 0.25 | color-score smoothing (lower = faster color, more jitter) |
| `COLOR_SWITCH`, `COLOR_LEAD` | 0.45, 0.10 | a new target color needs this color score and this lead over the current target |
| `COLOR_EASE` | 0.15 | per-frame fade speed (lower = longer, smoother fade) |

Reducing flicker and reducing delay pull against each other. If the LEDs flicker between movements, raise `EMA_ALPHA` or `SWITCH_MARGIN`. If switching feels slow, lower them or `HOLD_PREDS`, or raise `COLOR_EASE`. These constants only need a firmware upload, not a re-export. The `SOFT_*` values in `train.py` must be changed to match, so that `train.py` can evaluate them.

### Keeping Python and C++ in sync

- **`WIN` in `train.py` must equal `WIN` in `wb_features.h`**, and the export writes the same value into `model.h`. `main.cpp` has `static_assert`s that stop the build if the window length, feature count or `DOM_BINS` disagree. After changing `WIN` or `STRIDE`, edit `wb_features.h` if needed, re-run `export_model.py`, and re-upload.
- **If you change a feature in `train.py`, change it identically in `wb_features.h`.** The `static_assert`s only check sizes, not values. There is no boot-time self-test comparing C++ features to Python, so a mismatch would show up only as bad accuracy on the board. If this happens, check the git history for the old self-test and bring it back temporarily.
- **The `SOFT_*` constants in `train.py` must equal the soft-vote constants in `main.cpp`** (`EMA_ALPHA`, `SWITCH_MARGIN`, `MIN_SCORE`, `HOLD_PREDS`, `FAST_SCORE`, `FAST_MARGIN`).

---

## Hardware setup

Solder the two VBUS pads on either the top or the bottom of the Nano 33 BLE Sense Rev2 together.

Connect the APA102 LED wires to the Nano 33 BLE Sense Rev2:

- CLK to D13
- Data to D11
- Ground to Ground
- Input voltage to 5V out

The strip wants 5 V power and 5 V-level signals.

To check the LEDs on their own: install the Arduino IDE, select the board, install the Adafruit DotStar library (Tools > Manage Libraries), and run Files > Examples > Adafruit DotStar > onboard.

---

## Troubleshooting

- **No serial port, or it hangs:** close the Serial Monitor, or unplug and replug the board. If upload fails, double-tap the reset button and retry.
- **Python or pip is very slow:** the venv or repo is in an iCloud-synced folder. Move it.
- **Build error `model.h is missing`:** run `python3 tools/export_model.py`.
- **Build error about `DEFAULT_PATTERNS` or `patterns.h`:** `model.h` was generated by an older `export_model.py`. Re-run it.
- **Build error from a `static_assert`:** `wb_features.h` and `model.h` disagree on window length, feature count or `DOM_BINS`. Fix `wb_features.h` and re-export.
- **Strip turns solid red:** the IMU did not initialize. Unplug and replug the board.
- **Colors look wrong (red and blue swapped, for example):** swap the byte order in `Apa102::show()` in `apa102.h`.
- **LEDs flicker or react slowly:** see the tunable constants above.
- **Accuracy is fine in `train.py` but poor on the wrist:** the device is held differently from the training sessions, or the movements differ from how they were recorded. Record a new session in the way the band is actually worn.

---

## Credits and reused components

| component | use |
|---|---|
| Arduino Nano 33 BLE Sense Rev2 | main board, with its onboard IMU |
| SparkFun addressable RGB LED strip, 1 m (APA102) | the LEDs |
| `Arduino_BMI270_BMM150` library | reads the IMU |
| Arduino core `SPI` library | sends data to the strip in `src/apa102.h` |
| APA102 protocol (public datasheet) | frame format implemented in `src/apa102.h` |
| scikit-learn, NumPy, pandas, pyserial | training, evaluation, data handling, recording |
| Adafruit DotStar library | only for the standalone LED test described under Hardware setup |

Each library keeps its own license. 

**Use of AI assistance:** a large share of the code, including the firmware, feature extraction, training and export scripts, and the latency simulation, was written with Claude. We ran, tested, and tuned it ourselves. 

**Course context:** this project was completed for ECE M202A. Earlier recordings and models for the original movement set were made during the project and are not used in the final system. 
