# Contributions

## Team

| member | main areas |
|---|---|
| Riya Gupta | Software design: the classifier that identifies movements from IMU data (`collect.py`, `train.py`, `export_model.py`) |
| Aditi Katragadda | Hardware design: LED strip, handheld device, portable battery. Collected the training dataset for the current implementation |

## Details

| area | what was done | who |
|---|---|---|
| Classifier | Identifies the movement corresponding to the IMU data | Riya |
| Recording script | `src/train/collect.py` | Riya |
| Training and evaluation | `src/train/train.py` | Riya |
| Model export | `tools/export_model.py` | Riya |
| Hardware | LED strip turns on; wiring; handheld form factor; portable battery (USB power bank) | Aditi |

## Work not used in the final system

- **Riya:** the initial dataset collection and training, done for the original movement set (up/down, left/right, circles, diagonal, still).
- **Aditi:** a Bluetooth implementation, dropped because of latency issues. [Confirm: this was transmitting IMU readings, and the planned frontend for changing each movement's color.]

## Scope changes

- Movement set redesigned from generic motions to specific dance moves.
- Wrist-worn band changed to a handheld device, because of the wiring between the Arduino and the LED strip.
- Bluetooth dropped, because of latency.

## Use of AI assistance

A large share of the code was written with Claude and then run, tested, and tuned by the team.
