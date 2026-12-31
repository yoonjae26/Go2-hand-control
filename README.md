# Go2 hand control

Command a Unitree Go2 with hand gestures: step aside, forward, back, turn, sit, stand, follow, stop. The robot sees you
with its own front camera; a laptop recognises the gesture and sends the command over the Go2 WiFi. No extra sensor is
needed.

## Authors

- First author: [yoonjae26](https://github.com/yoonjae26)
- Second author: [kjs0113](https://github.com/kjs0113)

Co-authored-by: kjs0113 <wnstj0113@naver.com>

## What hand control is good for

- **No device in your hand to give a command.** You can reposition the robot while you measure, take notes or carry something. Someone still has to hold the remote for an emergency stop.
- **Small, exact position changes.** One gesture is one step of about 30 cm, then the robot stops by itself. This suits bringing a camera or sensor to the right spot.
- **Leading the robot.** The V sign makes it follow you at a distance, without constant steering.
- **Easy to learn.** The robot steps the way your hand goes, and an open hand means stop.
- **Works where talking is difficult**, for example in noise, because it does not depend on voice.

Intended uses are a robot that accompanies a sidewalk surveyor, leading the robot to a point that needs inspection, demos
and human-robot interaction research. These have not been evaluated with users yet.

## System structure

```mermaid
flowchart TB
    U["Operator, about 2 m from the robot"]
    subgraph G1["Go2: seeing"]
        CAM["Front camera, 14 pictures/s"]
    end
    subgraph L["Laptop"]
        V["vision.py<br/>YOLO11s-pose + MediaPipe Hands"]
        H["hand_core.py<br/>gestures, steps, following"]
        C["go2_hand.py<br/>on / off, safety checks, log"]
        A["avoid.py, go2_link.py<br/>send commands"]
        V -->|hand position and shape| H
        H -->|gesture| C
        C --> A
    end
    subgraph G2["Go2: moving"]
        AV["Obstacle avoidance<br/>obstacles_avoid + L1 LiDAR"]
        SP["Sport mode<br/>walk, sit, stand"]
        AV --> SP
    end
    U -->|gesture| CAM
    CAM -->|video over WiFi, WebRTC| V
    A -->|forward, back, side, turn| AV
    A -->|sit, stand, stop| SP
    SP -.->|distance walked| C
```

### From gesture to movement

```mermaid
flowchart TD
    F["New camera picture"] --> P{"Person seen,<br/>hand raised?"}
    P -->|no| F
    P -->|yes| S["Hand shape:<br/>closed, open, index finger, V"]
    S --> O{"Open hand?"}
    O -->|yes| STOP["STOP<br/>highest priority"]
    O -->|no| G{"Gesture clear and<br/>held long enough?"}
    G -->|no| F
    G -->|yes| B{"Robot already<br/>moving?"}
    B -->|yes| SKIP["Ignored, written to the log"]
    B -->|no| A{"Walking command:<br/>avoidance on?"}
    A -->|cannot be switched on| NO["No movement"]
    A -->|yes| M["Send the command 10 times/s,<br/>watch the distance"]
    M --> E["Stop after 30 cm, after 4 s<br/>or when the picture is lost"]
```

Sit and stand skip the avoidance check. While following, the robot keeps going until it sees an open hand or loses you.

## Gestures

Face the robot, about 2 m away, with your shoulders and hand in the picture.

| Gesture | Go2 |
|---|---|
| Fingers together or a fist, hold still ~0.3 s (beep), swipe to **your left / right** | steps 0.3 m to **its right / left** |
| Index finger **up**, hold ~0.5 s | steps 0.3 m towards you (not if that would bring it closer than 1 m) |
| Index finger **down** | steps back 0.3 m |
| Index finger **sideways** | turns 30 degrees to the side you point to |
| Both hands closed, hold still (beep), then both **down** / **up** | sits / stands |
| **V** (index + middle finger), hold ~0.5 s, at most ~2 m away | follows you at the current distance (at least 1.5 m) |
| **Open** hand, fingers spread | STOP, also ends following |

- One gesture is one command. To repeat it, take the sign away first; after a swipe, bring the hand back to the start.
- While the robot walks or follows, only STOP counts. While it sits, make it stand first.
- Following: it never walks backwards. It stops when it does not see you and gives up after 2 s.
- Distance is estimated from the shoulder width; its error has not been measured.

## Installation (Windows, Python 3.12)

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt

The two models are not in the repository. Put them into `models/`:

    mkdir models
    curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

    # YOLO11s-pose (Ultralytics, AGPL-3.0): install ultralytics in another venv, export, then move the .onnx into models/
    yolo export model=yolo11s-pose.pt format=onnx opset=16 imgsz=640 simplify=True

AES key of the robot: create a file `.env` with the line `GO2_AES_KEY=<32 hex characters>` (get it with
`unitree-fetch-aes-key`). Never commit this file.

Person detection runs on the graphics card through `onnxruntime-directml`. Do not install the plain `onnxruntime` package
next to it, they overwrite each other. At start the program prints `person detection on graphics card ...`; if it prints
`CPU`, recognition is slower.

## Running (in this order)

    .venv\Scripts\python go2_hand.py --webcam 0     # 1. laptop webcam, simulated robot
    .venv\Scripts\python go2_hand.py --dry-run      # 2. Go2 camera, no motion command is sent
    .venv\Scripts\python go2_hand.py                # 3. real robot

For 2 and 3, connect the laptop to the Go2 WiFi and close the Unitree Go app (the robot accepts one client).

| Key | |
|---|---|
| `g` | hand control on / off (off at start) |
| space | stop and off |
| `d` `a` `w` `s` | one step to the robot's right / left / forward / back, without a gesture |
| `+` `-` | step speed, 0.2 to 0.5 m/s |
| `x` | quit |

Useful options: `--speed` (default 0.4 m/s; at 0.2 the robot hardly moved), `--step`, `--turn`, `--follow-speed`, and
`--invert` to swap left and right.

## Obstacle avoidance and safety

The program uses the Go2's own `obstacles_avoid` service. It is switched on with `g`; if that fails, hand control does not
start.

- It is meant to **stop the robot in front of an obstacle**; it does not walk around it. If the robot is blocked while following, the program reports BLOCKED after 3 s and gives up after 15 s.
- **While hand control is on, the sticks of the remote do not steer.** `g`, space or `x` give them back.
- If the program crashed and the sticks do not work: `go2_hand.py --release`.
- `--no-avoid` runs without avoidance.

Check this first, in an open space, with someone holding the remote:

1. `--dry-run`, press `g`: it must say "obstacle avoidance answers".
2. Real run, press `g`, robot standing still: does L2+B on the remote make it lie down? If not, do not continue.
3. Run with `--step 0.6`, put a large empty box 0.4 m from the robot's right side and press `d`. It must stop before the box.
4. Repeat for the left, front and back, and only then try the V sign.

## Measurements

One Go2 EDU, indoors, laptop with an RTX 3060, 2026-12-31:

| | |
|---|---|
| Analysing one picture | about 53 ms |
| Gesture recognised to command sent | about 10 ms |
| Command to first movement (0.4 m/s) | 0.3 - 0.7 s |
| One completed 30 cm step (0.4 m/s) | 1.3 - 1.9 s, 27 - 29 cm walked |
| False commands on 480 pictures of passers-by | 0 |
| Following a person | worked, longest run about 52 s |

## Limits

- The recognition rate has not been measured. Swipes that are too short, or made without holding still first, are missed.
- Tried with one person, indoors. Not tried outdoors, at night or among many people.
- Some steps did not reach the full distance within 4 s; the cause is not known.
- **Not verified yet:** that the robot stops in front of obstacles with this program, and that L2+B works while hand control is on.
- Low, thin or glass objects, kerbs and holes may not be seen.

## Files

- `go2_hand.py`: main program; `hand_core.py`: gestures, steps and following (thresholds in `HandParams`)
- `vision.py`: YOLO-pose + MediaPipe Hands; `yolo_trt.py`: runs the YOLO model
- `avoid.py`: obstacle avoidance of the Go2; `go2_link.py`: AES key and Sport API calls
- `python -m pytest -q`: tests; `check_false.py <clip...>`: counts false commands on videos of people who give none
