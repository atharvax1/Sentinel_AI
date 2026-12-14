# Sentinel AI

Sentinel AI is a local traffic-monitoring prototype. You upload a road video, and it tracks common vehicles, marks a stop line you place, checks riders for helmets, and saves candidate events for a person to review.

It is an assistive tool. It does not issue fines, and it is not a certified enforcement system.

## The model does not understand lanes yet

This is the main gap in the project. Detection uses a general pretrained model. It can put a box on a car, motorcycle, bus, truck, or bicycle, and it can follow that box for a while. It cannot tell lanes apart.

Today the stop line is one segment you type into `config.yaml` or set in the website. It is not tied to a lane. The software does not see lane paint, does not know which lane a vehicle is in, and does not know if a vehicle changed lanes or used the wrong lane. A crossing of that hand-placed line is only "the bottom of this box passed this segment."

A proper dataset still has to be built before lane behavior can be trusted. That dataset needs footage from the cameras this system will actually watch, with labels for:

- lane boundaries and lane count in the image
- which lane each vehicle is in, frame by frame
- which stop line belongs to which lane
- the events worth flagging on that camera, including helmet state

Until that data is collected, labeled, and used to train and measure a model, Sentinel should not be described as lane-aware.

## What it does now

- Detects car, motorcycle, bus, truck, and bicycle, and keeps a temporary track ID
- Logs a stop-line crossing when the bottom-center of a vehicle passes the finite line you configured
- Optionally flags movement against a direction you set
- Checks rider heads for a helmet, and logs a missing helmet only after several agreeing frames
- Saves an annotated video, evidence stills, and `violations.csv`
- Serves a local website for upload, plus a Streamlit page and a terminal command

## Requirements

- macOS or Linux
- Python 3.10, 3.11, or 3.12 (3.11 is what this project was run with)
- The packages in `requirements.txt`

Weights are not in the repository. On the first run, Ultralytics downloads `yolov8n.pt`, and the helmet check downloads a small CCTV helmet model into `models/helmet_yolov8n.pt`.

## Setup

```bash
cd ~/Documents/Sentinel_AI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use this virtual environment for every command below. The system Python, including Anaconda `(base)`, does not have these packages installed.

## Run the website

```bash
.venv/bin/python -m web.server
```

Open http://127.0.0.1:8765. Choose a video and the analysis starts on this computer. Nothing is uploaded to a cloud service. If that address is already open, the site is already running.

Set the stop line and the helmet options before you pick the file if you want those settings used for the run.

## Run Streamlit

```bash
source .venv/bin/activate
streamlit run app.py
```

## Run from the terminal

```bash
source .venv/bin/activate
python main.py --source path/to/traffic_video.mp4
python main.py --source 0
```

Press `q` in the preview window to stop the webcam view.

## Configuration

Edit `config.yaml`. Stop-line coordinates are fractions of the frame, from 0 to 1. `y` grows downward. Example: `x1: 0.15, y1: 0.72, x2: 0.90, y2: 0.72` is a horizontal line near the bottom.

A logged crossing means the road-contact point of the box was clearly on one side of that segment and then clearly on the other. Touching the line, or crossing the imaginary extension past its ends, is not an event. Each track is logged once.

The line does not know whether the signal was red. Wrong-way detection compares motion with `expected_dx` and `expected_dy`. Match that vector to the camera, then check it on real footage.

## Output

Each run writes a timestamped folder under `outputs/`:

- `violations.csv` — time, frame, track ID, rule, class, confidence, evidence path
- `evidence/` — annotated stills of flagged events
- `annotated_video.mp4` — the processed video
- `preview.jpg` — latest frame, when the run came from the website

## Helmet check

The helmet weights come from [sharathhhhh/safetyHelmet-detection-yolov8](https://huggingface.co/sharathhhhh/safetyHelmet-detection-yolov8). The general detector often calls a rider a person, so the helmet model looks at the upper part of a person and at the area above a motorcycle or bicycle. A detection on the wheels, or a driver sitting inside a car or truck, is ignored.

`confirm_frames` in `config.yaml` is how many recent frames must agree before a missing helmet is written to the CSV. Turn on "only flag a missing helmet on a detected motorcycle or bicycle" when the camera reliably sees two-wheelers and pedestrians should be left out.

## What still has to be built

1. **A proper dataset, then lane understanding.** This is the work that is still open. Collect and label camera footage for lane boundaries, per-vehicle lane identity, and which stop line belongs to which lane. Train and evaluate on that data. The current model does not understand lanes, so lane rules cannot be added honestly until this exists.
2. Per-lane stop lines and wrong-lane checks, after the dataset and lane model exist.
3. Traffic-light state, so a line crossing can be tied to a red phase instead of every vehicle that passes the segment.
4. A helmet evaluation on this camera's own footage, and a retrain if small, rainy, or night-time heads are missed.
5. Seatbelt, triple riding, and number-plate OCR are not implemented. Plate reading should be added only where it is lawful, with strict access control.
6. A reviewed test set and precision/recall numbers per camera and per condition, before any pilot. See `docs/SAFETY_AND_EVALUATION.md`.

## Privacy

Use only footage you are allowed to process. Keep a human reviewer on every flag. Do not treat these outputs as proof of an offence.
