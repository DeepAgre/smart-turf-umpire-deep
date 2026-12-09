# Smart Turf Umpire

A local web app for reviewing recorded underarm turf cricket video. Load a
recording, select a time range, calibrate the pitch, and inspect a playable
annotated clip with a first-bounce decision and exact source-frame review.
The older whole-recording delivery-analysis engine remains in the codebase.

## Run the app

Requirements: Windows and Python 3.10 or newer. The default YOLO26s clip-tracking checkpoint is included at `models/yolo26s.pt`.

Create an environment and install dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the local server from the project folder:

```powershell
.\start_server.ps1
```

Open <http://127.0.0.1:8000/app/>. To use a different port, pass it to the launcher, for example `.\start_server.ps1 -Port 8001`.

## Analyze a selected clip

1. Choose a recording from the library or select **Load a video from this device**. Uploaded clips are copied into `sessions/videos/` on the computer running the server.
2. Enter the start and end time in seconds, or set them from the video playhead.
3. In **Calibrate the pitch**, capture a clear frame from the same fixed camera view. Click both ends of the painted middle line, then the two bowler-end and two batter-end corners along the physical pitch sidelines. Check the overlay and save the verified calibration.
4. Click **Analyze selected clip**. The app tracks only that time interval and opens the annotated clip. The first bounce is compared with the saved middle line and sidelines.
5. In **Bounce review**, inspect the exact source frame and adjacent frames. If the detected turn is wrong or its marker misses the contact point, pause near the real bounce, add or select the contact, click the ground point, and save. The decision updates from the saved point.

Automatic fair/no-ball calls are **provisional**. A tracker turn can be a bat
deflection, ball position can be ambiguous between video frames, and an altered
camera view invalidates the saved pitch geometry. Missing or ambiguous evidence
produces **REVIEW NEEDED**. The exact-line convention is still set to review.
This is not a calibrated centimeter measurement or an official umpire call.

Tracking outputs are saved under `sessions/tracking_runs/`. YOLO26's public COCO checkpoint initially recognizes generic sports-ball objects; use the annotation workflow below to build cricket-ball training data.

Tracking defaults to **Any colour**: the detector uses learned appearance,
without an explicit hue requirement. YOLO26 tracking uses the matched 960 input
and confidence 0.10 settings checked in our validation comparison. The optional
**Lime green / yellow filter** rejects wrong colours and patches that blend into
the turf. Both modes filter weak detections and implausible shapes. A new
path needs a detection score of at least 0.30 and three observations showing
consistent movement before it appears. Weaker matching detections can continue
an existing path. The tracker displays one primary moving ball at a time.
Motion confirmation still applies in Any colour mode.

Playback includes the measured onset of a subsequently confirmed path. Display
smoothing may mark short gaps as estimates; these are not measured ball boxes.
Each run
also writes a `.tracks.jsonl` record of detections, rejection reasons and track
observations to help review errors. These filters can miss a stationary ball,
dim footage, heavy blur or a low-confidence ball. They are not a substitute for
training with varied ball examples and hard negatives (scoreboard dots, stumps,
clothing and turf markings).

## Label ball frames and fine-tune YOLO26

Open **Ball Annotation Studio** from the dashboard or visit <http://127.0.0.1:8000/app/annotate.html>. Upload a recording there or choose one from the library. The studio opens source frames directly, without a video player.

1. Set a useful start/end range under **Frame range and recording group**. Clips from the same match/recording should share a group name.
2. Drag a tight box around the visible lime-green ball, including its visible motion blur. Use 2× or 4× zoom for small balls. **Save annotation → next** saves and advances exactly one frame.
3. **No ball visible → next** saves an empty label and advances one frame. Use this only when the ball is absent or fully hidden. Use **+1 frame** to skip uncertain examples without labeling them.
4. **Stop & save progress** keeps your cursor and unfinished box. Draft boxes do not enter training. Reopening the recording restores the cursor; **Resume labeling** continues. Every completed save is persisted immediately.
5. **Download labels + GPU notebook** exports a fixed snapshot of saved examples, YOLO labels, split information, a training script and a Colab-compatible notebook. You do not have to finish labeling the clip. GPU allocation is controlled by the notebook provider; the app does not provision or purchase compute.
6. **Train saved labels on this computer** starts a separate YOLO26s candidate run for up to 20 epochs. This can be slow on CPU. The page shows its log and provides cancellation. Training needs visible-ball examples in distinct training and validation subsets. A handful of labels only supports a pipeline pilot, not a reliable detector.

Start with 500–1,000 positive frames and 150–300 hard negatives across 8–12 independent recordings as an initial collection target. Include release, flight, bounce and post-hit frames; near/far balls, blur, partial occlusion, different grounds, camera views and lighting. Add ball-free frames with misleading stumps, scoreboard dots, shoes and green equipment. Keep at least two further recordings untouched for final evaluation. These counts do not guarantee generalization.

Annotations live in `datasets/ball_annotations/`. New labels use exact decoded frame ordinals and source-content identities, so re-saving a frame or uploading an identical file does not multiply training examples. Existing browser-captured labels are retained; their old timestamps are approximate. The original manifest is backed up before the first rewrite.

Training snapshots keep an entire recording group for validation when two groups have ball labels. For a single group, a disclosed temporal pilot split uses later frames with a three-frame gap. It never mirrors training images into validation. Gap labels remain in the snapshot's `excluded` folders, outside training. Single-recording results cannot establish accuracy on unseen clips.

Candidate weights and logs go under `results/ball_training/annotation_*/`. The current tracking model is not replaced automatically. Compare candidate detection recall, false positives, and track gaps on untouched clips before promotion. The fine-tuning recipe uses the [Ultralytics training API](https://docs.ultralytics.com/modes/train/); the exported notebook pins the installed compatible version, `ultralytics==8.4.227`.

For a local command-line run from a prepared snapshot:

```powershell
.\.venv\Scripts\python.exe data_prep/train_ball_yolo26.py --dataset datasets/ball_annotations/snapshots/<snapshot-id> --weights models/yolo26s.pt --device cpu --epochs 20
```

## Project layout

| Path | Purpose |
|---|---|
| `backend/server.py` | FastAPI routes, analysis queue, and static dashboard hosting |
| `backend/annotation_api.py` | Exact-frame annotation endpoints, progress, exports and training jobs |
| `umpire/annotation_store.py` | Label storage, source deduplication and dataset splits |
| `frontend/` | Browser dashboard (HTML, CSS, JavaScript) |
| `umpire/` | Active tracking, calibration, bounce fitting, decisions, and CLI |
| `calibration/` | Saved camera and recording pitch calibrations |
| `sessions/` | Uploaded videos, analysis results, and evidence; generated locally and intentionally excluded from Git |
| `models/` | Included default YOLO26s, V2, and legacy checkpoints plus a checkpoint manifest |
| `data_prep/` | Dataset preparation, evaluation, and training tools |
| `third_party/tracknet_v3/` | Pinned MIT network definitions for the separate temporal-detector experiment |
| `legacy_scripts/` | Standalone historical inspection, annotation, and training scripts |
| `backend/analyze_match.py`, `backend/no_ball_classifier.py`, `backend/pitch_setup.py` | Standalone earlier analysis and calibration utilities |
| `docs/archive/` | Historical handover and detector-comparison notes, retained for reference |

Annotation images and labels, repeated training snapshots, other `datasets/` contents, generated `runs/`, and analysis `sessions/` are excluded. Selected final checkpoint files under `results/ball_training/` are included; intermediate epoch files and generated logs are excluded. The app creates `sessions/` as it runs. Source videos are not included, so prior rendered analyses cannot be replayed from this repository alone.

## Models and configuration

For the focused-search tracker, the release/bounce comparison, and the next
small-ball training round, see [Ball tracking](docs/ball_tracking.md).

The optional multi-frame GitHub model's training bridge and label requirements
are in [TrackNet underarm experiment](docs/tracknet_underarm.md).

For the current annotation batches, fixed recording roles and GPU export checks,
see [Annotation round 3](docs/annotation_round3.md). The existing night-time labels
are training data in this round; Phoenix labels are validation data.

For the optional external-data pretraining experiment, see [Public-ball curriculum](docs/public_ball_curriculum.md). It keeps public images out of the frozen turf snapshot and leaves the active model unchanged.

The returned round 3 checkpoint is available as **YOLO26s · Kaggle round 3
(candidate)** in the tracking selector. See [Round 3 evaluation](docs/kaggle_round3_evaluation.md)
for the same-frame detection and complete-tracker comparison. Importing weights
does not automatically replace the default detector or the next training seed.

The COCO-based fine-tuning run is documented in
[COCO round 4 training](docs/coco_round4_training.md), with returned results in
[Round 4 evaluation](docs/coco_round4_evaluation.md). The app offers its selected
tracking candidate for explicit comparison and keeps the COCO base as default.

The default clip-tracking checkpoint is the included `models/yolo26s.pt`; the V2 option uses `models/ball_v2_best.pt`. The friend-pilot checkpoint, Kaggle round 2 and 3 candidates, COCO round 4 candidate, annotation candidates, and both stages of the public-ball curriculum are included. See [Model manifest](models/MODEL_MANIFEST.md) for exact paths and SHA-256 hashes. V6 is unavailable because its checkpoint is absent from the local project.

The two larger local annotation-run checkpoints use Git LFS. Install Git LFS before cloning if you need those two experimental weights; the default `models/yolo26s.pt` is stored in normal Git and works without LFS.

Runtime defaults are in `config.yaml`. The detector selects CUDA when PyTorch can see a CUDA GPU and falls back to CPU otherwise. Model choice and GPU availability affect analysis speed; they do not change the calibration requirement.

## Developer commands

Run the dashboard explicitly without the PowerShell launcher:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

Run the CLI help:

```powershell
.\.venv\Scripts\python.exe -B -m umpire.cli --help
```

The launcher and Python commands assume the current directory is this repository root.
