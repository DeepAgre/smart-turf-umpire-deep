# Model checkpoints

These are the exact checkpoint bytes copied from the local Smart Turf Umpire project. All SHA-256 values were checked after copying. The default clip tracker selects `y26` (`models/yolo26s.pt`).

| UI option | Relative path | SHA-256 |
|---|---|---|
| Default clip tracker (YOLO26s COCO) | `models/yolo26s.pt` | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |
| V2 ball baseline | `models/ball_v2_best.pt` | `87908a3a16557a28a176de4963a91162ee01de945b5fb9c3af1d230a2b2c90ee` |
| Kaggle round 2 candidate | `results/ball_training/kaggle_candidate_20261209/weights/best.pt` | `6a8fef6315eaf26205bb6fa9dbb7afc74fef8a48d616bef48a9e657ecae92313` |
| Kaggle round 3 candidate | `results/ball_training/kaggle_round3_20261209/weights/best.pt` | `7f57b770677f6b5bed6aa75c0aa7be98dc27708c0081ffd2b85963ed67e7bf60` |
| COCO round 4 tracking candidate | `results/ball_training/coco_round4_20261209/tracking_candidate.pt` | `7586c641400c0ad4ac9fbe1f47b9e561ecc6e537601aa9ce496c1f7fd4eb0634` |

The friend-pilot checkpoint was supplied by another person and is not included in this public repository. The V6 checkpoint is not present in the local project. Those UI options require the files at the paths declared in `backend/server.py`.

These checkpoints make the same detector choices available for new footage. They do not reproduce a specific prior analysis without its source video, saved pitch calibration, and analysis settings. Training images and generated runs are intentionally excluded from this public source release.

YOLO26 and its pretrained weights are provided by [Ultralytics](https://docs.ultralytics.com/models/yolo26) under AGPL-3.0 or a separate Enterprise License. Review those terms before using the models in another product.
