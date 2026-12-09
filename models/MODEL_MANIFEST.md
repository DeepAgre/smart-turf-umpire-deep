# Model checkpoints

These are the exact checkpoint bytes copied from the local Smart Turf Umpire project. All SHA-256 values were checked after copying. The default clip tracker selects `y26` (`models/yolo26s.pt`).

| UI option | Relative path | SHA-256 |
|---|---|---|
| Default clip tracker (YOLO26s COCO) | `models/yolo26s.pt` | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |
| V2 ball baseline | `models/ball_v2_best.pt` | `87908a3a16557a28a176de4963a91162ee01de945b5fb9c3af1d230a2b2c90ee` |
| Kaggle round 2 candidate | `results/ball_training/kaggle_candidate_20261209/weights/best.pt` | `6a8fef6315eaf26205bb6fa9dbb7afc74fef8a48d616bef48a9e657ecae92313` |
| Kaggle round 3 candidate | `results/ball_training/kaggle_round3_20261209/weights/best.pt` | `7f57b770677f6b5bed6aa75c0aa7be98dc27708c0081ffd2b85963ed67e7bf60` |
| COCO round 4 tracking candidate | `results/ball_training/coco_round4_20261209/tracking_candidate.pt` | `7586c641400c0ad4ac9fbe1f47b9e561ecc6e537601aa9ce496c1f7fd4eb0634` |
| Friend fine-tune pilot | `results/ball_training/friend_candidate_20261208/weights/best.pt` | `a39b45faeed19f1262a9f70d91a7eeee3dc0f3d59ba78e12a2a5d39e05ea200c` |
| Earlier local best, not an active UI option | `models/best.pt` | `6c2552326b012433d10cc3a461005b00f33e0f9a4fd81e70cb04176782dfee88` |
| Local annotation run 325e best | `results/ball_training/annotation_325eec91c81b4868a3a6336e7ef3c5a8/candidate/weights/best.pt` | `a05632f42de84947bbc7ca3e29589a64192a25a5d50f3c43a7648684db5e21c3` |
| Local annotation run 7f35 best | `results/ball_training/annotation_7f350d82f9d7447692ffa7940fc3905b/candidate/weights/best.pt` | `157b147b324cc5e1e14cc9d21d283f2a11bda71ea399188f44f09f5993e433b8` |
| Public-ball curriculum Stage 1 best | `results/ball_training/public_curriculum_round5_20261209/stage1_best.pt` | `5eefba5a0fff96e529c4daa879df93f508ec0d368042fbc5790b3a4fc4a88b6a` |
| Public-ball curriculum Stage 2 best | `results/ball_training/public_curriculum_round5_20261209/weights/best.pt` | `dce6b85fe38c2c1377485280374db913d4788605907dff24e2c575942946d8fd` |

The friend-pilot checkpoint was supplied by another person and is included at the path selected by the UI. The V6 checkpoint is not present in the local project, so that UI option cannot run. Intermediate epoch checkpoints, duplicate `best.pt`/`last.pt` copies, and repeated snapshot base weights are omitted; they are not separate final app choices.

The two 95.61 MiB local annotation-run files use Git LFS; install Git LFS before cloning to fetch their contents. The default clip-tracking checkpoint and the selectable comparison models are regular Git files.

These checkpoints make the same detector choices available for new footage. Annotation images and labels, repeated training snapshots, and generated runs are omitted. A specific prior analysis also needs its source video and analysis settings; the video files are not in this repository.

YOLO26 and its pretrained weights are provided by [Ultralytics](https://docs.ultralytics.com/models/yolo26) under AGPL-3.0 or a separate Enterprise License. Review those terms before using the models in another product.
