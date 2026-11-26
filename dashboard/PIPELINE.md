# FabricVision local release and training

## Scratch-only release

Run commands from the `dashboard` directory. A fresh installation needs Python 3.11 and Node. Prepare the audited detection and segmentation datasets using the data preparation commands in the historical dataset expansion section. The scratch trainer uses the same data splits and augmentations. It constructs both YOLO11n networks from architecture YAML with random weights, trains with an unfrozen backbone, and checks that any checkpoint reads come from the current run directory.

```powershell
uv sync --locked
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
.\.venv\Scripts\python.exe -m scripts.train_scratch_release --output runtime/scratch-release-reproduction
```

The runner trains each model for 30 epochs by default, writes `detect.log` and `segment.log`, and runs validation before held-out evaluation. CPU training takes several hours. Use `--device 0` with a CUDA-enabled PyTorch environment. Use a new output directory for each training run.

Once both evaluation runs finish, start the detector and stain segmenter together. Stop the existing local server before switching checkpoints on the same port.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_local --run runtime/scratch-release-reproduction/detect --boundary-run runtime/scratch-release-reproduction/segment --boundary-classes Stain --database runtime/attached-dataset-20261118/dashboard.db --storage runtime/attached-dataset-20261118/dashboard-storage
```

Open **http://127.0.0.1:8000**. The explicit database and storage settings preserve the existing inspection history. While the new models train, the existing scratch-trained YOLOv8n detector can serve photos, videos and webcam frames using `--run runtime/scratch-baseline` with the same database and storage flags and without the boundary flags. This baseline supports four defect classes and has low measured recall.

## Fine-tune the FabricMain detector

This command starts from the existing 36-epoch scratch-trained YOLOv8n checkpoint. It uses the audited copy of `../data/data` with 523 training, 491 validation and 153 held-out test images. The launcher checks that the starting checkpoint matches the saved random-initialization lineage.

```powershell
.\.venv\Scripts\python.exe -m scripts.finetune_fabricmain --output runtime/fabricmain-finetune-reproduction
```

The default run adds 10 epochs and saves `validation.json`, `test.json` and `evaluation.png` in the run directory. The FabricMain dataset supplies bounding-box labels for Cut, Hole, Stain and ThreadError.

## Historical experiments

The remaining sections document the earlier data preparation and transfer-learning experiments. The training results in the earlier project report describe those experiments. The scratch-only application accepts evaluated randomly initialized models.

## Loose-thread review for photos

The optional local Qwen3-VL-2B-Instruct pass grounds visible dangling threads and localized fraying. In the photo tab, turn on **Review loose threads and fraying** to include this pass when the primary detector has found no qualifying thread box. The photo and reports show its amber regions as unscored review findings. Their presence leaves a photo without confirmed detector boxes in **Review required**. The primary detector provides its usual scored results, and video and live camera use that detector. On a CPU, the additional photo pass can take around a minute.

The Windows launcher can start and stop the local review process alongside the dashboard. The current workspace already has the checksum-verified files. For a new Windows x64 setup, create the model directory and download the three pinned artifacts. [Official Qwen weights](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) · [llama.cpp CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b12359)

```powershell
$model = 'runtime/finished-garment/model'
New-Item -ItemType Directory -Path $model -Force
curl.exe --fail --location --output "$model/llama.zip" https://github.com/ggml-org/llama.cpp/releases/download/b12359/llama-b12359-bin-win-cpu-x64.zip
if ($LASTEXITCODE -ne 0 -or (Get-FileHash "$model/llama.zip").Hash -ne '837c1655e87df3b66989f4be33a792a1399c785bf259038dc75c900096683e69') { throw 'The runtime archive failed verification' }
Expand-Archive -LiteralPath "$model/llama.zip" -DestinationPath "$model/llama"
curl.exe --fail --location --output "$model/qwen.gguf" https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf
if ($LASTEXITCODE -ne 0) { throw 'Language weights download failed' }
curl.exe --fail --location --output "$model/vision.gguf" https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf
if ($LASTEXITCODE -ne 0) { throw 'Vision weights download failed' }
.\.venv\Scripts\python.exe -m scripts.run_local --run runtime/rebuild-20261118/transfer-textile --database runtime/attached-dataset-20261118/dashboard.db --storage runtime/attached-dataset-20261118/dashboard-storage --garment-model $model
```

The launcher checks both weight hashes before starting the model. The second service binds only to the local machine and requires a per-process authorization token. For the separately trained thread-only detector experiment, use the published [Fabric Defect v1 COCO archive](https://data.mendeley.com/datasets/y62b4pfyz2/1) with the prepared StitchingNet source from the seam experiment below.

```powershell
$root = 'runtime/finished-garment-reproduction'
$base = 'runtime/rebuild-20261118/transfer-textile'
$hash = (Get-Content "$base/lineage.json" -Raw | ConvertFrom-Json).checkpoint_sha256
.\.venv\Scripts\python.exe -m training.finished_garment --archive runtime/thread-detail-320/garment-coco.zip --stitching runtime/seam-generalization/source --output "$root/source"
.\.venv\Scripts\python.exe -m training.data --spec "$root/source/sources.yaml" --output "$root/dataset"
.\.venv\Scripts\python.exe -m training.fit --data "$root/dataset/data.yaml" --audit "$root/dataset/audit.json" --weights "$base/weights/best.pt" --weights-sha256 $hash --weights-source trained:transfer-textile --output "$root/thread-detector" --epochs 12 --imgsz 320 --batch 16 --freeze 10 --lr 0.0016 --warmup-bias-lr 0.0016 --quarter-turn 0.35 --threads 4
.\.venv\Scripts\python.exe -m training.thread_scan --run "$root/thread-detector" --dataset "$root/dataset" --output "$root/thread-scan.json"
```

Garment groups use nearby capture times and filename families as a proxy for physical garment identity. The source sewing-error boxes span several thread-related seam faults. Add `--photo NAME PATH` to check an external image with the scan and threshold selected on validation.

### Current verification

Live uploads of the two reported photos produced one amber region on the beige hem and four on the blue fabric. The matched regions covered the visible strands. The API saved the boxes in the annotated images, JSON and CSV while keeping both inspections in **Review required**. On this CPU the review calls took about 48 to 78 seconds. [Live API verification](runtime/finished-garment/live-api-verification.json)

Chrome opened the saved blue inspection and displayed four findings with its annotated photo. Cancelling a running photo review returned a cancelled job in under one second in the local API check. [Chrome screenshot](runtime/rebuild-20261118/verification/browser-garment-review.png) · [Cancellation check](runtime/finished-garment/cancellation-check.json)

During development the vision model marked some regular stitching. The localized review pass now suppresses full-frame lines, highly overlapping candidates and rows of small repeated stitch boxes. It suppressed the routine stitching found on six development controls. Wider false-alarm rates are unmeasured. The thread-only detector completed 12 epochs and scored **0.89% mAP50** on its 176-image holdout. Its selected scan matched 27 of 133 boxes with 1,449 unmatched predictions. The released review pass uses the separate local vision model. [Development controls](runtime/finished-garment/vision-control-check.json) · [Thread-only training assessment](runtime/finished-garment/thread-detector/test.json) · [Scan comparison](runtime/finished-garment/thread-scan.json)

Image reports include original and annotated previews, per-box coordinates and confidence, class counts, and a union of the bounding-box footprint. The footprint is an image-space estimate. Mask coverage is unavailable in this detection model. Video and webcam reports list estimated unique tracks, frame detections, and per-class counts. Identical detections are linked within the observed clip, with short movement and missed-frame tolerance. Occlusion, scene cuts and rapid motion can split tracks. CSV exports contain compact counts, and JSON contains the detailed report.

The optional `FV_GRADE_RULES` setting points to an operator-defined JSON file. Rules run in order on assessed results. The following is an example policy for review, not a default.

```json
{
  "name": "Example roll rule",
  "grades": [
    {"name": "A", "status": "defect_free", "max_defects": 0},
    {"name": "B", "status": "defective", "max_defects": 2, "max_box_footprint_fraction": 0.01},
    {"name": "C", "status": "defective"}
  ]
}
```

## Prepare sources

Keep the attached Roboflow copy at `../data/data`. The [dataset notes](DATASETS.md) record attribution, acquisition errors, label mappings and collection needs. The AITEX publisher asks users to cite the source for research. The supplied Roboflow data is CC BY 4.0. The official YOLO11 starting checkpoint is listed as AGPL-3.0. [YOLO11 model card](https://huggingface.co/Ultralytics/YOLO11)

```powershell
New-Item -ItemType Directory -Path runtime/model-sources -Force
foreach ($file in 'Defect_images.7z','NODefect_images.7z','Mask_images.7z') {
    curl.exe --fail --location --output "runtime/model-sources/$file" "https://www.aitex.es/wp-content/uploads/2019/07/$file"
    if ($LASTEXITCODE -ne 0) { throw "Could not download $file" }
}
.\.venv\Scripts\python.exe -m training.acquire --url https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11n.pt --sha256 0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1 --size 5613764 --output runtime/model-sources/yolo11n.pt
.\.venv\Scripts\python.exe -m training.import_aitex --archives runtime/model-sources --output runtime/model-sources/aitex-yolo
.\.venv\Scripts\python.exe -m training.data --spec training/datasets.yaml --output runtime/reproduction/dataset
.\.venv\Scripts\python.exe scripts/prepare.py --source ../data/data --output runtime/reproduction/supplied-data --records runtime/reproduction/supplied-records
```

Use new output directories for new builds. The AFID importer checks the three archive hashes and expects a `tar` implementation that reads 7z. On a host where `tar` does not support 7z, pass `--tar bsdtar`. The generic importer supports directory and ZIP YOLO datasets, box and polygon labels, explicit clean labels, and optional capture-group metadata. An unavailable optional source is printed and recorded in the audit. Dataset splits retain publisher assignments and apply test-first overlap removal for capture IDs, exact pixels, capture groups and a conservative perceptual check. Keep sequence and roll identifiers for future collections.

## Train and evaluate

The Windows CPU run used PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu and Ultralytics 8.4.203. It completed 16 epochs on the supplied images, then 15 fully unfrozen epochs on the combined corpus. The recipes use aspect-preserving letterboxing, RGB normalization, inverse-frequency classification weighting, bounded rotation, horizontal and vertical flips, scale and translation, exposure and contrast variation, and mild sensor noise. Photometric augmentation changes pixels while preserving annotation coordinates. The first pass froze the backbone to transfer its features. The second pass updated the full network at higher resolution. The holdout remained frozen across the second pass.

```powershell
$root = 'runtime/reproduction'
$weights = 'runtime/model-sources/yolo11n.pt'
$weightSha = '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
.\.venv\Scripts\python.exe -m training.fit --weights $weights --weights-sha256 $weightSha --weights-source https://huggingface.co/Ultralytics/YOLO11 --data "$root/supplied-data/data.yaml" --audit "$root/supplied-records/audit.json" --output "$root/transfer-supplied" --device cpu
$starter = Get-Content "$root/transfer-supplied/lineage.json" -Raw | ConvertFrom-Json
.\.venv\Scripts\python.exe -m training.fit --weights "$root/transfer-supplied/weights/best.pt" --weights-sha256 $starter.checkpoint_sha256 --weights-source trained:transfer-supplied --data "$root/dataset/data.yaml" --audit "$root/dataset/audit.json" --output "$root/transfer-textile" --epochs 15 --imgsz 320 --batch 8 --freeze 0 --lr 0.0012 --device cpu
.\.venv\Scripts\python.exe -m training.compare --data "$root/dataset/data.yaml" --audit "$root/dataset/audit.json" --output "$root/validation-comparison.json" "$root/transfer-supplied" "$root/transfer-textile"
foreach ($split in 'validation','test') {
    .\.venv\Scripts\python.exe -m training.assess --run "$root/transfer-textile" --data "$root/dataset/data.yaml" --audit "$root/dataset/audit.json" --split $split
    if ($LASTEXITCODE -ne 0) { throw "$split evaluation failed" }
}
.\.venv\Scripts\python.exe -m training.quality --run "$root/transfer-textile" --dataset "$root/dataset"
```

Check the exit code after each training command. Use the run selected by shared validation for deployment. If the supplied-only model is selected in another reproduction, run `training.assess` against its supplied dataset and audit. Run `training.quality` against an audited dataset with real clean and defective images in each split. The detector saves best and last weights, periodic checkpoints, lineage, raw losses and validation metrics. The assessment selects a confidence threshold on validation and freezes it before test. The separate binary probe fits class-balanced weights on training embeddings and selects regularization and thresholds on validation. Each run preserves its test and threshold records.

For a machine with an NVIDIA GPU, use a CUDA-enabled PyTorch environment and confirm that `torch.cuda.is_available()` returns true. Pass `--device 0` to the training and assessment commands. The GPU preset defaults to 640 px and 80 epochs. Reduce the batch size if necessary. Select and evaluate GPU candidates on validation and test. This workspace's PyTorch build and Intel host support the CPU route, which was executed.

## Reproduce the seam generalization experiment

The original 320 px detector missed a dangling thread at a finished hem and a frayed blue fabric edge from ordinary uploads. Use the archive below to extend training with controlled seam images. The importer uses publisher COCO boxes and splits complete fabric types, then the generic dataset builder audits overlaps and merges with the existing data. The original uploads stay external to the experiment.

```powershell
$base = 'runtime/rebuild-20261118/transfer-textile'
$root = 'runtime/seam-generalization-reproduction'
$archive = 'runtime/model-sources/stitchingnet-seg-v5.zip'
curl.exe --fail --location --output $archive https://ndownloader.figshare.com/files/71541556
if ($LASTEXITCODE -ne 0) { throw 'StitchingNet-Seg download failed' }
.\.venv\Scripts\python.exe -m training.import_stitchingnet --archive $archive --output "$root/source"
.\.venv\Scripts\python.exe -m training.data --spec "$root/source/sources.yaml" --output "$root/dataset"
$starter = Get-Content "$base/lineage.json" -Raw | ConvertFrom-Json
.\.venv\Scripts\python.exe -m training.fit --data "$root/dataset/data.yaml" --audit "$root/dataset/audit.json" --weights "$base/weights/best.pt" --weights-sha256 $starter.checkpoint_sha256 --weights-source trained:transfer-textile --output "$root/finetune" --epochs 8 --imgsz 320 --batch 8 --freeze 10 --lr 0.001 --threads 4
.\.venv\Scripts\python.exe -m training.assess --run "$root/finetune" --data "$root/dataset/data.yaml" --audit "$root/dataset/audit.json" --split validation
.\.venv\Scripts\python.exe -m training.generalization --data "$root/dataset/data.yaml" --split valid --output "$root/shared-validation.json" $base "$root/finetune"
.\.venv\Scripts\python.exe -m training.assess --run "$root/finetune" --data "$root/dataset/data.yaml" --audit "$root/dataset/audit.json" --split test
.\.venv\Scripts\python.exe -m training.generalization --data "$root/dataset/data.yaml" --split test --output "$root/shared-test.json" $base "$root/finetune"
```

Check the exit code after each command. Add `--photo NAME PATH` for each external test photo to run the same inspection path as the app at each checkpoint's frozen confidence. The comparison records the original and the new dataset cohorts separately to expose regressions. On external photos without reviewed annotations, use the per-box output for visual verification.

Most elongated StitchingNet boxes are horizontal. The second recipe tests whether rotating the training images and labels by 90 degrees improves recall on vertical seams. It fine-tunes the head with a lower learning rate and warm-up bias rate. Run the same validation and test commands with `quarter-turn` as the run directory. Use `--rotation-check --stitching-groups "$root/source/groups.csv"` in the shared comparison to report results for sideways photos and for each original seam defect label.

```powershell
.\.venv\Scripts\python.exe -m training.fit --data "$root/dataset/data.yaml" --audit "$root/dataset/audit.json" --weights "$base/weights/best.pt" --weights-sha256 $starter.checkpoint_sha256 --weights-source trained:transfer-textile --output "$root/quarter-turn" --epochs 5 --imgsz 320 --batch 16 --freeze 23 --lr 0.00035 --warmup-bias-lr 0.00035 --quarter-turn 0.5 --threads 4
```

For a separate diagnostic, obtain the [Fabric Defect v1 COCO archive](https://data.mendeley.com/datasets/y62b4pfyz2/1) and run `python -m training.import_garment_holdout --archive PATH --output "$root/garment-probe" --thread-id 3`. Add `--garment-probe "$root/garment-probe"` to the shared test command. The probe converts `Sewing_error` boxes to the detector's `ThreadError` index for this comparison. Those labels span a broader set of seam faults, so the results are a small cross-source check.

### Results on unseen photos

The two runs completed on CPU with 1,263 training images, including 516 StitchingNet images. All checkpoints were compared on the same 638 validation images and 416 test images. The two reported uploads stayed outside these splits and were processed through the production photo inference path using each checkpoint's validation-selected confidence. Both live uploads also completed at the active app's default and returned zero boxes with a review status.

| Checkpoint | Confidence | Validation mAP50 | Test mAP50 | Thread defects matched on linen and denim | Garment seam boxes matched |
|---|---:|---:|---:|---:|---:|
| Active YOLO11n | 15% | 17.67% | 15.95% | 0 / 159 | 0 / 13 |
| Seam fine-tune, 8 epochs | 10% | 15.31% | 14.46% | 0 / 159 | 0 / 13 |
| Quarter-turn fine-tune, 5 epochs | 15% | 15.99% | 17.95% | 0 / 159 | 0 / 13 |

The three checkpoints produced zero boxes on both reported photos. When the linen and denim close-ups were turned 90 degrees, the three runs matched 15, 19 and 15 of 159 thread annotations and produced 57, 93 and 53 unmatched ThreadError boxes, respectively. The active checkpoint led shared validation and remains the local release. The quarter-turn candidate's aggregate test gain did not resolve the loose-thread misses. The fixture and pipeline tests passed in 16 cases.

[Shared validation](runtime/seam-generalization/shared-validation.json) · [Shared test and photo output](runtime/seam-generalization/shared-test.json) · [Live upload verification](runtime/seam-generalization/http-baseline-uploads.json) · [Seam fine-tune plot](runtime/seam-generalization/finetune/evaluation.png) · [Quarter-turn fine-tune plot](runtime/seam-generalization/quarter-turn/evaluation.png)

## Measured release on 19 November 2026

The first transfer run scored **17.44% mAP50** and **6.50% mAP50–95** on the same 153 supplied held-out images used for the earlier 9.56% scratch mAP50. The final run won the shared validation comparison with **18.32% mAP50** and **6.17% mAP50–95** versus **16.56%** and **5.39%** for the first transfer candidate.

The final test comprised **214 images**, **262 labeled defects** and **40 verified clean AITEX crops** from 20 strips of the reserved fabric family. At **15% confidence** and **0.50 matching IoU**, full-frame inference matched **40 defects**, missed **222**, and yielded **137 unmatched or misclassified detections**. Mean matched IoU was **70.38%**. Batch-one preprocessing, inference and postprocessing averaged **23.45 ms** with **34.50 ms p95**.

| Test metric | Result |
|---|---:|
| mAP50 | 17.60% |
| mAP50–95 | 7.05% |
| Precision | 22.60% |
| Recall | 15.27% |
| F1 | 18.22% |
| Image-level misses among defective images | 67 / 174 |
| Defect flags among verified clean images | 0 / 40 |

| Defect | AP50 | Labeled instances matched |
|---|---:|---:|
| Cut | 35.11% | 15 / 43 |
| Hole | 24.53% | 14 / 61 |
| Stain | 7.57% | 6 / 50 |
| ThreadError | 3.19% | 5 / 108 |

Small-defect recall was 23 of 151 and low-contrast recall was 10 of 161, under the cohort definitions in the report. ThreadError and Stain are the weakest categories. Weaving and Surface data were below the training and validation support requirements. The binary classifier had 50% clean-image false alarms and 9.77% false clears at its general classification threshold. The detector's separate proposed clean cutoff also failed the release limits on test, clearing 14 of 174 defective images. Automatic clearance is disabled. No-detection jobs require review.

The zero clean false alarms at the detector's observation threshold describe this small, specific AITEX test cohort. They do not establish factory false-alarm performance. The dataset does not yet support all six defect classes or independent factory acceptance trials.

[Final checkpoint](runtime/rebuild-20261118/transfer-textile/weights/best.pt) · [Test metrics](runtime/rebuild-20261118/transfer-textile/test.json) · [Visual report](runtime/rebuild-20261118/transfer-textile/evaluation.png) · [Binary classifier evidence](runtime/rebuild-20261118/transfer-textile/quality.json) · [Validation comparison](runtime/rebuild-20261118/validation-comparison.json)

## Verification on Windows

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd run build --prefix frontend
.\.venv\Scripts\python.exe -m scripts.verify_release --run runtime/rebuild-20261118/transfer-textile --dataset runtime/rebuild-20261118/dataset --output runtime/rebuild-20261118/verification
.\.venv\Scripts\python.exe -m scripts.verify_browser --output runtime/rebuild-20261118/verification
.\.venv\Scripts\python.exe -m scripts.verify_browser --output runtime/rebuild-20261118/verification --physical-probe
```

Local HTTP checks used actual labeled fabric. They reached real predictions for small, low-contrast and multiple defects, exercised a verified clean photo, rejected an invalid upload, and verified JPEG, MP4, JSON and CSV artifacts. The 15-frame real-fabric fixture produced 75 frame detections linked into five estimated tracks. Chrome verified uploads, original and annotated views, video playback and seeking, history, the performance screen, and starting and stopping the webcam pipeline using recorded fabric as the input. The performance page fit a 390 px mobile viewport. Chrome opened and released the physical webcam separately. The recorded-fabric result is the measured live-inspection evidence. A physical textile-line trial requires representative fabric in front of the device.

[Live verification](runtime/rebuild-20261118/verification/release-verification.json) · [Chrome verification](runtime/rebuild-20261118/verification/browser-verification.json) · [Physical webcam probe](runtime/rebuild-20261118/verification/physical-camera-verification.json)

## Expanded detector and stain-boundary training

Run from `dashboard` after setting up the Windows Python environment. Keep the previous evaluated detector and the prepared baseline dataset for a comparison on the same test images. The training output folders, datasets and checkpoint files are ignored by Git and must be copied separately when moving to a fresh clone.

```powershell
$base = 'runtime/rebuild-20261118/transfer-textile'
$oldData = 'runtime/rebuild-20261118/dataset'
$work = 'runtime/data-expansion-reproduction'
$downloads = "$work/downloads"
New-Item -ItemType Directory -Force $downloads | Out-Null
curl.exe --fail --location --output "$downloads/fabrid.zip" https://data.mendeley.com/public-files/datasets/vncdwps24r/files/df819845-840c-4348-8484-b2a1c84ddbb2/file_downloaded
curl.exe --fail --location --output "$downloads/bdfd9.zip" https://data.mendeley.com/public-files/datasets/z49cc7zvfc/files/ce1231c0-4ecc-4f60-a45e-41b1ec1e061e/file_downloaded
curl.exe --fail --location --output "$downloads/yolo11n-seg.pt" https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt
git clone https://huggingface.co/datasets/wargoninnovation/Garment_condition_holes "$downloads/cisutac-holes"
git -C "$downloads/cisutac-holes" checkout 3b81cb807188690222ef2a6af9cbfd2271292a32
git clone https://huggingface.co/datasets/wargoninnovation/Garment_condition_spots "$downloads/cisutac-spots"
git -C "$downloads/cisutac-spots" checkout 3483dfb0336564b626e811437e802bf56a2dca68

$garment = 'runtime/thread-detail-320/garment-coco.zip'
.\.venv\Scripts\python.exe -m training.expand --task detect --download-dir $downloads --base-dataset $oldData --garment-archive $garment --work $work
.\.venv\Scripts\python.exe -m training.expand --task segment --download-dir $downloads --base-dataset $oldData --garment-archive $garment --work $work
$starter = Get-Content "$base/lineage.json" -Raw | ConvertFrom-Json
.\.venv\Scripts\python.exe -u -m training.fit --data "$work/detect-dataset/data.yaml" --audit "$work/detect-dataset/audit.json" --weights "$base/weights/best.pt" --weights-sha256 $starter.checkpoint_sha256 --weights-source trained:transfer-textile --output "$work/yolo11n-detect-320" --epochs 10 --imgsz 320 --batch 16 --freeze 10 --threads 4
.\.venv\Scripts\python.exe -u -m training.fit --data "$work/segment-dataset/data.yaml" --audit "$work/segment-dataset/audit.json" --weights "$downloads/yolo11n-seg.pt" --weights-sha256 55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152 --weights-source https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt --output "$work/yolo11n-seg-352" --epochs 10 --imgsz 352 --batch 12 --freeze 10 --threads 4
```

Install Git LFS before downloading the CISUTAC repositories. If the garment archive is missing, download the COCO export from [Fabric Defect v1](https://doi.org/10.17632/y62b4pfyz2.1) to the indicated path. The importer verifies the published archive hashes. Choose a fresh work directory for each rebuild.

The detector uses all six supported dataset categories. The mask run includes hole, stain and thread defect contours because those classes clear the verified-annotation requirements across all three splits. Positive localization labels and independently verified clean images enter the audit separately. Data augmentation applies mild resize, translation, rotation, flips, exposure and sensor noise. Class weights counter the larger stain cohort. Training selects the checkpoint on validation. Assessment freezes confidence on validation and evaluates on held-out test images.

```powershell
$detect = "$work/yolo11n-detect-320"
$segment = "$work/yolo11n-seg-352"
.\.venv\Scripts\python.exe -m training.assess --run $detect --data "$work/detect-dataset/data.yaml" --audit "$work/detect-dataset/audit.json" --split validation --validation-sizes 320 416
.\.venv\Scripts\python.exe -m training.assess --run $segment --data "$work/segment-dataset/data.yaml" --audit "$work/segment-dataset/audit.json" --split validation --validation-sizes 352 416
.\.venv\Scripts\python.exe -m training.assess --run $detect --data "$work/detect-dataset/data.yaml" --audit "$work/detect-dataset/audit.json" --split test
.\.venv\Scripts\python.exe -m training.assess --run $segment --data "$work/segment-dataset/data.yaml" --audit "$work/segment-dataset/audit.json" --split test
.\.venv\Scripts\python.exe -m training.benchmark --dataset $oldData --baseline $base --candidate $detect --output "$work/legacy-test-comparison.json"
.\.venv\Scripts\python.exe -m training.benchmark --dataset "$work/detect-dataset" --baseline $base --candidate $detect --output "$work/expanded-test-comparison.json"
.\.venv\Scripts\python.exe -m training.benchmark --dataset "$work/segment-dataset" --baseline $base --candidate $segment --output "$work/mask-dataset-box-comparison.json"
```

The mask report contains mask AP, as well as mask precision, recall and F1 at the frozen confidence. The legacy comparison uses the same four classes and original 214 images. The expanded comparison includes six classes. The earlier model's AP is zero for classes it could not predict. Reports retain per-source, per-class, small-defect and low-contrast results.

To verify an evaluated candidate on a second local port, pass `--port 8001 --database "$work/verification.db" --storage "$work/verification-storage"` to `scripts.run_local`. Use `--boundary-run $segment --boundary-classes Stain` when the evaluated mask model warrants enabling it for stains. The selected checkpoints serve the photo, video and camera code paths. The photo report shows mask coverage and the number of detections it covers.

### Independent line-scan benchmark

```powershell
curl.exe --fail --location --continue-at - --output "$downloads/tsfabrics.zip" https://ndownloader.figshare.com/files/59998607
.\.venv\Scripts\python.exe -m training.import_tsfabrics --archive "$downloads/tsfabrics.zip" --output "$work/tsfabrics-probe"
.\.venv\Scripts\python.exe -m training.benchmark --dataset "$work/tsfabrics-probe" --baseline $base --candidate $detect --output "$work/line-scan-test-comparison.json"
.\.venv\Scripts\python.exe -m training.texture_anomaly --dataset "$work/tsfabrics-probe" --output "$work/tsfabrics-anomaly"
```

The archive holds 93,196 real production frames from 22 sequences. The importer verifies the publisher checksum and samples 240 test frames, including 60 defective and 180 verified clean frames. It selects the middle frame of contiguous defect runs and groups recordings with the same acquisition setting. Normal cutlines are included as negative controls. The supervised models never fit on these sequences. The separate PCA anomaly experiment fits on 140 clean frames and validates on other sequences. On test it detected 44 of 60 defective frames and flagged 127 of 180 clean frames, giving 25.73% precision, 73.33% recall and 38.10% F1. The false alarm rate rules out this model for the inspection service.

### Selected release and measured results

The expanded audit accepted 5,790 images across all splits, of which 3,772 are in training. The previous detector used 747 training images. The 10-epoch full-data candidate scored 14.83% validation mAP50 and 5.33% validation mAP50–95. A six-epoch detail candidate used 950 original training images and 239 annotation-preserving close-ups. It scored 12.17% and 3.85% on the same validation images. This selected the full-data candidate. The detail trial can be reproduced with the following commands.

```powershell
.\.venv\Scripts\python.exe -m training.detail_dataset --dataset "$work/detect-dataset" --output "$work/detail-dataset"
.\.venv\Scripts\python.exe -u -m training.fit --data "$work/detail-dataset/data.yaml" --audit "$work/detail-dataset/audit.json" --weights "$base/weights/best.pt" --weights-sha256 $starter.checkpoint_sha256 --weights-source trained:transfer-textile --output "$work/yolo11n-detail-352" --epochs 6 --imgsz 352 --batch 16 --freeze 10 --lr 0.001 --warmup-bias-lr 0.001 --threads 3
.\.venv\Scripts\python.exe -m training.assess --run "$work/yolo11n-detail-352" --data "$work/detail-dataset/data.yaml" --audit "$work/detail-dataset/audit.json" --split validation --validation-sizes 352 416
```

The table uses the same box evaluator for each checkpoint and its validation-frozen confidence. Precision, recall and F1 use a 0.50 box IoU match. mAP evaluates ranked detections.

| Test images | Previous mAP50 | Expanded mAP50 | Previous F1 | Expanded F1 |
|---|---:|---:|---:|---:|
| 783 mixed-source photos | 5.43% | 19.40% | 8.38% | 15.99% |
| 214 original test images | 14.63% | 10.62% | 18.22% | 14.08% |
| 240 independent line-scan frames | 7.15% | 2.97% | 10.87% | 3.37% |

On the mixed-source test, precision improved from 11.27% to 23.29%, recall from 6.67% to 12.17%, and mAP50–95 from 2.38% to 8.54%. Low-contrast matches rose from 21 to 51 of 640. Small-defect matches rose from 43 to 45 of 657. The mixed-source gain is concentrated in factory phone photos and the selected garment COCO subset. The new detector matched zero boxes at its default setting in the 70-image CISUTAC test cohort. The separate line-scan result favours the previous checkpoint. Weaving covers the annotated line marks and structural distortions. Surface covers the annotated needle mark and yarn dust examples. Other surface defect types need evaluation.

Running both selected checkpoints through the serving inference path on the same 783 images gave 23.55% precision, 11.79% recall and 15.71% F1 at the deployed confidence. The previous detector scored 11.27%, 6.67% and 8.38%, respectively. The combined service preserved the reported stain contour. It returned zero detections on the two previously uploaded loose-thread and frayed-edge images when run with the garment review option disabled.

The segmentation run fit 1,425 images over ten epochs. Its 324-image test scored 10.62% mask mAP50. For Stain it achieved 18.75% mask AP50, 37.50% precision, 15.96% recall and 22.39% F1 at its frozen confidence. On the reported stain, preserved as a test case, the combined service produced one stain at 38.77% model confidence. The mask overlaps 91.62% of a manual reference by IoU and covers 4.10% of the image. The manual trace is a case-specific reference.

Start the two selected checkpoints with the existing inspection records. Run from `dashboard`.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_local --run runtime/data-expansion/yolo11n-detect-320 --boundary-run runtime/data-expansion/yolo11n-seg-352 --boundary-classes Stain --database runtime/attached-dataset-20261118/dashboard.db --storage runtime/attached-dataset-20261118/dashboard-storage --garment-model runtime/finished-garment/model --background
```

The segment checkpoint supplies stain contours to photo, video and webcam inspection. The other classes use boxes. On controlled line-scan captures, the previous detector remains available by passing `--run runtime/rebuild-20261118/transfer-textile`. Automatic clearance stays disabled because the expanded model's proposed clearance threshold failed the held-out clean-decision criteria.

[Mixed-source comparison](runtime/data-expansion/expanded-test-comparison.json) · [Combined inference test](runtime/data-expansion/final-service-comparison.json) · [Original test comparison](runtime/data-expansion/legacy-test-comparison.json) · [Line-scan comparison](runtime/data-expansion/line-scan-test-comparison.json) · [Detector evaluation plots](runtime/data-expansion/yolo11n-detect-320/evaluation.png) · [Mask results](runtime/data-expansion/yolo11n-seg-352/test.json) · [Photo, video and webcam verification](runtime/data-expansion/final-verification/release-verification.json) · [Live photo uploads](runtime/data-expansion/probes/final-live-photos.json)
