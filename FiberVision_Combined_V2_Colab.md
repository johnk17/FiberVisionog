# FiberVision Combined V2

The verified [dataset ZIP](dashboard/runtime/combined-v2/fibervision-combined-v2.zip) is 426,596,524 bytes. Its SHA-256 is `165b96cd24564347ee87604236eb31be288aa19355d9a079259b38a2209e5da8`. The [Colab notebook](FiberVision_Combined_V2_Colab.ipynb) pins this checksum and verifies every extracted image and label against the manifest. [Checksum file](dashboard/runtime/combined-v2/fibervision-combined-v2.zip.sha256)

## Counts and capture diversity

| Class | Train images | Added images | Train boxes | Train capture groups | Added groups | Validation images | Test images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Needle Mark | 392 | 0 | 2,130 | 7 | 0 | 115 | 73 |
| Hole | 355 | 7 | 415 | 11 | 4 | 114 | 121 |
| Stain | 390 | 9 | 666 | 20 | 8 | 89 | 89 |
| Missing Yarn | 541 | 3 | 636 | 14 | 3 | 99 | 104 |
| Clean | 536 | 7 | 0 | 18 | 7 | 147 | 110 |
| **Total** | **2,147** | **26** | **3,847** | **44** | **22** | **560** | **485** |

Multi-class images and capture groups can appear in several class rows. The training set contains 44 identified groups, up from 22 in V1, and 32 factory images whose capture identities are unavailable. Validation spans two inferred FabriD capture groups and the independent test spans nine. All V1 image and label bytes, including the 160-image baseline-only subset, carry forward unchanged. [Full per-source statistics](dashboard/runtime/combined-v2/statistics.json)

- **BDFD9 v3 adds 15 images from 15 publisher burst and near-duplicate groups.** Four visible openings map to Hole. Eight Oil Spot images map to Stain, with nine annotations. Three visually confirmed knit ladders from the publisher’s DropStitch class map to Missing Yarn. The retained Hole and Missing Yarn images come from F4 and the Stain images from F2. Each factory had one acquisition session. The defect groups therefore broaden example diversity within two factory sessions, with one session represented per added class. [Publisher dataset](https://data.mendeley.com/datasets/z49cc7zvfc/3) · [Visual decisions](docs/fabrid-accuracy/combined-v2-review.json)
- **TSFabrics adds seven clean images.** Each comes from a distinct, previously assigned training sequence group. The examples span three knit types and several lighting and speed conditions on the same capture setup. Each JPEG has publisher CSV label 1 for normal fabric without a cutline and has no cutline or defect mask. The 12 previously held-out sequence groups remain reserved. [Publisher paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12992769/) · [Dataset](https://springernature.figshare.com/articles/dataset/TSFabrics_A_Time-Series_Fabric_Dataset_for_Real-Time_Defect_Detection_on_Circular_Knitting_Machines/29573381)
- **Fabric Anomaly Recognition adds four manually boxed images.** The review localized three openings and one oil stain. These images contribute no verified capture groups. The oil image keeps the publisher’s original `oil febric (727)` spelling in its provenance. The FabriD quarantine remains excluded. [Reviewed annotations](docs/fabrid-accuracy/combined-v2-review.json)

The builder reserves BDFD9 validation and test groups and source identities, plus locally held-out BDFD9 groups. A separate check found no selected BDFD9 group linked to a reserved group through shared original filenames. The builder compares each addition to the 3,326 inherited V1 images and the other additions using exact decoded hashes and a rotation/mirror perceptual screen. BDFD9 additions also pass the screen against 362 reserved BDFD9 images. TSFabrics additions pass against all 465 previously sampled validation and test frames. The perceptual thresholds are Hamming distance ≤8 and mean RGB absolute error ≤7 for the existing reference sets, and ≤10 for both measures between additions. The screen found zero matches. TSFabrics independence is established at the sequence group level. Roll identities are unavailable. [Builder](dashboard/scripts/build_combined_v2.py)

## Run in Colab

1. Upload `fibervision-combined-v2.zip` to **My Drive/FiberVision** and open the notebook in a fresh GPU runtime.
2. The default `MODE = "baseline"` scores the existing FabriD checkpoint on the original training subset at 640 and on validation at 640 and 960. Its reports go to `My Drive/FiberVision/baselines/combined-v2/fabrid-v5-original`. Switch directly to `MODE = "new"` if you only want the new run.
3. Use `MODE = "new"` for the FP32 learning diagnostic followed by full YOLOv8s fine-tuning from the bundled official COCO weights. Start at the configured 960 input size and batch 4. The inherited recipe uses Ultralytics 8.4.203, `amp=False`, `freeze=0` and AdamW. Validation milestones are saved at epochs 5, 10 and 15. By default the notebook pauses after saving epoch 15.
4. Use `MODE = "resume"` with the same run name and image size after a review pause or reconnect. The notebook reloads the native AdamW optimizer and epoch from Drive. Each completed epoch syncs `last.pt`, `best.pt`, `results.csv` and `args.yaml` under `My Drive/FiberVision/runs/combined-v2/combined-v2-yolov8s-fp32`. Work after the last successful sync may need to rerun.
5. For the completed run, select `MODE = "evaluate"` and enable `RUN_FINAL_TEST` to score the original test split at the validation-selected operating point. Enable `EXPORT_SELECTED_MODEL` after reviewing the results to save the candidate and its evaluation evidence within the V2 run.

## Verification

The published ZIP passed a separate SHA-256, CRC, manifest, label geometry and split-preservation check. The notebook passed schema and Python syntax validation. Its staging code extracted the actual ZIP, and the pinned Ultralytics detection loader read all 2,147 training, 560 validation and 485 test images with zero corrupt files and matching class IDs and box coordinates. [Native loader check](dashboard/runtime/combined-v2/native-colab-check.log)

A CPU fixture exercised FP32 training, checkpoint publishing to a local Drive substitute, native AdamW resume, baseline evaluation, independent-test gating and export. The diagnostic advanced from AdamW step 2 to step 4 and changed pretrained backbone, neck and head tensors. The pause/resume fixture restored step 2 and finished at step 6. Live Colab GPU training and model accuracy measurements are pending. [CPU fixture check](dashboard/runtime/combined-v2/local-colab-test.log)

To rebuild from the same local publisher archives and review ledger, run from the repository root. The builder refuses to replace an existing final ZIP.

```powershell
.\dashboard\.venv\Scripts\python.exe .\dashboard\scripts\build_combined_v2.py build --output .\dashboard\runtime\combined-v2-rebuild
.\dashboard\.venv\Scripts\python.exe .\dashboard\scripts\build_combined_v2.py verify --output .\dashboard\runtime\combined-v2-rebuild
```
