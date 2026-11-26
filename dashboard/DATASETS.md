# FabricVision dataset and annotation reference

## Fabric Defects v4 refresh

The new [Fabric Defects v4](https://universe.roboflow.com/defect-dataset/fabric-defects-77bcs/dataset/4) export is under `data/expanded/raw`. Its README lists CC BY 4.0 and three augmented training variants per original capture. The audit validated all **3,448 files**, representing **1,330 named captures**, including **312 captures** with publisher loose-thread labels.

The release retains all 14,700 previously accepted images and adds **484 v4 images**, giving **15,184 images across 18 classes**. The new images contribute 470 train, 5 validation and 9 test examples. V4 capture dates are disjoint across the new splits. Held-out v4 images come from the publisher's unaugmented validation files. The existing combined splits and separate Mendeley holdout remain protected.

The reviewed v4 additions include **11 loose-thread images and 12 annotations**. Seven images and seven annotations are for training. One added training image and one validation image clearly show a loose strand beyond an edge. The combined training split now has **20 LooseThread images and 20 annotations**. The v4 source is grayscale, and ambiguous loose-thread labels, incomplete mappings and repeated augmented variants stay outside the combined release. New classes preserve the distinctions between OpenSeam, Snag and DamagedSelvedge.

Use `data/expanded/fabric-v4-refresh/fibervision-expanded-gpu.zip` with the [version-aware Colab notebook](notebooks/expanded-yolov8m-colab.ipynb). At batch 8 the new Drive run folder is `MyDrive/FiberVision/yolov8m-640-t4-65b1ec1a845e-b8`.

## Textile Defects refresh for Colab T4

The two extracted folders are `Textile defect datasts.v1i.yolov8` and `Textile defect datasts.v2i.yolov8`. Their YAML files identify versions of the same project, `ds-gfhaj/textile-defect-datasts`, under CC BY 4.0. The separate `defect-dataset/fabric-defects-77bcs` export was absent from the project data when the refresh was built. v1 has 210 originals with 28 classes. v2 has 647 exports with 26 classes, including publisher rotation variants. The raw audits retain the publisher class, normalized polygon or box, split, and file identity for each instance.

The refresh preserves all **14,560 existing images**, adds **132 Textile v1 photographs** and **8 reviewed Textile v2 representatives**, and totals **14,700 images in 15 classes**. Its train, validation, and test counts are **9,604, 2,771, and 2,325**. The 3,243 verified clean images and the separate 153-image legacy benchmark are retained. Identified views of the same fabrics share a split, and exact decoded duplicates are checked across the combined dataset. Near-duplicate checking and visual grouping reduce overlap risk. The publishers do not supply complete physical garment IDs.

| LooseThread coverage | Images | Annotations |
|---|---:|---:|
| Train | 13 | 13 |
| Validation | 3 | 5 |
| Combined test | 2 | 4 |
| Separate Mendeley test | 2 | 2 |

Only visibly confirmed uncut strands are mapped to LooseThread. Two of the 13 training examples are v2 representatives. The reviewed labels mostly cover threads lying across fabric and seams. Only isolated examples clearly protrude past a garment boundary. Three ambiguous v1 photos and partially mapped photos were excluded. RawEdge and OpenStitch retain separate classes. A frayed stitch visible in v2 was annotated as BrokenStitch by the publisher, so it remains in that class.

The current YOLO11n localized zero of six held-out loose-thread regions at IoU 0.50 using its ThreadError output as a proxy. Full-frame 640-pixel inference and overlapping tiles produced the same zero matches at the deployed 15% threshold. The probe code in `training/tile_probe.py` can be replayed on the candidate. The configuration was evaluated without changing the application or confidence threshold.

The **updated GPU ZIP** is `D:\FiberVision\FiberVision-main\data\expanded\roboflow-refresh\fibervision-expanded-gpu.zip`. The updated [Colab notebook](notebooks/expanded-yolov8m-colab.ipynb) extracts the verified ZIP to the runtime disk and saves T4 training state to `MyDrive/FiberVision/yolov8m-640-t4-8bbd38951d49-b8`. It freezes backbone layers 0–9 for feature extraction, then evaluates a lower-rate trial with deeper layers unfrozen and selects by validation mAP@50–95. Augmentation uses modest geometric and color changes to preserve thin features. The starting profile uses batch 8, two data-loader workers and mixed precision. If memory is exhausted, select batch 4 and start in the resulting new run directory. Restarting the notebook with the same ZIP, batch and suffix resumes the last saved epoch.

## Expanded dataset and GPU experiment

The expanded artifacts are under `D:\FiberVision\FiberVision-main\data\expanded`. The raw directory holds publisher archives and hard links to existing verified copies. The processed directory holds YOLO adaptations and the separately held-out LangFabric benchmark. The combined dataset's `audit.json` and `manifest.jsonl` record the exact version, source, group, split, training class, accepted count, and reason for each exclusion. The review directory contains annotated publisher examples. The normal index points to publisher-verified clean images and includes a small sample of hard-linked originals.

| Source | Access and use in this expansion |
|---|---|
| [Fabric Defects](https://universe.roboflow.com/defect-dataset/fabric-defects-77bcs) and [Textile Defects](https://universe.roboflow.com/ds-gfhaj/textile-defect-datasts) | Both list CC BY 4.0. The official anonymous API routes returned 401 and Universe ZIP routes returned 403. Sign in, choose Dataset → Download Dataset → YOLOv8 ZIP, and save Fabric Defects v1 and Textile Defects v2 under `raw`. For automation, use a Roboflow **private workspace API key** with access to the dataset or an authorized fork. |
| [Fabric Defect COCO v1](https://doi.org/10.17632/y62b4pfyz2.1) | CC BY 4.0. Verified archive, with COCO boxes. Retained supported unaugmented garment examples. The dated 2024-05-08 session is reserved. Two visually verified loose-tail regions are in the external benchmark. |
| [AITEX AFID](https://www.aitex.es/afid/) | Publisher research terms and citation request. The raw defective image, clean image and mask archives are preserved. Reused the mask-derived boxes and fabric-grouped normal and defective crops. |
| [StitchingNet](https://data.mendeley.com/datasets/6tdthsjgfc/1) | CC BY-NC 4.0. Downloaded the [publisher’s Zenodo archive](https://zenodo.org/records/20352813) and verified its MD5. The 14,565 image-level labels support classification research. StitchingNet and StitchingNet-Seg share the sewing acquisition, so the classification archive stays out of the detection data. |
| [StitchingNet-Seg v5](https://doi.org/10.6084/m9.figshare.31222708.v5) | CC BY 4.0. Reused the verified archive with 10,836 original 224-pixel images and masks. Mapped broken stitch, skipped stitch and thread sagging separately. Combined pinched fabric, crooked seams and overlapped stitches into SeamDefect. Omitted the ambiguous combined class Stain and damage. Fabric-family splits keep benign and defective views of a fabric together. |
| [FabriD v3](https://doi.org/10.17632/vncdwps24r.3) and [BDFD9 v3](https://doi.org/10.17632/z49cc7zvfc.3) | CC BY 4.0. Reused hash-verified publisher downloads for holes, stains, weaving or surface marks, broken yarn, and knots. Retained publisher capture groups and checked repeats. |
| [LangFabric](https://doi.org/10.6084/m9.figshare.31878400) | Downloaded and checked publisher MD5. Figshare lists CC BY 4.0 and the authors describe academic and research use. Converted published masks into a separate raw-textile benchmark. Raw bad-edge regions use EdgeDamage. They represent raw fabric, with no inference about garment fraying. |
| [TSFabrics](https://doi.org/10.6084/m9.figshare.29573381) | CC BY 4.0. Reused the existing grouped line-scan images for a normal-only anomaly study. |
| [Automated Sewing Defect Detection data](https://zenodo.org/records/19062236) | The authors require prior notification by email. Excluded from collection and training. |

The pre-existing exact pixel and capture-ID checks remain in place. Imperceptibly close images can be genuine successive stitch captures. Within the same StitchingNet-Seg split, unique publisher captures survive perceptual similarity. The cross-split similarity screening still applies. The source audit describes its evidence and does not establish that all physically related textiles have been identified.

The reviewed combined dataset has **14,560 images** and **12 detection classes**. Its 9,517 train, 2,735 validation and 2,308 test images include 3,243 verified clean images. The original source contributes 522 train, 490 validation and 153 test images. Two empty BDFD9 labels were quarantined after visual review found a visible hole in one of those images. The verified 153-image prior benchmark remains separate. Neither of the two reviewed loose-tail images enters the combined dataset. The LangFabric edge benchmark includes 99 damaged-edge images across two raw-fabric textures. Those two textures provide insufficient independent groups to train, validate and test a new garment fray class.

At the deployed 15% threshold, the incumbent flagged 219 of 578 publisher-verified clean test images. It localized zero of the two loose tails at IoU 0.50 using ThreadError as a proxy. The two regions come from one acquisition session. No dedicated LooseThread model is trained from that cohort.

The built-in converters accept normalized YOLO boxes and polygons. A source configured with `label_format: voc` reads Pascal VOC XML from its label directory and checks image dimensions and inclusive coordinates. The garment and stitching importers normalize publisher COCO boxes. AFID and LangFabric use mask-derived boxes. Publisher segmentation masks remain in the raw archives. Classification-only images are excluded from detection.

### Reproduce

On a fresh expansion directory containing the pinned raw archives, run from the dashboard directory:

```powershell
.\.venv\Scripts\python.exe -m training.build_expanded --output ../data/expanded
.\.venv\Scripts\python.exe -m scripts.package_expanded --root ../data/expanded --output ../data/expanded/fibervision-expanded-gpu.zip
```

For GPU training, open [expanded-yolov8m-colab.ipynb](notebooks/expanded-yolov8m-colab.ipynb). It extracts the bundle to the GPU runtime, writes checkpoints to Drive and runs the same two-stage training and evaluation as `scripts.train_expanded`. The legacy test images and loose-tail probe remain separate from training. Run the notebook's comparison cell after training. A replacement requires held-out improvement and sufficiently broad loose-thread evidence.

The available Windows Python environment is CPU-only. A one-epoch 640-pixel run on a small real-image fixture tested model loading, backbone freezing and checkpoint writing. Its results describe smoke testing only. The full GPU run and candidate test metrics are pending. The current validated detector remains in service. The separate PatchCore-style line-scan probe achieved 83.3% recall and 27.8% false alarms on 240 held-out line-scan images and has no production garment integration.

## Sources used

| Source | Rights and provenance | Use |
|---|---|---|
| [Roboflow Fabric defect detection v2](https://universe.roboflow.com/yolov7-vdg8u/fabric-defect-detection-jdyz3/dataset/2) | CC BY 4.0, published by yolov7 | Attached archive. Cut, Hole, Stain, ThreadError boxes and polygons. No verified clean captures. |
| [AITEX Fabric Image Database](https://www.aitex.es/afid/) | The publisher makes the archives available for research and requests citation of Silvestre-Blanes, Albero-Albero, Miralles, Pérez-Llorens and Moreno, *AFID: A Public Fabric Image Database for Defect Detection*, DOI 10.2478/aut-2019-0035. Industrial reuse terms were not established. | Research training and assessment. Masks become enclosing boxes for the detector. Clean strips are verified by the publisher's label. Fabric families 01 and 03 are reserved for validation and test, respectively. Crops inherit the fabric and capture identities. |
| [StitchingNet-Seg v5](https://doi.org/10.6084/m9.figshare.31222708.v5) | CC BY 4.0. Cite Kim et al., *StitchingNet-Seg: a semantic segmentation dataset of industrial sewing stitch defects*. | Additional training and fabric-disjoint evaluation for thread defects. Use publisher COCO boxes for skipped stitch, broken stitch and thread sagging, plus explicitly labeled normal seams. Reserve Cotton-Poly for validation and Linen-Poly and Denim-Poly for test. The images are controlled 224 px seam close-ups. |
| [FabriD v3](https://doi.org/10.17632/vncdwps24r.3) | CC BY 4.0. Ahmed, Ahmed, Mahzabin and Islam. 2,407 original images with masks or explicit clean labels. | Used for detection and segmentation. Keep related timestamp groups together. Map missing yarn to ThreadError and needle marks to Surface. |
| [BDFD9 v3](https://doi.org/10.17632/z49cc7zvfc.3) | CC BY 4.0. 1,088 real factory images with grouped split assignments. | Use publisher boxes for detection. Use polygons only for images whose source metadata confirms every instance was outlined by an annotator. Some exported polygons are rectangular conversions of boxes. |
| [CISUTAC holes](https://huggingface.co/datasets/wargoninnovation/Garment_condition_holes) and [CISUTAC spots](https://huggingface.co/datasets/wargoninnovation/Garment_condition_spots) | CC BY 4.0. Wargön Innovation. 761 and 906 exported image-label pairs, including repeat views or exports. | Detection only. Keep the publisher validation garment IDs for test. Hold separate garment IDs for validation. Exclude shared IDs across partial-label tasks and unlabeled negatives. |
| [Fabric Defect v1](https://doi.org/10.17632/y62b4pfyz2.1) | CC BY 4.0. 2,468 exports include augmented variants. | Use supported garment holes, color defects and sewing errors for detection. Keep similar captures together. Reserve the reported stain and its date group for test. |

## Sources investigated

| Source | Findings and decision |
|---|---|
| [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | CC BY-NC-SA 4.0. Industrial anomaly benchmark with clean controls and pixel labels. Textile-like categories are useful for anomaly research. Excluded from this detector's training. |
| [DAGM 2007](https://hci.iwr.uni-heidelberg.de/content/weakly-supervised-learning-industrial-optical-inspection) | CC BY 4.0. Synthetic textures and approximate masks. Excluded from a real-fabric supervised run. |
| [KolektorSDD2](https://www2.vicos.si/resources/kolektorsdd2/) | CC BY-NC-SA 4.0. Non-textile industrial surface defects. Excluded. |
| [FabricSpotDefect](https://doi.org/10.17632/6574nhzm8x.1) | CC BY 4.0. The paper reports 1,014 original smartphone images and separate augmented exports. The publisher file queries did not supply a usable archive in this environment. |
| [TILDA](https://lmb.informatik.uni-freiburg.de/resources/datasets/tilda.en.html) | Real textile textures. Image descriptions are suitable for class-level research. Verified localization annotations and industrial reuse terms were unavailable. |
| [Fabric Anomaly Recognition](https://doi.org/10.17632/h2ytgy2pmb.1) | CC BY 4.0. Real factory images of holes, broken ends and oil stains. The publisher file query did not expose a usable archive. |
| [TSFabrics](https://doi.org/10.6084/m9.figshare.29573381) | CC BY 4.0 dataset. Grayscale circular-knitting production sequences with defect and cutline masks. Reserved as an independent, sequence-aware benchmark for the expanded candidates. |
| [Multi-Class Fabric Defect Detection Dataset](https://www.kaggle.com/datasets/ziya07/multi-class-fabric-defect-detection-dataset) | Kaggle's public metadata lists version 3 as CC0. The acquired archive contains 3,067 class-folder images without localization labels. It includes AITEX-style filenames and processed variants. Excluded pending source and overlap review. |
| [LUSITANOv2](https://zenodo.org/records/22150068) and [RAW-FABRID](https://doi.org/10.17632/db6g85xsyg.1) | Useful line-scan anomaly data with clean examples. Their binary annotations cannot establish six separate defect types. |
| [New fabric DD](https://universe.roboflow.com/fabric-defect-detection-5jklr/new-fabric-dd-mw2sy) | CC BY 4.0 listing includes weaving, abrasion and crease labels. The publisher lists zero exported dataset versions. No training samples were acquired. |
| [Fabric Defect Dataset 757](https://github.com/lonlonago/Fabric-Defect-Dataset-757-imagesVOC-YOLO-format) | The public repository describes VOC and YOLO annotations. Full dataset access is paid. |
| [SutaSet](https://ar.iub.edu.bd/handle/11348/1602) | The thesis describes oriented boxes for frayed and snagged threads. The repository supplies the thesis and describes a planned dataset release. A downloadable archive with reuse terms was unavailable. |
| [Garments Fault Detection v1](https://universe.roboflow.com/hasan-78w9l/garments-fault-detection-dxlgc-3gm1i/dataset/1) | CC BY 4.0 listing with Uncut Thread, Raw Edge and Open Seam polygons. The public download route returned HTTP 403 in this environment. |

## Collection and release of additional classes

Collect original images and sequences from multiple independent fabric rolls, production lots, weave patterns, cameras and lighting conditions. Store the roll or capture session, camera, resolution, fabric construction, exposure, source licence, and inspector decision with every image. Include clean patterned fabric, seams, and lighting variations to expose common false positives.

Use one reviewed label for each visible region and an explicit image-level clean label for reviewed negative examples. Use tight boxes for detection and polygons for area measurements. Mark ambiguous or truncated defects for review. Preserve the original subtype. A broken isolated yarn belongs to ThreadError. Repeated or systematic warp and weft pattern distortion belongs to Weaving. Creases, wrinkles, scratches and abrasions belong to Surface when the inspection specification treats them as defects. Document exceptions with textile inspectors before mapping subtypes between datasets.

Export YOLO datasets with train, validation and test assignments by roll or capture session. Document verified empty labels, add a source-specific class map and group metadata to the preparation manifest, then rebuild the audit. Review class support by independent capture group and by subtype before release. The current candidate region counts were 0 training, 1 validation and 4 test for Weaving, and 47 training, 3 validation and 5 test for Surface. These categories failed the split-support check. The four supported classes still need coverage across distinct subtypes and factory conditions.

For loose-thread inspection on finished garments, capture both whole-item phone photos and close-ups of the same physical defect. Keep every view of the same garment in the same group, along with its neighboring video frames. Include confirmed dangling sewing tails, snags on the fabric face, and unacceptable edge fray. Include accepted raw hems, normal seams, clean folds and similar textured backgrounds as negatives. Document which frayed edges are intentional under the product's quality specification. Annotate the extent of each visible defect and retain the original resolution. Keep a phone, garment lot or inspection station out of training for an independent test.
