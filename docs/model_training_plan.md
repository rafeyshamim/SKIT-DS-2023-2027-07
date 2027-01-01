# Model training plan: lung nodules, benign or malignant

Start point: 3D CNN from pull request 27, test AUC 0.886 (0.841 to 0.924), sensitivity 0.72, 18 of 64 malignant nodules missed. One training run took 334 s on the CPU.

## 1. Agree and freeze
- The team reviews and merges pull request 27; two classes stay: Benign, Malignant
- Main goal: miss fewer malignant nodules at the same specificity (0.88), not a higher accuracy
- The old test split has been used once. New ideas are compared on training + validation only

## 2. Better measuring first
- 5-fold cross-validation with 3 seeds; report mean and spread, AUC, sensitivity at 0.88 specificity, calibration
- One results table (CSV) that every run writes to, with settings, seed and git commit
- Add `--device cuda` and mixed precision; the RTX 3050 has 4 GB, so watch the batch size

## 3. Cheap improvements on the present data (1,158 training crops)
- One change at a time: small rotations and zoom, focal loss, a small 3D ResNet, average of 5 models
- Try the 64-voxel version of NoduleMNIST3D; first check which area in mm it covers
- Keep a change only if it wins on the mean over all folds

## 4. Real CT scans: LIDC-IDRI
- About 1,000 patients and 125 GB: start with a part, cut out nodules, delete the raw scans
- Malignancy = mean of the radiologists' ratings; unclear nodules (rating 3) left out and counted
- NoduleMNIST3D comes from the same patients: split by patient, and never mix it with the new test set
- Resample to 1 mm, one fixed HU range, the same code in training and backend

## 5. Final model
- Choose the threshold on validation, then run the new test set one time
- Export ONNX, compare with PyTorch, update metrics file, backend tests, README and model limits
- Check the activation maps of missed nodules by eye; show wrong cases in the report

## Not in this plan
- Finding nodules in a whole scan, brain tumours (BraTS), any medical use
- Open for the team: who does which part, the college dates, and the scans in the public repository

First step after your OK: part 2, because nothing can be compared without it.
