# simpleKT serving pilot

The local AI service uses a genuine simpleKT ONNX artifact with the Target
Correctness policy at 0.70. This package enables integration testing of the
existing three Bubble practice exercises. It does not establish recommendation
quality or satisfy the full RBL research evaluation.

## Package and provenance

- Manifest: `.runtime/ai-research/simplekt-serving/manifest.json`.
- Architecture: `simplekt`; version: `game-experimental-36a31fc69a53`.
- Source checkpoint: `bubble-smoke-reload-20261103/experimental-simplekt.pt`
  retained under the sibling AdminUI repository's research runtime.
- Training: 1 learner, 59 observations, 2 optimizer steps. The original dataset
  contains 38 minigame and 21 supplementary observations; it has no validation
  or test learners. These are pipeline-development weights, not a quality-approved
  educational model.
- Input contract: `bubble-board-v1`, `first_swap_opportunity`,
  `historyScope: all_verified_bubble`, and `bubble.next_swap.v1`.
- The prediction concerns the first response at the candidate's first required
  swap. It is not a probability of completing an entire difficulty level.
- All three current practice candidate question IDs occur in the original
  training vocabulary. Each candidate had only one training observation.

The source checkpoint, source archive, and original dataset hashes were checked
before export. The checkpoint and vocabulary were not altered. The newer
`bubble-minigame-trial-001` checkpoint was not selected for this integration
package because none of the three practice candidates occurs in its training
vocabulary. Its independent usefulness remains a separate research question.

## Reproduce the export

Run from the AI repository with the research environment and original source
archive available. The output directory must be new; the exporter refuses to
overwrite an existing package.

```powershell
$sourceRoot = '../AlgoVenture_AdminUI/.runtime/ai-research'
$sourceArchive = 'C:/Users/Nhat Minh/Desktop/DOCUMENT/CSEDM/Bản 2/CSEDM_FRESH_V2_M01_FULL.zip'
& .runtime/ai-research-venv/Scripts/python.exe research/export_game_onnx.py `
  --experimental `
  --experiment "$sourceRoot/experiments/bubble-smoke-reload-20261103" `
  --dataset "$sourceRoot/game/dataset" `
  --observations "$sourceRoot/game/observations.jsonl" `
  --archive $sourceArchive `
  --history-scope all_verified_bubble `
  --output .runtime/ai-research/simplekt-serving-reproduced
```

The frozen checkpoint SHA256 is
`36a31fc69a538091ac6f7f6dc24888d558c9f00963f280a0f2c04b96d74eb8f4`.
The exported ONNX SHA256 is
`2f501d13192c7700322701dda849904503a39acffe5818230f9cbe6086faa1ce`.
The latter matches the previously exported ONNX from these exact weights.

## Verification and limits

The export checks native PyTorch, portable PyTorch, and ONNX predictions over
the original training sequence and ten variable-length/batch cases. The maximum
absolute probability error was `5.960464477539063e-08`, below the `2e-5`
tolerance. Flipping the candidate's placeholder response does not change its
prediction, and TC candidate selection matches before and after export.

The manifest preserves `deploymentMode: experimental`,
`deploymentPurpose: integration_pilot`, and `validation.status: deferred`.
The service must report `qualityValidated: false`. Export parity is technical
evidence only; it is not evidence of calibration, learning gains, or generalisation.

TC chooses the closest available probability to 0.70, even if every candidate
is far from 0.70. The target is not an accuracy score or a guaranteed success rate.
New board IDs require compatible training/vocabulary coverage. The experimental
loader reports skipped unknown history and must not invent an embedding for an
unknown candidate. This model covers Bubble practice only; it does not support
other algorithms or the `bubble_level_completion` endpoint.

Before claiming a complete adaptive learning product, train and evaluate on
sufficient representative learners and supported candidate exercises, retain
learner-disjoint evaluation, assess calibration and sequencing utility, and
document the supported knowledge components. The RBL proposal's public-dataset
experiments and programming-aware model contribution require their own evidence;
this local pilot does not replace them.
