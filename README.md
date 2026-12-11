# AI4NG.MVEP

Phase 1: a minimal, host-independent wrapper around the existing Unity Attempt4 mVEP trainer. No mathematical changes. No AWS deployment or new API yet. The next host is Lambda; later migration to neubiq should not change the model algorithm/version or serialization contract.

## Build and train

Requires .NET 8 SDK/runtime (same target as the existing classifier API). From this folder:

```powershell
dotnet build AI4NG.MVEP.sln -c Release
dotnet run --project src/AI4NG.MVEP.Console -c Release -- train --input local-data/data.csv --fs 250 --output artifacts/classifier.json
```

Sampling frequency is required; use the recorded frequency, not necessarily 250. The defaults match `MvepRealtime.BuildTrainerSettings()` in `_Scripts.rar`: zero-based EEG columns 3–7 (D–H), trigger 9 (J), stimulus codes 11–15, cue codes 51–55, three best channels, five flashes and five-epoch averaging, across-channel filtering enabled. Legacy trainer gap 1.5 s and Kaiser-only resampling disabled. Use `--help` to see overrides. For historical MATLAB datMVEP exports, set columns/trigger/cue/label configuration explicitly; e.g. `--channels 0,1,2,3,4,5,6,7,8,9,10,11 --trigger-column 12 --stim-base 0 --cue-base -1` if that matches the recording.

Outputs: JSON with model parameters and metrics, and `_PM.csv` in the original format. Model channels are one-based, bias first, then 9 weights per channel. JSON LOO is a fraction; PM LOO is a percentage. Training config is exported for reproducibility; actual online flash count and reset policy must be confirmed separately. Core has no Unity or AWS dependencies. Five files are byte-identical copies, with SHA256 provenance in docs/legacy-sha256.txt. The adapter validates basic shape and finite output; the original permissive parser and algorithm are intentionally unchanged. Only use controlled, headerless numeric CSV fixtures initially.

## Parity gate

1. Run the original Unity trainer on the same recording using identical settings, and save its `_PM.csv` separately. Do not regenerate the reference using this wrapper.
2. Run:

```powershell
dotnet run --project src/AI4NG.MVEP.Console -c Release -- train --input local-data/data.csv --fs 250 --output artifacts/classifier.json --reference-pm local-data/original_PM.csv
```

Exit code 0 = successful training and (if specified) parity; 1 = error; 2 = reference mismatch. Comparison checks selected channel order, sampling frequency, ctype, every weight and LOO if the reference contains it. Default numeric tolerances: absolute 1e-10, relative 1e-8. Review max absolute weight difference, per-channel LOO and labels separately against the original results. Repeat on actual 125/250 Hz recordings as applicable, then repeat on Lambda. No recordings or expected PM files were supplied in the source archive used for this starter; the reference parity gate is not yet run. Do not commit participant recordings or outputs.

## Layout

- `src/AI4NG.MVEP.Core/Legacy`: original Attempt4 trainer and prediction source.
- `src/AI4NG.MVEP.Core/TrainingService.cs`: shared training and serialization adapter.
- `src/AI4NG.MVEP.Console`: CLI for baseline validation.
- `docs/integration.md`: phased AWS plan grounded in the T1 and classifier API repositories.
- `infra/mvep-classifier-table.yaml`: proposed, not deployed DynamoDB CloudFormation template.

## Roadmap

- [x] Extract unchanged Attempt4 sources and write console wrapper.
- [ ] Build and execute on actual test data; compare against Unity-generated reference.
- [ ] Add Lambda host and verify equivalent outputs with S3 inputs.
- [ ] Implement idempotent DynamoDB persistence and deploy reviewed table.
- [ ] Add mVEP branch to existing Step Functions; preserve MI flow.
- [ ] Amend existing authenticated classifier API and client model loading.
- [ ] End-to-end test, then evaluate algorithm changes separately.

This starter was not compiled in the preparation environment (no .NET SDK installed). CI below builds it when pushed to GitHub, but does not establish scientific or reference parity without fixtures.
