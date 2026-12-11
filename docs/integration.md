# AWS integration plan — proposed, not deployed

## Baseline inspected

- T1 infrastructure: https://github.com/hss70/AI4NG_T1_TA_TM/blob/main/infra/trainingPipelineTemplate.yaml
- T1 state machine: https://github.com/hss70/AI4NG_T1_TA_TM/blob/main/infra/EEGProcessingStateMachine.asl.json
- T1 classifier writer: https://github.com/hss70/AI4NG_T1_TA_TM/blob/main/src/lambdas/classifierProcessor/app.js
- S3 event/session identity: https://github.com/hss70/AI4NG_T1_TA_TM/blob/main/src/lambdas/s3EventProcessor/app.js
- Existing API: https://github.com/hss70/AI4NGClassifierLambda/blob/main/src/AI4NGClassifierLambda/Services/ClassifierService.cs
- Existing DTO: https://github.com/hss70/AI4NGClassifierLambda/blob/main/src/AI4NGClassifierLambda/Models/Classifier.cs

T1 writes FBCSPClassifierParameters using numeric classifierId and sessionId, string userId/sessionName, numeric epoch-millisecond timestamp, fileName, s3Key, peakAccuracy, errorMargin, timeInfo, resultsTable and paradigm-specific maps (eeg, csp, cf, mi). Its API queries UserIdTimestampIndex and SessionIdTimestampIndex. The session ID is provided by s3EventProcessor as a string representation of a numeric hash; do not regenerate it in the worker. T1 uses a time/random classifier ID; its retry path can produce duplicates.

## Phase 2 — Lambda wrapper (after console reference parity)

Add src/AI4NG.MVEP.Lambda, targeting the supported runtime selected at deployment, referencing Core. No public API Gateway for training. Use S3 and Lambda libraries, keep AWS code out of Core. Suggested direct Step Functions payload (illustrative):

```json
{"s3Bucket":"input-bucket","s3Key":"user/session/session.zip","userId":"user","sessionName":"session","sessionId":"12345"}
```

Read the archive via S3 into an invocation-specific temporary directory or stream; inspect entries rather than trusting paths, enforce size limits, require an unambiguous data CSV and metadata JSON, validate sampling frequency and montage. Derive/check userId/sessionName against trusted key and session record. Configure actual entry names after inspecting a real upload. Call TrainingService.Train with explicit settings; store JSON and PM under a versioned result prefix in the configured results bucket. Return identifiers, artifact keys, and summary metrics, not EEG data or large binary output. Clean up temporary files. Throw exceptions for failures so Step Functions catches them. Benchmark runtime and memory before choosing Lambda allocation; fall back to ECS if Lambda limits are unsuitable.

Run identical fixture in console and Lambda and compare model channels, fs, ctype, all weights, binary LOO and per-channel LOO, selections and labels. Do not change legacy filters/baseline/trial handling until parity is established. Avoid logging EEG or full parameter payloads.

## Phase 3 — DynamoDB

Proposed separate MVEPClassifierParameters table (template in infra/) for minimal changes and MI backwards compatibility. Same PK and indexes as T1; table name supplied by environment variable, not hard-coded in training code. Future neubiq migration can consolidate tables or change storage without touching Core.

| Attribute | Dynamo type | Meaning |
|---|---|---|
| classifierId | N | Numeric ID compatible with API long; allocate once per logical job |
| sessionId | N | Existing pipeline ID |
| userId | S | Trusted participant identity |
| sessionName | S | Existing S3 session name |
| timestamp | N | UTC Unix milliseconds, fixed for this classifier |
| paradigm | S | MVEP |
| schemaVersion | N | 1 |
| algorithmVersion | S | attempt4-ld2-v1 |
| fileName | S | classifier.json |
| s3Key | S | Full key of JSON result |
| mvep | M | TrainingOutput.parameters, preserving channels/weights order |
| metrics | M | binaryLooAccuracy (fraction), looPerChannel, selections, targetsUsed |
| pmS3Key | S | Optional legacy PM artifact |
| inputS3Key | S | Source recording key (optionally version/ETag) |
| trainingJobId | S | Stable logical job key, including algorithm/settings version |

Within mvep: channels and eegColumns = L of N; weights = L of N (bias first, full double precision); cType, fs and numeric configuration = N; filterAcrossChannels and kaiserOnlyResample = BOOL; targetOrder optional L of N (omit if null). Keep output channel indices one-based and input column indices zero-based. Use native Dynamo maps/lists, invariant round-trip numeric conversion, reject nonfinite numbers. Do not store binary LOO as T1 peakAccuracy or invent errorMargin. Different metrics have different meaning. Exact field names align with console JSON.

Idempotency: settle allocation with the existing pipeline before deploying; use an upstream stable numeric classifierId or a conditional job-to-ID mapping, retry the same ID and artifact prefix, and guard against cross-user or cross-session collisions. Do not reuse Date.now()+random per retry. Explicit retraining should be a distinct job. Record SUCCESS only after durable results; make notification retries safe. The template is a design draft; no writer or resources deployed.

## Phase 4 — Step Functions

Current flow: ExtractSessionInfo -> RecordProcessingStart -> CheckSkipECS -> LaunchECSTask -> manifest/T1-specific checks -> ProcessClassifier -> NotifyClassifierReady -> CheckForMetadata -> RecordSuccess. Failures use RecordFailure / FailExecution.

Add a metadata-reading/validation state before the paradigm choice. Existing uploads need a verified legacy default or explicit MI metadata; unknown or ambiguous paradigm should fail instead of silently routing. Proposed mVEP branch:

1. TrainMVEP (Lambda) with explicit bucket/key, user/session identity.
2. PersistMVEPClassifier (either a small writer Lambda as T1 does, or an AWS adapter in the training Lambda; choose after parity). Persist artifact keys and metrics.
3. NotifyClassifierReady (reuse SNS; preserve existing attributes and add paradigm if consumers permit).
4. RecordSuccess (reuse status table). Do not fall through into T1 CheckForMetadata because it requires manifestOutput; if shared metadata processing is needed, explicitly populate compatible data first.

Keep the MI branch unchanged. All mVEP tasks catch failures into RecordFailure. Update IaC roles with narrow S3 read/write, Dynamo table/index and Lambda invocation permissions. Retain existing private networking and check VPC endpoint configuration. No Step Functions changes have been applied.

## Phase 5 — classifier API

Extend AI4NGClassifierLambda rather than hosting another HTTP API. Current API uses one CLASSIFIER_TABLE environment variable, a numeric classifierId route, T1-specific projection (`cf`) and T1 DTO with A0/A1. Proposed backward-compatible contract:

- Existing calls without paradigm continue to return MI results.
- Add optional `?type=MVEP` on list, by-ID and by-session lookups (or explicit mVEP routes if current clients require it). Dispatch to configured MVEP_CLASSIFIER_TABLE. Do not mix colliding IDs between tables without a paradigm discriminator.
- Use same two GSIs and owner checks; require owner attribute to be present for direct get, paginate query results and handle Dynamo filter/Limit correctly.
- Expose mvep model parameters in a dedicated DTO; include paradigm/schemaVersion/algorithmVersion and metrics. Use doubles, not floats. Keep MI DTO and graph endpoints unchanged.
- Do not expose raw EEG or arbitrary S3 keys; do not log full Dynamo items. Preserve existing auth/authorization checks; verify researcher permissions separately.

## Phase 6 — client and deployment gate

Load JSON (or use legacy PM for initial debugging), set compatible OnlineSettings, initialise realtime processor, verify online replay against the original client. Check real game CSVs and 125/250 Hz as applicable, trigger synchronization, channel mapping, and incomplete trials. Known Attempt4 limitations (legacy across-channel filtering, baseline inconsistency, optimistic LOO due to duplicated epochs/channel selection, zero padding, permissive numeric parsing) are unchanged. Binary LOO is a legacy parity metric, not an unbiased BCI performance measure. Before scientific use, implement and test independent validation under a separate algorithm version.
