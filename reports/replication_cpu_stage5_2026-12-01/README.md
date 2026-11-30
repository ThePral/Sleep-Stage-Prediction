# Low label replication completion and recovery review

All twenty-seven preparation, SSL and low-label supervised jobs are complete.
The 1 December review verified all completed-job seals and the unchanged source,
installed packages, data scope, recipe, launcher and archived protocol. The new
seed-123 block completed 68 epochs and 78 sealed generations across all retained
attempts, with 38.40 recorded fit hours. Recorded time includes published prior
segments and excludes unfinished interruption work; it is not total wall time.

| Model | Completed epochs | Selected epoch | Resumed after epoch | Pooled validation macro-F1 |
|---|---:|---:|---:|---:|
| M0 | 11 | 6 | 1 | 0.659586 |
| M1 | 11 | 6 | 6 | 0.720791 |
| M2 | 11 | 6 | 0 | 0.727077 |
| M3 | 11 | 6 | 0 | 0.716790 |
| M4 | 7 | 2 | 0 | 0.743337 |
| M5 | 8 | 3 | 0 | 0.736080 |
| M6 | 9 | 4 | 0 | 0.723953 |

Both resumed jobs republished their initial recovered boundary with exactly
equal arrays and all non-timing state fields relative to their original source
checkpoint: M0 after epoch one and M1 after epoch six. They subsequently finished
eleven epochs each, preserving history, optimizer counters and selected models.
This verifies restoration and completion for these actual runs; there is no
uninterrupted full-schedule control establishing trajectory equivalence here.
Earlier failed attempts and all generations remain preserved.

All seven current prediction exports contain the same 65,133 target identities,
labels and order as the earlier low-budget cohort. Recomputed metrics match
summaries and selected history rows. The budget normalizer and correct seed-123
SSL initialization are shared as prescribed. Selected best-model copies match
the completed model files. The complete low-label family now contains twenty-one
models over seeds 17/42/123, covering 189 supervised epochs across the three
reviewed blocks. These checkpoint-selection scores remain source-development
results, not held-out confirmation or final participant-averaged contrasts.

`inspect_stage.py` verifies all twenty-seven job seals, the current block's
recovery states, restored boundaries and exported metrics without importing
TensorFlow, loading a model or performing optimizer updates. `verification.json`
and `source_validation_summary.csv` retain evidence and precise values. The
frozen protocol/family is unchanged. No source-test or ISRUC scoring was opened.

## First full-budget block

Run this once from the repository root in PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "& './scripts/research_cpu.ps1' -m src.experiments.run execute --study-dir runs/bilstm_replication_cpu_2026-11-20 --live --max-jobs 7"
```

This verifies/skips the twenty-seven completed jobs and trains M0 through M6 at
`draw42_n70`, optimization seed 17, then stops before the full-budget seed-42
fits. The prepared full-budget normalizer and completed seed-17 SSL encoder
are reused as declared in the job graph. No extra SSL fit or data preparation
is needed. Full validation, eager batch four, epoch recovery, learning-rate and
checkpoint/stopping policies remain unchanged. The training dataset is larger,
so do not treat low-budget duration as a full-budget forecast.

There is no active scheduler lock or failed ledger job to recover now; retry
and stale-lock flags are unnecessary for this fresh block. The `-Command` form
retains the established launcher invocation that avoids the PowerShell guard
false positive. Successful completion should report forty-eight planned,
thirty-four completed, seven executed this call and `limited_run: false`.
Send the summary before advancing. Preserve source, packages, data, frozen
manifests, attempts and checkpoints. The assistant has not started the block.
