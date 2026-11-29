# CUDA HC 投影・融合の実験記録

The four Flash-Next UD-IQ3_XXS shard headers contain 96 weights for each role below. The switches target separate, contiguous attention and FFN projections on NVIDIA Ada. Each switch is off by default.

| Projection | Weight K x rows | Tokens | Environment variable | Launch switch |
| --- | --- | ---: | --- | --- |
| Down | Q8_0 10240 x 320 | 2 | `GGML_CUDA_HC_DOWN_REUSE` | `-HcDownReuse` |
| Up | Q8_0 320 x 10240 | 2 | `GGML_CUDA_HC_UP_REUSE` | `-HcUpReuse` |
| Inject | F32 10240 x 4 | 1 or 2 | `GGML_CUDA_HC_INJECT_SPLIT` | `-HcInjectSplit` |

Down and up explicitly reuse one tile of Q8 weights and Q8_1 activations across two output rows and both tokens. Up also packs two row pairs into each CTA, which halves the number of CTAs. Each pair retains its four-warp reduction. Inject splits the long inner product across 32 independent warps per row and uses a second kernel to sum the partials. Two-token inject reuses the F32 weight within each thread. Its changed reduction order affects rounding.

The launcher accepts the individual switches and `-HcAll`. It records effective flags and checks each selected projection's first activation in the log. For these switches it disables the older HC experiments and RTX cold Expert sharing.

```powershell
cmake --build G:/AI/build-rtx-validation --config Release --target llama-cli ggml-cuda
& ./fork-docs/scripts/start-dialogue-measurement.ps1 -Mode speed -HcAll
```

Send the five saved prompts in order and end with `/exit`. [Dialogue benchmark prompts](../dialogue-benchmark-prompts.md)

To collect dispatch counts and per-projection GPU intervals, use `-Mode components -HcAll` in a separate run. Components mode disables CUDA Graphs and synchronizes sampled dispatches. It adds `cuda_component:hc/op:MUL_MAT/projection:down`, `up`, and `inject` subgroups to the response CSV. These rows break down the existing HC matrix multiplication totals and must not be added to them. Dispatches of separate projections are counted even when they take the original launch. A launch marker confirms that the experiment ran at least once. Speed mode reports those markers without collecting the synchronized timing details. Logs stay outside Git.

## RTX 4070 Ti fixture

The CUDA translation units compiled and linked into a temporary DLL. The server translation unit passed MSVC syntax checking. A standalone graph tested each projection, the combined path with down feeding Scale/SiLU and up while sharing the original input with inject, and the unchanged launch for weights with non-HC names. CUDA Graphs captured each graph after warmup and replayed it with updated inputs.

The two-token down and up outputs matched bitwise both in isolation and in the combined graph. The two-token inject maximum absolute difference was 1.19e-6 in isolation and 7.15e-7 in the combined graph. Relative L2 differences were 3.78e-7 and 1.08e-7 respectively. The largest ON deviation from a double-precision CPU inject reference was 8.45e-7. Non-HC weights matched bitwise and emitted no markers. With one token, only inject activated and the maximum absolute difference was 4.77e-7. With components mode, the combined fixture reported eight separate dispatches and eight samples for each role.

GPU stream time was sampled over 128 Graph replays per run, with 16 copies of the projection or graph sequence per replay. The table shows the median of three run averages per mode on the same synthetic inputs. Values include the launches in the graph and use warm GPU data.

| Projection or sequence | OFF (us) | ON (us) |
| --- | ---: | ---: |
| Down | 5.335 | 5.252 |
| Up | 8.699 | 9.019 |
| Inject | 4.128 | 2.690 |
| Down, Scale/SiLU, up, inject | 18.112 | 17.693 |

The down measurements overlap and up did not improve in this fixture. Inject and the combined fixture were shorter at the sampled medians. Model output, MTP acceptance and end-to-end throughput await the full-model run.

## Full-model all-ON run and user decision (2026-11-17)

User chose to adopt all three switches after `dialogue-speed-hc-all-20261117-204235`. All markers present, exit 0, old HC fusions/up-pair and RTX sharing OFF. Operational preference for subsequent runs is `-HcAll`; low-level default-off experiment switches and historical comparison launcher behavior are unchanged.

Decode: 48.65645 s, 1181 timed tokens, 24.2722 tok/s. This is above the previous up-pair-only run (23.1584), but below historical all-OFF (26.1055). This is not evidence of an improvement versus OFF. Generated token counts are 227/248/239/233/239 and draft accepted/generated 86/141,100/148,97/141,110/122,108/130; histories differ from baseline. User adoption is distinct from proven performance benefit. Do not claim fixed workload equivalence or full-model numerical equivalence. No commit or main integration was requested.

## Adjacent OFF follow-up

`dialogue-speed-20261117-204629`: all three flags OFF, exit 0, 49.85952 s decode / 1216 timed tokens = 24.3885 tok/s. Adjacent all-ON is 24.2722 tok/s (-0.48%), essentially no demonstrated benefit. OFF regenerates historical baseline token counts and MTP accepted/generated counts; ON differs. Total seconds alone favor ON because it produces fewer tokens and are not a valid fixed-work comparison. Historical OFF26.105 versus current OFF24.389 also demonstrates run variation. Recommend withholding a performance-benefit claim and reconsidering all-ON adoption; user decision pending. No code/default/commit change.

<a id="hc-q8-fusion"></a>

## Q8_0 HC fusion validation

The target UD-IQ3_XXS shards use Q8_0 HC down/up projections. The earlier BF16-only matcher did not activate on them. The Q8_0 extension keeps existing RMS/multiply and down MMVQ, fuses scale/SiLU/Q8_1 quantization, and uses the existing Q8_0 x Q8_1 dot helper for up followed by HC gating. Separate F32 inject still receives the original normalized output. Combined projections and unsupported layouts fall back.

The changed CUDA units compiled with NVCC 13.1 for sm_89. Independent review found no blocker. A synthetic CUDA graph on RTX 4070 Ti used embd=2560, streams=4, rank=320 and separate F32 inject, four executions per off/on case. The on case emitted the q8_0 application marker once. Mixed output max absolute difference was 2.794e-8 and RMS difference 6.47e-10; normalized output and inject output were bit-identical. This is a small synthetic fixture, not full-model quality or performance validation. Up reduction order can differ from the ordinary MMVQ path.

Run fork-docs/scripts/compare-hc-q8.ps1 after building. It compares 512-token HC off/on with dynamic residency, scratch reuse and native batch uploads enabled in both; MTP, overlap and host-input batching disabled. Logs go to fork-docs/research/logs/hc-q8-ab-TIMESTAMP. The on case fails explicitly if the q8_0 application marker is missing. Review generated text, Expert request/transfer counts and timing before adoption. The HC change is integrated but not committed pending the user's real-model comparison.

<a id="hc-scale-silu"></a>

## HC Scale/SiLU fusion and operation telemetry

### Scope

`GGML_CUDA_HC_SCALE_SILU_FUSE=1` enables an optional CUDA fusion for contiguous F32 `SCALE -> SILU` after an HC weight matrix multiplication. It supports one or two tokens and up to 4096 intermediate values per token. The original matrix multiplication and its quantization path remain unchanged. The older `GGML_CUDA_HC_MIX_FUSE` stays disabled.

The graph matcher checks consumers with the existing fusion helper. It permits disjoint input/output memory or exact in-place reuse for this elementwise kernel; partial overlap is rejected. Unsupported shapes and concurrent-stream graph regions retain the original path. This optimization removes one kernel launch and one intermediate round trip, not the matrix multiplication work. Speedup is unmeasured.

### Measurement

`start-dialogue-measurement.ps1 -Mode components` emits per-response operation details for the existing `hc` and `other` component classifications. Add `-HcScaleSilu` to enable the new fusion. The launch script checks for its activation marker after exit.

Rows contain `cuda_op`, dispatch/sample counts, GPU stream elapsed time, CPU submit/wait time, and dropped samples. Multiple fused operations use `FUSED_GROUP`; timings cannot be assigned to the individual operations within that group. Existing component classification is unchanged: unnamed HC elementwise operations can appear in `other`.

The CSV parser preserves aggregate rows and puts details under `cuda_component:hc/op:...` or `cuda_component:other/op:...`. These are nested breakdowns, not extra time to add to aggregates. GPU and CPU waits also overlap.

Components mode disables CUDA Graphs and introduces synchronization. Use it to identify operations; use separate `-Mode speed` OFF/ON runs with the same five prompts to judge throughput. Shared Expert overlap and full-hot transfer overlap remain enabled; RTX cold Expert sharing remains disabled by the saved baseline settings. Logs remain outside Git.

### Validation

The two modified CUDA translation units compile, and the server passes the MSVC syntax check. PowerShell parsing and a synthetic response with aggregate and operation-detail rows pass. A standalone Q8_0 graph using the graph allocator reproduced exact input/output buffer reuse. After allowing that reuse, one- and two-token runs activated fusion and produced bitwise-identical OFF/ON output over three graph executions. Full-model numerical equivalence, activation and normal-path performance still await user-run comparison. No integration into the main checkout or commit was performed for this change.

<a id="hc-up-pair"></a>

## HC up projection with two tokens

`GGML_CUDA_HC_UP_PAIR=1` enables an opt-in MMVQ launch on NVIDIA Ada for contiguous, non-fused Q8_0 HC attention and FFN up weights with K=320, 10240 output rows, and two tokens. The launch uses one warp per block instead of four, with two output rows per block in both cases. It reuses the existing Q8_1 input quantization and dot product. The change in reduction order can change F32 rounding. Other shapes and paths keep their usual launch.

The standalone RTX 4070 Ti fixture executes each small graph three times. The one-token HC graph and the two-token non-HC graph produce bitwise-identical output with the switch OFF and ON and never activate the experiment. The two-token HC graph activates only with the switch ON: all 20,480 outputs are finite, 11,859 differ numerically, maximum absolute difference is 6.52e-9, and relative L2 difference is 1.15e-7. This checks the isolated projection and does not establish full-model output equivalence or throughput.

For a normal-path comparison, run the following in a developer shell after configuring the existing build directory for this worktree. Send the same five prompts from [dialogue-benchmark-prompts.md](../dialogue-benchmark-prompts.md) in the same order for each run, then enter `/exit`.

```powershell
cmake --build G:/AI/build-rtx-validation --config Release --target llama-cli ggml-cuda
& ./fork-docs/scripts/start-dialogue-measurement.ps1 -Mode speed
& ./fork-docs/scripts/start-dialogue-measurement.ps1 -Mode speed -HcUpPair
```

Both runs leave CUDA Graphs on and keep the HC fusions and RTX cold Expert sharing off. The ON run checks for `CUDA HC up pair applied` in the log. Compare generation, MTP acceptance, and decode throughput before deciding whether to adopt the change. Logs remain outside Git.

### First full-model comparison (2026-11-17)

ON log: `dialogue-speed-20261117-201640`, compared at the user's request against existing OFF `dialogue-speed-20261117-194511` (no new OFF run). Activation and exit 0 confirmed. HC fusions and RTX sharing remain OFF.

OFF: 46.58024 s decode, 1216 timed tokens, 26.1055 tok/s. ON: 51.64441 s, 1196 timed tokens, 23.1584 tok/s. This is descriptive, not an isolated regression measurement: generated counts differ (OFF 256/251/256/202/256; ON 252/256/235/202/256), draft acceptance differs, and response 3 prompt evaluation is 327 tokens versus 68. Prompt evaluation count is not proof the user entered a different prompt; cache/history reuse also matters. Response 4 is 16.81 versus 26.07 tok/s. No context truncation appears in the ON release lines.

No evidence of a throughput improvement. Recommend retaining default OFF and postponing adoption. Reduction rounding can change generation, but the full-model difference has not been localized to a numerical bug versus expected rounding. If revisited, use a fixed-input isolated projection benchmark or a non-conversational identical context rather than repeating long history-dependent dialogues blindly.
