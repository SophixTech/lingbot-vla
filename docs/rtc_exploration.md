# LingBot V2 RTC exploration

This branch starts from `zzc-dev-lingbotV2` at `253ee57`. It is for an offline
Real Time Chunking prototype. Open-RAIL deployment and G1 client changes belong
in `SophixTech/g1_control_base` on `Archive-openrail-deployment` or a branch
based on it; checkpoint files, vendor SDK packages, keys, camera captures, and
compiler caches stay outside Git.

## Baseline and scope

The current V2 deployment returns a fresh 50 x 16 action chunk for every
observation. Open-RAIL asynchronously executes the previous chunk and blends
the next one using `smooth_velocity`. The model itself does not condition a new
denoising trajectory on actions already committed during inference. This is the
gap to test, rather than a claim that RTC will reduce model forward latency.

Local RTX 4090 measurements with the CrossbeltFeed step31000 checkpoint:
10 denoising steps took about 381 ms median over changing camera observations
without compilation. With official `torch.compile` on one fixed real camera
observation, the first call took about 96 s and three later calls took
144-146 ms. The compiled result is not yet an end-to-end or changing-image
measurement.

## Proposed commit sequence

1. Add a reproducible offline trace and timing harness. Record observation
   timestamps, inference start/end, action chunk origin, and simulated committed
   action indices. Do not connect a robot command publisher.
2. Add an optional conditioning input to the V2 action sampler and test that
   constrained prefix actions are preserved at each denoising step. Keep the
   existing sampler output identical when RTC is disabled.
3. Connect the timing metadata through the deployment adapter in a separate
   `g1_control_base` branch. Compare RTC and existing `smooth_velocity` using
   the same saved observations and latency traces.
4. Benchmark compile warmup, steady latency, output continuity, and constraint
   error. Review task quality separately before considering any robot control.

Merge model-side commits into `zzc-dev-lingbotV2` only after the offline tests
and benchmark are reviewable. Keep the Open-RAIL deployment branch independently
deployable; integrate the corresponding adapter commit after the model API is
stable.

## First prototype

`FlowMatchingV2.sample_actions` now accepts optional `known_actions` and
`known_mask` tensors in the model's normalized `(batch, 50, 55)` action layout.
At every flow step, known positions are put on the straight path between one
fixed noise sample and the target action; the final output is clamped to the
known action exactly. Without both optional arguments, sampling is unchanged.
CPU tests cover masking, final constraints, and invalid inputs. A local GPU
smoke test loaded the CrossbeltFeed checkpoint and confirmed finite `(1,50,55)`
output with the constrained prefix preserved. This is an inpainting primitive;
no robot commands were sent.

## Experimental deployment bridge

The deployment policy accepts `rtc_known_actions` on an observation as a raw
absolute `(prefix_steps, 16)` array for the package_a2d mapping. It applies the
checkpoint's state subtraction and normalization, fills the model's 55-D slots,
and passes a mask into the sampler. After unnormalization, the raw prefix is
restored exactly because BF16 round trips can otherwise differ by a few
milliradians. Observations without the field retain the original path.

The separate Open-RAIL `experiment/rtc-v2` worktree constructs this field from
successful command submissions and the currently fitted future trajectory.
Its timing is an estimate based on PC monotonic time and configured inference
latency, not a hardware acknowledgement. The switch is disabled by default.
The local step31000 checkpoint produced finite `(50, 16)` output with an exact
two-step raw prefix in an offline GPU test. Compiled RTC, changing observations,
control timing, and task quality have not been validated.
