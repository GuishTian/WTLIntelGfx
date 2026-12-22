# Boot test: stages 1-7

The maintainer asked for "stages 1-7 on a real boot". This is how to produce
that evidence on hardware.

## Running

The kext loads idle on IOResources and runs a stage only when asked:

```sh
sudo sysctl debug.xegfx_stage=1     # run stage 1 (the shim)
sudo sysctl debug.xegfx_stage=7     # run every stage up to 7 that has not run yet
sudo sysctl debug.xegfx_results     # per-stage results: 0 not run, 1 pass, negative = failure code
sudo sysctl debug.xegfx_env="xegfx.nvram_trace=1"   # optional: NVRAM trace while a stage runs
```

Stages: 1 shim, 2 read-only GPU probe, 3 PCI/newbus, 4 display + i915 probe,
5 engine request, 6 GPU-writes/CPU-reads, 7 hand the GPU to the accelerator.
A stage runs under a watchdog (`xg_run_stage`), so a hang panics with the
stage and the last driver log rather than wedging the machine.

## Capturing

- the full IOLog/dmesg from boot through the last stage, unfiltered;
- `sysctl debug.xegfx_results` after the run;
- the `xegfx: vm:` lines (stage 1's selftest) and any `XeGfx: boot surface`
  line from stage 4.

## Expected lines

Each stage now brackets its run (`xg_run_stage`, XeGfxIntelFB PR #30):

```text
XeGfx: stage N start
XeGfx: stage N ok rc=...
```

`ok` means `rc > 0` (the file's convention: `gResult` holds 1 for a pass and a
negative code for a failure; a few stages return 1 as their success value).
Stage 1 also prints the shim selftests:

```text
xegfx: vm: vmap selftest 0
```

The 0 is the result: 0 pass, -1/-2 allocation or PA extraction, -3 no VA,
-4 read-back mismatch, -5 vunmap failed, -7/-8/-9 for the mixed-run test
(no VA / read-back mismatch / vunmap failed). If the 3+1+5 runs test cannot
get three non-adjacent runs it is skipped loudly:

```text
xegfx: vm: WARNING: vmap runs selftest did NOT run - no three non-adjacent runs after 8 attempts
```

That is a skip, not a failure, and stage 1 continues.

## What a failure looks like

```text
XeGfx: stage N FAILED rc=-K
```

The code is the stage's own: stage 1 reports `-12` when `xg_vm_vmap_selftest`
returned non-zero (the vmap path i915 needs from its first GGTT setup on);
the selftest's `xegfx: vm: vmap selftest K` line just above carries the
underlying code. Stage 3 returns `-errno` from the PCI start, stage 4 `-19`
when no drm driver bound the GPU, `-28` when something else occupies the
boot surface range. `debug.xegfx_results` keeps the same codes.

A boot with every stage:

```text
XeGfx: stage 1 start
xegfx: vm: vmap selftest 0
XeGfx: stage 1 ok rc=1
...
XeGfx: stage 7 ok rc=1
```

(Exact positive rc values are the stages' own return values.)
