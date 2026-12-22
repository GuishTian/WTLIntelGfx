# Set-2 bindless heap ABI

The translator serves bindless Metal resources from one Vulkan descriptor set,
set 2 (`BINDLESS_HEAP_SET`). This file records the contract between the Rust
translator and the Objective-C/Metal plugin. It is a shared ABI: both sides
hardcode the same numbers.

## Bindings

| binding | resource | translator constant | plugin descriptor count |
|---|---|---|---|
| 0 | sampled images | `BINDLESS_HEAP_BINDING` | 131072 (`NVMTL_BINDLESS_SLOTS`) |
| 1 | samplers | `BINDLESS_SAMPLER_BINDING` | 2048 (`NVMTL_BINDLESS_SAMPLER_SLOTS`) |
| 2 | storage images | `BINDLESS_STORAGE_BINDING` | `min(maxDescriptorSetUpdateAfterBindStorageImages / 4, 131072)`, at least 4 |
| 3 | uniform texel buffers | `BINDLESS_UTEXEL_BINDING` | 64 |
| 4 | storage texel buffers | `BINDLESS_STEXEL_BINDING` | 4 |

Bindings 3 and 4 are used for images whose dimension is `Dim::Buffer`; the
plain image heap (binding 0) and the storage heap (binding 2) serve the
others.

The counts for 3 and 4 are the Vulkan guaranteed set minima, because the
local Vulkan header has no update-after-bind texel-buffer limit fields. The
storage-image count (binding 2) is a quarter of the device's update-after-bind
storage-image limit, leaving headroom for the other descriptor sets, capped
at 131072 and floored at 4. A binding the plugin's fallback loop dropped has
a count of 0 and is not in the layout.

## Constant sources

- Rust: `translator/translator/src/reflect/mod.rs` (`BINDLESS_*` constants).
- C: `plugin/nvmtl_vk.c` (`heap_entries`, `NVMTL_BINDLESS_SLOTS`,
  `NVMTL_BINDLESS_SAMPLER_SLOTS`, `g_heap_binding_count`).

They are duplicated across the Rust/C boundary and must be changed together.

## Writers and droppers

| binding | writer | dropper |
|---|---|---|
| 0 | `nvmtl_heap_write_kind_locked` (init fill, then `nvmtl_bl_slot`) | `nvmtl_vk_bindless_drop` |
| 1 | `nvmtl_vk_bindless_sampler_slot` | none (process lifetime) |
| 2 | `nvmtl_vk_bind_storage_view` | `nvmtl_heap_drop_kind` |
| 3-4 | `nvmtl_vk_bind_texel_view` | `nvmtl_heap_drop_kind` |

Each non-sampled binding allocates from its own slot space
(`g_heap_space`), so a storage or texel slot is never recycled as a sampled
one.

## Index rule

The runtime array index is the **low 32 bits** of the resource's
`gpuResourceID` (the mask/shift pair in `src/passes/air_calls/mod.rs` is
`(0xffff_ffff_0000_0000, 32)`).

- **Index 0 means "no resource".** The plugin pre-fills slot 0 of every
  binding with a dummy descriptor: bindings 0 and 1 at creation, bindings
  2-4 in `nvmtl_heap_init_dummies`.
- A failed allocation (slot exhaustion, a slot still in quarantine, a
  dropped binding) returns 0, so the shader reads the dummy.
- Ids outside a binding's descriptor count are **undefined**: an
  app-supplied id (an argument buffer's `gpuResourceID`) is not
  bounds-checked at runtime.

## Known risks

- Plugin counts are clamped by device limits (bindings 2-4), so a shader
  using a high slot index of those heaps can read an unwritten descriptor.
- App-supplied ids can be stale or forged; they index unchecked.
- The direct set-0 bindings remain the primary path; the heap is for
  runtime-indexed accesses.

Uncertain: the exact translator-side handling of every out-of-range id use
beyond the mask itself.
