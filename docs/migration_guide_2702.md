# RMM 27.02 Migration Guide

## Deprecated Memory Resource References

RMM 27.02 deprecates the following aliases and the checked conversion helper
in `<rmm/resource_ref.hpp>`. Removal is planned for 27.04.

Include `<cuda/memory_resource>` and use the corresponding CCCL types.
The RMM aliases with `async` in their names map to CCCL's stream-ordered
references. The others map to `cuda::mr::synchronous_resource_ref`.

| Deprecated alias | Replacement |
| --- | --- |
| `rmm::device_resource_ref` | `cuda::mr::synchronous_resource_ref<cuda::mr::device_accessible>` |
| `rmm::device_async_resource_ref` | `cuda::mr::device_resource_ref` |
| `rmm::host_resource_ref` | `cuda::mr::synchronous_resource_ref<cuda::mr::host_accessible>` |
| `rmm::host_async_resource_ref` | `cuda::mr::host_resource_ref` |
| `rmm::host_device_resource_ref` | `cuda::mr::synchronous_resource_ref<cuda::mr::host_accessible, cuda::mr::device_accessible>` |
| `rmm::host_device_async_resource_ref` | `cuda::mr::host_device_resource_ref` |

Instead of calling `rmm::to_device_async_resource_ref_checked(res)`, check
`res` for `nullptr` before constructing `cuda::mr::device_resource_ref{*res}`.

## Cython Memory Resource References

RMM 27.02 deprecates `device_async_resource_ref` in favor of
`device_resource_ref`. Removal is planned for 27.04.

Update Cython `cimport` statements and type annotations to use
`device_resource_ref`:

```cython
from rmm.librmm.memory_resource cimport device_resource_ref
```

`device_async_resource_ref` remains a deprecated `ctypedef` alias for
`device_resource_ref` in 27.02, so existing code continues to compile and
refers to the same Cython type while emitting a C++ deprecation warning.
