/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <rmm/detail/export.hpp>
#include <rmm/mr/detail/fixed_slab_memory_resource_impl.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>

RMM_NAMESPACE_BEGIN
namespace mr {
/**
 * @addtogroup memory_resources
 * @{
 * @file
 */

/**
 * @brief A memory resource that carves allocations from a single fixed-size slab.
 *
 * **Single-stream contract (caller-enforced):** The slab is allocated once on the construction
 * stream, and every `allocate`/`deallocate` call must use that same stream and device (not
 * checked at runtime). No cross-stream ordering is provided.
 *
 * **Zero-CUDA-call hot path and fixed capacity:** Construction makes one upstream allocation of
 * `slab_bytes` on the construction stream. `allocate` carves aligned slices in O(1) via host
 * pointer arithmetic with zero CUDA calls; requests exceeding remaining capacity (including
 * alignment padding) throw `rmm::out_of_memory`, and the resource never grows. `allocate_sync`
 * carves an aligned slice and synchronizes the construction stream before returning.
 *
 * **Lifetime, ownership, and thread safety:** Derives `cuda::mr::shared_resource` so refcounted
 * copies and carved buffers holding owning handles share one slab and keep it alive after the
 * constructing scope dies. A bare non-owning view (`rmm::device_async_resource_ref`) must never
 * outlive the last owner. `deallocate` and `deallocate_sync` are no-ops because lifetime belongs
 * to the refcounted resource rather than individual slices; the slab is freed once at last-owner
 * destruction, stream-ordered on the construction stream. That stream must outlive the last owner
 * on the same active CUDA device/context; stream/graph capture is not supported. Shared ownership
 * is not thread safety: carves are unsynchronized (wrap in `thread_safe_resource_adaptor` for
 * concurrent stream-taking `allocate`/`deallocate` calls on the construction stream; for concurrent
 * `allocate_sync` calls on a non-blocking construction stream, synchronize direct slab calls with a
 * shared external lock because the adaptor's `allocate_sync` waits only on `cudaStreamDefault`).
 * Intended for single-stream producers that know all buffer sizes up front, not general-purpose
 * allocation.
 */
class RMM_EXPORT fixed_slab_memory_resource
  : public cuda::mr::shared_resource<detail::fixed_slab_memory_resource_impl> {
  using shared_base = cuda::mr::shared_resource<detail::fixed_slab_memory_resource_impl>;

 public:
  /**
   * @brief Construct the slab: one upstream allocation of `slab_bytes` on `stream`.
   *
   * @param upstream The upstream resource from which the slab is allocated exactly once.
   * @param stream The stream on which the slab allocation and final deallocation are ordered.
   * @param slab_bytes Exact total size of the slab; allocations are carved from it.
   *
   * @throws rmm::logic_error if `slab_bytes` is zero or not a multiple of
   *   `rmm::CUDA_ALLOCATION_ALIGNMENT` (256 bytes).
   * @throws rmm::out_of_memory if `upstream` throws `rmm::out_of_memory` or returns `nullptr`.
   */
  fixed_slab_memory_resource(cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
                             cuda::stream_ref stream,
                             std::size_t slab_bytes);

  /**
   * @brief O(1) carve of an aligned slice from the slab on the construction stream.
   *
   * The returned slice is aligned to `std::max(alignment, rmm::CUDA_ALLOCATION_ALIGNMENT)`.
   * Pure host pointer arithmetic with zero CUDA calls; device work using the returned slice
   * on the construction stream is ordered after the slab's upstream allocation. If
   * `bytes == 0`, returns `nullptr` without validating `alignment` or advancing the cursor.
   *
   * @param stream The construction stream (caller-enforced, not checked at runtime).
   * @param bytes Size in bytes of the requested slice.
   * @param alignment Alignment in bytes of the requested slice (must be a power of two).
   * @return void* Pointer to the carved slice, or `nullptr` if `bytes == 0`.
   *
   * @throws rmm::logic_error if `bytes > 0` and `alignment` is zero or not a power of two.
   * @throws rmm::out_of_memory if fewer than `bytes` (plus alignment padding) remain; the
   * cursor is unchanged on failure, so a subsequent smaller request still succeeds.
   */
  [[nodiscard]] void* allocate(cuda::stream_ref stream,
                               std::size_t bytes,
                               std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);

  /**
   * @brief No-op. Carved memory is owned by the slab and released only when the last owner
   * is destroyed. Performs zero CUDA calls.
   *
   * @param stream The construction stream (caller-enforced, not checked at runtime).
   * @param ptr Pointer to the carved slice (unused).
   * @param bytes Size in bytes of the carved slice (unused).
   * @param alignment Alignment of the carved slice (unused).
   */
  void deallocate(cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;

  /**
   * @brief Carves an aligned slice and synchronizes the construction stream before returning.
   *
   * If `bytes == 0`, returns `nullptr` without synchronizing or advancing the cursor.
   *
   * @param bytes Size in bytes of the requested slice.
   * @param alignment Alignment in bytes of the requested slice (must be a power of two).
   * @return void* Pointer to the carved slice, or `nullptr` if `bytes == 0`.
   *
   * @throws rmm::logic_error if `bytes > 0` and `alignment` is zero or not a power of two.
   * @throws rmm::out_of_memory if fewer than `bytes` (plus alignment padding) remain.
   */
  [[nodiscard]] void* allocate_sync(std::size_t bytes,
                                    std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);

  /**
   * @brief Synchronous no-op deallocation.
   *
   * @param ptr Unused.
   * @param bytes Unused.
   * @param alignment Unused.
   */
  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;
  /**
   * @brief Total slab capacity in bytes.
   *
   * @return std::size_t Total size in bytes of the slab allocated at construction.
   */
  [[nodiscard]] std::size_t slab_bytes() const noexcept;

  /**
   * @brief Base pointer of the slab allocated at construction.
   *
   * The pointer is valid while any refcounted owner of the resource is alive (the
   * refcount guarantees the upstream allocation outlives the last handle). Memory in the
   * slab may only be accessed on the construction stream (or after that stream's queued work
   * has completed). This accessor never waits.
   * @return void* Non-null base pointer to the underlying slab allocation.
   */
  [[nodiscard]] void* data() const noexcept;

  /**
   * @brief Bytes carved so far, including alignment padding but not the prospective padding
   * of failed requests.
   *
   * @return std::size_t Number of slab bytes committed so far.
   */
  [[nodiscard]] std::size_t carved_bytes() const noexcept;

  /**
   * @brief Enables the `cuda::mr::device_accessible` property.
   */
  RMM_CONSTEXPR_FRIEND void get_property(fixed_slab_memory_resource const&,
                                         cuda::mr::device_accessible) noexcept
  {
  }

  ~fixed_slab_memory_resource() = default;
  fixed_slab_memory_resource(fixed_slab_memory_resource const&) =
    default;  ///< @default_copy_constructor
  fixed_slab_memory_resource(fixed_slab_memory_resource&&) =
    default;  ///< @default_move_constructor
  fixed_slab_memory_resource& operator=(fixed_slab_memory_resource const&) =
    default;  ///< @default_copy_assignment{fixed_slab_memory_resource}
  fixed_slab_memory_resource& operator=(fixed_slab_memory_resource&&) =
    default;  ///< @default_move_assignment{fixed_slab_memory_resource}
};

// static property checks
static_assert(cuda::mr::synchronous_resource<fixed_slab_memory_resource>);
static_assert(cuda::mr::resource<fixed_slab_memory_resource>);
static_assert(
  cuda::mr::synchronous_resource_with<fixed_slab_memory_resource, cuda::mr::device_accessible>);
static_assert(cuda::mr::resource_with<fixed_slab_memory_resource, cuda::mr::device_accessible>);

/** @} */  // end of group
}  // namespace mr
RMM_NAMESPACE_END
