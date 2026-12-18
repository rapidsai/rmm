/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <rmm/aligned.hpp>
#include <rmm/detail/export.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>

RMM_NAMESPACE_BEGIN
namespace mr {
namespace detail {

/**
 * @brief Implementation class for `fixed_slab_memory_resource`.
 *
 * Owns one upstream allocation of an exact, caller-specified size (the "slab") and carves
 * aligned slices from it by advancing a byte offset. Carved memory is never reused or
 * returned individually: `deallocate` and `deallocate_sync` are no-ops, and the whole slab
 * is returned to the upstream on `construction_stream_` only when the last owner of the
 * implementation is destroyed. The implementation never grows; an allocation that does not
 * fit throws `rmm::out_of_memory`.
 *
 * Single-stream contract (caller-enforced, not checked at runtime): the slab is allocated
 * on the construction stream, and every `allocate`/`deallocate` call must use that same
 * stream so `allocate` and `deallocate` perform zero CUDA calls. `allocate_sync` carves a
 * slice and synchronizes `construction_stream_` before returning.
 *
 * The construction stream must outlive the last owner. No thread safety is provided;
 * shared ownership is not synchronization of mutable state.
 *
 * This class satisfies the CCCL `cuda::mr::resource` concept and is held by
 * `fixed_slab_memory_resource` via `cuda::mr::shared_resource` for reference-counted
 * ownership.
 */
class fixed_slab_memory_resource_impl final {
 public:
  RMM_HIDDEN fixed_slab_memory_resource_impl(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
    cuda::stream_ref stream,
    std::size_t slab_bytes);

  RMM_EXPORT ~fixed_slab_memory_resource_impl() noexcept;

  fixed_slab_memory_resource_impl(fixed_slab_memory_resource_impl const&)            = delete;
  fixed_slab_memory_resource_impl(fixed_slab_memory_resource_impl&&)                 = delete;
  fixed_slab_memory_resource_impl& operator=(fixed_slab_memory_resource_impl const&) = delete;
  fixed_slab_memory_resource_impl& operator=(fixed_slab_memory_resource_impl&&)      = delete;

  RMM_EXPORT [[nodiscard]] bool operator==(
    fixed_slab_memory_resource_impl const& other) const noexcept;

  RMM_EXPORT [[nodiscard]] bool operator!=(
    fixed_slab_memory_resource_impl const& other) const noexcept;

  /**
   * @brief Carves an aligned slice from the slab on the construction stream.
   *
   * Pure host pointer arithmetic with zero CUDA calls. Device work using the returned slice
   * on the construction stream is ordered after the slab's upstream allocation.
   *
   * @throws rmm::logic_error if `bytes > 0` and `alignment` is zero or not a power of two
   * @throws rmm::out_of_memory if fewer than `bytes` (plus alignment padding) remain
   */
  RMM_EXPORT [[nodiscard]] void* allocate(cuda::stream_ref stream,
                                          std::size_t bytes,
                                          std::size_t alignment);

  /**
   * @brief No-op: carved slices are owned by the slab and released only when the last owner
   * is destroyed. Performs zero CUDA calls.
   */
  RMM_EXPORT void deallocate(cuda::stream_ref stream,
                             void* ptr,
                             std::size_t bytes,
                             std::size_t alignment) noexcept;

  /**
   * @brief Carves an aligned slice from the slab and synchronizes the construction stream
   * before returning.
   *
   * If `bytes == 0`, returns `nullptr` without synchronizing.
   *
   * @throws rmm::logic_error if `bytes > 0` and `alignment` is zero or not a power of two
   * @throws rmm::out_of_memory if fewer than `bytes` (plus alignment padding) remain
   */
  RMM_EXPORT [[nodiscard]] void* allocate_sync(std::size_t bytes, std::size_t alignment);

  /**
   * @brief Synchronous deallocation no-op.
   */
  RMM_EXPORT void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept;

  /**
   * @brief The stream the slab was allocated on.
   */
  RMM_EXPORT [[nodiscard]] cuda::stream_ref stream() const noexcept;

  /**
   * @brief Total slab capacity in bytes; never changes after construction.
   */
  RMM_EXPORT [[nodiscard]] std::size_t slab_bytes() const noexcept;

  /**
   * @brief Base pointer of the slab allocated at construction; never changes after
   * construction.
   *
   * Valid while any refcounted owner is alive. Memory in the slab may only be accessed on
   * the construction stream (or after that stream's queued work has completed); this
   * accessor never waits.
   */
  RMM_EXPORT [[nodiscard]] void* data() const noexcept;

  /**
   * @brief Bytes handed out so far, including alignment padding, excluding prospective
   * padding of failed requests.
   */
  RMM_EXPORT [[nodiscard]] std::size_t carved_bytes() const noexcept;
  RMM_CONSTEXPR_FRIEND void get_property(fixed_slab_memory_resource_impl const&,
                                         cuda::mr::device_accessible) noexcept
  {
  }

 private:
  /**
   * @brief Computes the aligned byte offset for the next allocation without advancing the
   * cursor.
   *
   * Aligns the actual address `slab_ + offset_` (not just `offset_`), because the slab base
   * is only guaranteed to be aligned to `rmm::CUDA_ALLOCATION_ALIGNMENT` and callers may
   * request larger alignments.
   *
   * @throws rmm::out_of_memory if `bytes` plus alignment padding exceeds the remaining space
   */
  RMM_HIDDEN [[nodiscard]] std::size_t carve_offset(std::size_t bytes, std::size_t alignment) const;

  cuda::mr::any_resource<cuda::mr::device_accessible> upstream_mr_;
  std::size_t const slab_bytes_;
  std::size_t offset_{0};
  void* slab_{nullptr};
  cuda::stream_ref const construction_stream_;
};

}  // namespace detail
}  // namespace mr
RMM_NAMESPACE_END
