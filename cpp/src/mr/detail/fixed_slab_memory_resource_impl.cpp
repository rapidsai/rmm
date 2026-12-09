/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <rmm/aligned.hpp>
#include <rmm/detail/error.hpp>
#include <rmm/mr/detail/fixed_slab_memory_resource_impl.hpp>
#include <rmm/process_is_exiting.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

RMM_NAMESPACE_BEGIN
namespace mr {
namespace detail {

fixed_slab_memory_resource_impl::fixed_slab_memory_resource_impl(
  cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
  cuda::stream_ref stream,
  std::size_t slab_bytes)
  : upstream_mr_{std::move(upstream)}, slab_bytes_{slab_bytes}, construction_stream_{stream}
{
  RMM_EXPECTS(slab_bytes != 0, "Slab size must be greater than zero.");
  RMM_EXPECTS(rmm::is_aligned(slab_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT),
              "Slab size required to be a multiple of the CUDA allocation alignment");

  slab_ = upstream_mr_.allocate(construction_stream_, slab_bytes_, rmm::CUDA_ALLOCATION_ALIGNMENT);
  RMM_EXPECTS(slab_ != nullptr, "Upstream resource returned a null slab.", rmm::out_of_memory);
}

fixed_slab_memory_resource_impl::~fixed_slab_memory_resource_impl() noexcept
{
  if (rmm::process_is_exiting()) { return; }
  upstream_mr_.deallocate(construction_stream_, slab_, slab_bytes_, rmm::CUDA_ALLOCATION_ALIGNMENT);
}

bool fixed_slab_memory_resource_impl::operator==(
  fixed_slab_memory_resource_impl const& other) const noexcept
{
  return this == std::addressof(other);
}

bool fixed_slab_memory_resource_impl::operator!=(
  fixed_slab_memory_resource_impl const& other) const noexcept
{
  return !(*this == other);
}

cuda::stream_ref fixed_slab_memory_resource_impl::stream() const noexcept
{
  return construction_stream_;
}

std::size_t fixed_slab_memory_resource_impl::slab_bytes() const noexcept { return slab_bytes_; }

void* fixed_slab_memory_resource_impl::data() const noexcept { return slab_; }

std::size_t fixed_slab_memory_resource_impl::carved_bytes() const noexcept { return offset_; }

std::size_t fixed_slab_memory_resource_impl::carve_offset(std::size_t bytes,
                                                          std::size_t alignment) const
{
  auto const required_alignment = std::max(alignment, rmm::CUDA_ALLOCATION_ALIGNMENT);
  auto const remaining          = slab_bytes_ - offset_;

  if (bytes > remaining) {
    throw rmm::out_of_memory{std::string{"Failed to allocate "} + std::to_string(bytes) +
                             " bytes from fixed slab with " + std::to_string(remaining) +
                             " bytes remaining"};
  }

  // Compute the padding needed to align the actual address `slab_ + offset_` (not just
  // `offset_`), since the slab base is only guaranteed to be aligned to
  // `rmm::CUDA_ALLOCATION_ALIGNMENT` and callers may request larger alignments. Masking both
  // terms keeps the intermediate sum bounded by `2 * (required_alignment - 1)`.
  auto const mask    = required_alignment - 1;
  auto const base    = reinterpret_cast<std::uintptr_t>(slab_);
  auto const low     = ((base & mask) + (offset_ & mask)) & mask;
  auto const padding = (required_alignment - low) & mask;

  if (padding > remaining - bytes) {
    throw rmm::out_of_memory{std::string{"Failed to allocate "} + std::to_string(bytes) +
                             " bytes aligned to " + std::to_string(required_alignment) +
                             " bytes from fixed slab with " + std::to_string(remaining) +
                             " bytes remaining"};
  }

  return offset_ + padding;
}

void* fixed_slab_memory_resource_impl::allocate(cuda::stream_ref,
                                                std::size_t bytes,
                                                std::size_t alignment)
{
  if (bytes == 0) { return nullptr; }

  RMM_EXPECTS(rmm::is_supported_alignment(alignment), "Allocation alignment is not a power of 2.");

  // Carving is pure host pointer arithmetic with no CUDA calls; device work using the returned
  // slice on the construction stream is ordered after the slab's upstream allocation.
  auto const start = carve_offset(bytes, alignment);
  offset_          = start + bytes;
  return static_cast<std::byte*>(slab_) + static_cast<std::ptrdiff_t>(start);
}

void fixed_slab_memory_resource_impl::deallocate(cuda::stream_ref,
                                                 void*,
                                                 std::size_t,
                                                 std::size_t) noexcept
{
}

void* fixed_slab_memory_resource_impl::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  if (bytes == 0) { return nullptr; }

  RMM_EXPECTS(rmm::is_supported_alignment(alignment), "Allocation alignment is not a power of 2.");

  auto const start = carve_offset(bytes, alignment);
  RMM_CUDA_TRY(cudaStreamSynchronize(construction_stream_.get()));
  offset_ = start + bytes;
  return static_cast<std::byte*>(slab_) + static_cast<std::ptrdiff_t>(start);
}

void fixed_slab_memory_resource_impl::deallocate_sync(void*, std::size_t, std::size_t) noexcept {}

}  // namespace detail
}  // namespace mr
RMM_NAMESPACE_END
