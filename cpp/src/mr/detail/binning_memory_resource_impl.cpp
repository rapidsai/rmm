/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <rmm/aligned.hpp>
#include <rmm/detail/error.hpp>
#include <rmm/mr/detail/binning_memory_resource_impl.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cassert>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>

RMM_NAMESPACE_BEGIN
namespace mr {
namespace detail {

binning_memory_resource_impl::binning_memory_resource_impl(cuda::mr::any_device_resource upstream)
  : upstream_mr_{std::move(upstream)}
{
}

binning_memory_resource_impl::binning_memory_resource_impl(cuda::mr::any_device_resource upstream,
                                                           int8_t min_size_exponent,
                                                           int8_t max_size_exponent)
  : upstream_mr_{std::move(upstream)}
{
  for (auto i = min_size_exponent; i <= max_size_exponent; i++) {
    add_bin(1 << i);
  }
}

cuda::mr::device_resource_ref binning_memory_resource_impl::get_upstream_resource() const noexcept
{
  return cuda::mr::device_resource_ref{const_cast<cuda::mr::any_device_resource&>(upstream_mr_)};
}

void binning_memory_resource_impl::add_bin(
  std::size_t allocation_size, std::optional<cuda::mr::device_resource_ref> bin_resource)
{
  allocation_size = align_up(allocation_size, rmm::CUDA_ALLOCATION_ALIGNMENT);

  if (bin_resource.has_value()) {
    resource_bins_.insert({allocation_size, bin_resource.value()});
  } else if (resource_bins_.count(allocation_size) == 0) {
    owned_bin_resources_.push_back(
      std::make_unique<fixed_size_memory_resource>(upstream_mr_, allocation_size));
    resource_bins_.insert({allocation_size, *owned_bin_resources_.back()});
  }
}

cuda::mr::device_resource_ref binning_memory_resource_impl::get_resource_ref(std::size_t bytes)
{
  auto iter = resource_bins_.lower_bound(bytes);
  return (iter != resource_bins_.cend()) ? iter->second : get_upstream_resource();
}

void* binning_memory_resource_impl::allocate(cuda::stream_ref stream,
                                             std::size_t bytes,
                                             std::size_t alignment)
{
  return get_resource_ref(bytes).allocate(stream, bytes, alignment);
}

void binning_memory_resource_impl::deallocate(cuda::stream_ref stream,
                                              void* ptr,
                                              std::size_t bytes,
                                              std::size_t alignment) noexcept
{
  get_resource_ref(bytes).deallocate(stream, ptr, bytes, alignment);
}

void* binning_memory_resource_impl::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  auto const stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
  auto* ptr         = get_resource_ref(bytes).allocate(stream, bytes, alignment);
  // Use cudaStreamSynchronize rather than stream.sync() (cuStreamSynchronize) so fresh threads
  // without a current CUDA context initialize the runtime context when allocate() hits a pure-host
  // fast path.
  RMM_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  return ptr;
}

void binning_memory_resource_impl::deallocate_sync(void* ptr,
                                                   std::size_t bytes,
                                                   std::size_t alignment) noexcept
{
  auto const stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
  get_resource_ref(bytes).deallocate(stream, ptr, bytes, alignment);
  RMM_ASSERT_CUDA_SUCCESS_SAFE_SHUTDOWN(cudaStreamSynchronize(stream.get()));
}

}  // namespace detail
}  // namespace mr
RMM_NAMESPACE_END
