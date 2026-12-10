/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <rmm/aligned.hpp>
#include <rmm/mr/system_memory_resource.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>

namespace rmm::test {

/**
 * @brief Returns if a pointer points to a device memory or managed memory
 * allocation.
 */
inline bool is_device_accessible_memory(void* ptr)
{
  cudaPointerAttributes attributes{};
  if (cudaSuccess != cudaPointerGetAttributes(&attributes, ptr)) { return false; }
  return attributes.devicePointer != nullptr;
}

inline bool is_properly_aligned(void* ptr)
{
  return rmm::is_pointer_aligned(ptr, rmm::CUDA_ALLOCATION_ALIGNMENT);
}

class host_func_gate {
 public:
  void wait()
  {
    std::unique_lock<std::mutex> lock{mutex_};
    EXPECT_TRUE(condition_.wait_for(lock, std::chrono::seconds{10}, [this] { return released_; }));
    complete_.store(true);
  }

  void release()
  {
    {
      std::lock_guard<std::mutex> lock{mutex_};
      released_ = true;
    }
    condition_.notify_one();
  }

  bool complete() const { return complete_.load(); }

 private:
  std::mutex mutex_;
  std::condition_variable condition_;
  bool released_{false};
  std::atomic<bool> complete_{false};
};

class host_func_gate_release_guard {
 public:
  explicit host_func_gate_release_guard(host_func_gate& gate) : gate_{gate} {}

  host_func_gate_release_guard(host_func_gate& gate, cuda::stream_ref stream)
    : gate_{gate}, stream_{stream}
  {
  }

  ~host_func_gate_release_guard()
  {
    gate_.release();
    if (stream_.has_value()) {
      cudaError_t const status = cudaStreamSynchronize(stream_->get());
      if (status != cudaSuccess) {
        ADD_FAILURE() << "cudaStreamSynchronize failed: " << cudaGetErrorString(status);
        // The callback may still run against the stack-allocated gate; abort rather than tear it
        // down.
        std::terminate();
      }
    }
  }

 private:
  host_func_gate& gate_;
  std::optional<cuda::stream_ref> stream_{std::nullopt};
};

}  // namespace rmm::test
