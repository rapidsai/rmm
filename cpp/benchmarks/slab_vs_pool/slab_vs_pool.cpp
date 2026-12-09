/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/fixed_slab_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <benchmark/benchmark.h>
#include <benchmarks/utilities/cxxopts.hpp>

#include <memory>
#include <string>
#include <vector>

namespace {

cuda::stream_ref stream() { return cuda::stream_ref{cudaStreamLegacy}; }

// The suggested alternative: one pool with initial_size == maximum_size, used directly as the
// batch allocator. Constructed ONCE per cell — steady state: every iteration reuses free lists.
std::unique_ptr<rmm::mr::pool_memory_resource> make_pool_max(std::size_t num_buffers,
                                                             std::size_t buffer_size)
{
  auto const total = num_buffers * buffer_size;
  return std::make_unique<rmm::mr::pool_memory_resource>(
    rmm::mr::cuda_memory_resource{}, total, total);
}

// Pool arm batch: carve N slices stream-ordered via the ref interface, then free each.
void pool_batch(rmm::mr::pool_memory_resource& pool,
                std::size_t num_buffers,
                std::size_t buffer_size,
                std::vector<void*>& ptrs,
                bool with_memset)
{
  auto ref = rmm::device_async_resource_ref{pool};
  for (std::size_t i = 0; i < num_buffers; ++i) {
    ptrs.push_back(ref.allocate(stream(), buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT));
  }
  if (with_memset) {
    for (auto* p : ptrs) {
      cudaMemsetAsync(p, 0, buffer_size, stream().get());
    }
  }
  for (auto* p : ptrs) {
    ref.deallocate(stream(), p, buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
  }
}

// Slab arm batch: construct a fresh slab over the SAME pool (one upstream pool allocation),
// carve N slices stream-ordered, memset, then destroy the slab — one stream-ordered release.
void slab_batch(rmm::mr::pool_memory_resource& pool,
                std::size_t num_buffers,
                std::size_t buffer_size,
                std::vector<void*>& ptrs,
                bool with_memset)
{
  auto const total = num_buffers * buffer_size;
  rmm::mr::fixed_slab_memory_resource slab{
    cuda::mr::any_resource<cuda::mr::device_accessible>{pool}, stream(), total};
  for (std::size_t i = 0; i < num_buffers; ++i) {
    ptrs.push_back(slab->allocate(stream(), buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT));
  }
  if (with_memset) {
    for (auto* p : ptrs) {
      cudaMemsetAsync(p, 0, buffer_size, stream().get());
    }
  }
  // ~fixed_slab_memory_resource: single stream-ordered release of the whole slab.
}

// Full steady-state cycle: carve N, memset each, release, repeat. No pauses — the realistic
// usage the suggestion targets (pool keeps paying free-list costs; slab release is one call).
void bm_cycle(benchmark::State& state, bool use_slab)
{
  auto const n           = state.range(0);
  auto const sz          = state.range(1);
  auto const num_buffers = static_cast<std::size_t>(n);
  auto const buffer_size = static_cast<std::size_t>(sz);
  auto pool              = make_pool_max(num_buffers, buffer_size);
  std::vector<void*> ptrs;
  ptrs.reserve(num_buffers);
  for (auto _ : state) {
    ptrs.clear();
    if (use_slab) {
      slab_batch(*pool, num_buffers, buffer_size, ptrs, true);
    } else {
      pool_batch(*pool, num_buffers, buffer_size, ptrs, true);
    }
  }
  state.SetItemsProcessed(n * static_cast<int64_t>(state.iterations()));
  state.counters["buffers"]          = static_cast<double>(n);
  state.counters["bytes_per_buffer"] = static_cast<double>(sz);
}

// Allocate-only: slab construction/destruction paused; timed region covers the N carves.
void bm_alloc(benchmark::State& state, bool use_slab)
{
  auto const n           = state.range(0);
  auto const sz          = state.range(1);
  auto const num_buffers = static_cast<std::size_t>(n);
  auto const buffer_size = static_cast<std::size_t>(sz);
  auto pool              = make_pool_max(num_buffers, buffer_size);
  std::vector<void*> ptrs;
  ptrs.reserve(num_buffers);
  auto const total = num_buffers * buffer_size;
  for (auto _ : state) {
    ptrs.clear();
    std::unique_ptr<rmm::mr::fixed_slab_memory_resource> slab;
    state.PauseTiming();
    if (use_slab) {
      slab = std::make_unique<rmm::mr::fixed_slab_memory_resource>(
        cuda::mr::any_resource<cuda::mr::device_accessible>{*pool}, stream(), total);
    }
    state.ResumeTiming();
    if (use_slab) {
      for (std::size_t i = 0; i < num_buffers; ++i) {
        ptrs.push_back(slab->allocate(stream(), buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT));
      }
    } else {
      auto ref = rmm::device_async_resource_ref{*pool};
      for (std::size_t i = 0; i < num_buffers; ++i) {
        ptrs.push_back(ref.allocate(stream(), buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT));
      }
    }
    state.PauseTiming();
    if (use_slab) {
      slab.reset();  // release excluded from the alloc measurement
    } else {
      auto ref = rmm::device_async_resource_ref{*pool};
      for (auto* p : ptrs) {
        ref.deallocate(stream(), p, buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
      }
    }
    state.ResumeTiming();
  }
  state.SetItemsProcessed(n * static_cast<int64_t>(state.iterations()));
  state.counters["buffers"]          = static_cast<double>(n);
  state.counters["bytes_per_buffer"] = static_cast<double>(sz);
}

// Deallocate-only: setup (carve) paused; timed region covers ONLY the release path.
// Pool: N stream-ordered free-list returns. Slab: ONE release of the whole slab.
void bm_dealloc(benchmark::State& state, bool use_slab)
{
  auto const n           = state.range(0);
  auto const sz          = state.range(1);
  auto const num_buffers = static_cast<std::size_t>(n);
  auto const buffer_size = static_cast<std::size_t>(sz);
  auto pool              = make_pool_max(num_buffers, buffer_size);
  std::vector<void*> ptrs;
  ptrs.reserve(num_buffers);
  auto const total = num_buffers * buffer_size;
  for (auto _ : state) {
    state.PauseTiming();
    ptrs.clear();
    std::unique_ptr<rmm::mr::fixed_slab_memory_resource> slab;
    if (use_slab) {
      slab = std::make_unique<rmm::mr::fixed_slab_memory_resource>(
        cuda::mr::any_resource<cuda::mr::device_accessible>{*pool}, stream(), total);
      for (std::size_t i = 0; i < num_buffers; ++i) {
        ptrs.push_back(slab->allocate(stream(), buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT));
      }
    } else {
      auto ref = rmm::device_async_resource_ref{*pool};
      for (std::size_t i = 0; i < num_buffers; ++i) {
        ptrs.push_back(ref.allocate(stream(), buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT));
      }
    }
    state.ResumeTiming();
    if (use_slab) {
      slab.reset();
    } else {
      auto ref = rmm::device_async_resource_ref{*pool};
      for (auto* p : ptrs) {
        ref.deallocate(stream(), p, buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
      }
    }
  }
  state.SetItemsProcessed(n * static_cast<int64_t>(state.iterations()));
  state.counters["buffers"]          = static_cast<double>(n);
  state.counters["bytes_per_buffer"] = static_cast<double>(sz);
}

// Memset-only ceiling: identical touch pattern, zero allocator work.
void bm_memset(benchmark::State& state)
{
  auto const n           = state.range(0);
  auto const sz          = state.range(1);
  auto const num_buffers = static_cast<std::size_t>(n);
  auto const buffer_size = static_cast<std::size_t>(sz);
  rmm::mr::cuda_memory_resource cuda_mr{};
  auto* const base =
    cuda_mr.allocate(stream(), num_buffers * buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
  for (auto _ : state) {
    for (std::size_t i = 0; i < num_buffers; ++i) {
      cudaMemsetAsync(static_cast<char*>(base) + i * buffer_size, 0, buffer_size, stream().get());
    }
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(n * static_cast<int64_t>(state.iterations()));
  state.counters["buffers"]          = static_cast<double>(n);
  state.counters["bytes_per_buffer"] = static_cast<double>(sz);
  cuda_mr.deallocate(stream(), base, num_buffers * buffer_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
}

void apply_grid(benchmark::Benchmark* bench)
{
  for (int n : std::vector<int>{8, 16, 64, 256, 512}) {
    for (int size : std::vector<int>{1 << 8, 1 << 12, 1 << 16, 1 << 20, 1 << 24}) {
      bench->Args({n, size});
    }
  }
  bench->Unit(benchmark::kMicrosecond);
}

}  // namespace

int main(int argc, char** argv)
{
  ::benchmark::Initialize(&argc, argv);

  cxxopts::Options options(
    "RMM Slab vs Pool Benchmark",
    "fixed_slab_memory_resource(pool) vs pool_memory_resource(initial=max).");
  options.add_options()(
    "r,resource", "pool or slab", cxxopts::value<std::string>()->default_value("pool"));
  options.add_options()(
    "n,numbuf", "buffers per iteration", cxxopts::value<int>()->default_value("64"));
  options.add_options()(
    "s,size", "bytes per buffer", cxxopts::value<int>()->default_value("1048576"));

  try {
    auto const parsed   = options.parse(argc, argv);
    auto const resource = parsed["resource"].as<std::string>();
    if (resource != "pool" && resource != "slab") {
      std::cout << "Error: unknown resource: " << resource << " (use pool or slab)\n";
      return 1;
    }
    auto const use_slab = resource == "slab";

    auto const register_bench = [&](auto fn, char const* name) {
      auto* bench = benchmark::RegisterBenchmark(
        name, [fn, use_slab](benchmark::State& st) { fn(st, use_slab); });
      apply_grid(bench);
    };

    register_bench(bm_cycle, ("BM_Cycle/" + resource).c_str());
    register_bench(bm_alloc, ("BM_Alloc/" + resource).c_str());
    register_bench(bm_dealloc, ("BM_Dealloc/" + resource).c_str());
    if (use_slab) {
      // Memset ceiling is arm-independent; registered once per run to keep outputs paired.
      apply_grid(benchmark::RegisterBenchmark("BM_MemsetOnly", bm_memset));
    }
  } catch (std::exception const& e) {
    std::cout << "Error: " << e.what() << "\n";
    return 1;
  }

  ::benchmark::RunSpecifiedBenchmarks();
  ::benchmark::Shutdown();
  return 0;
}
