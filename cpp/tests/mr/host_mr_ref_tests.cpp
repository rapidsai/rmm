/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../byte_literals.hpp"

#include <rmm/aligned.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <deque>
#include <exception>
#include <random>
#include <stdexcept>
#include <thread>

namespace rmm::test {
namespace {
inline bool is_aligned(void* ptr, std::size_t alignment = alignof(std::max_align_t))
{
  return rmm::is_pointer_aligned(ptr, alignment);
}

// Returns true if a pointer points to a device memory or managed memory allocation.
inline bool is_device_memory(void* ptr)
{
  cudaPointerAttributes attributes{};
  if (cudaSuccess != cudaPointerGetAttributes(&attributes, ptr)) { return false; }
  return (attributes.type == cudaMemoryTypeDevice) or (attributes.type == cudaMemoryTypeManaged);
}

/**
 * @brief Returns if a pointer `p` points to pinned host memory.
 */
inline bool is_pinned_memory(void* ptr)
{
  cudaPointerAttributes attributes{};
  if (cudaSuccess != cudaPointerGetAttributes(&attributes, ptr)) { return false; }
  return attributes.type == cudaMemoryTypeHost;
}

constexpr std::size_t size_word{4_B};
constexpr std::size_t size_kb{1_KiB};
constexpr std::size_t size_mb{1_MiB};
constexpr std::size_t size_gb{1_GiB};
constexpr std::size_t size_pb{1_PiB};

struct allocation {
  void* ptr{nullptr};
  std::size_t size{0};
  allocation(void* ptr, std::size_t size) : ptr{ptr}, size{size} {}
  allocation() = default;
};
}  // namespace

template <typename MemoryResourceType>
struct MRRefTest : public ::testing::Test {
  MemoryResourceType mr;
  cuda::mr::synchronous_resource_ref<cuda::mr::host_accessible> ref;

  MRRefTest() : mr{}, ref{mr} {}

  static constexpr std::size_t get_max_alignment()
  {
    // pinned_host_memory_resource uses cudaHostAlloc which only guarantees 256-byte alignment
    if constexpr (std::is_same_v<MemoryResourceType, rmm::mr::pinned_host_memory_resource>) {
      return 256;
    } else {
      return 4096;
    }
  }
};

using resources = ::testing::Types<rmm::mr::pinned_host_memory_resource>;

// static property checks
static_assert(cuda::mr::synchronous_resource_with<rmm::mr::pinned_host_memory_resource,
                                                  cuda::mr::host_accessible>);

TYPED_TEST_SUITE(MRRefTest, resources);

TYPED_TEST(MRRefTest, SelfEquality) { EXPECT_TRUE(this->ref == this->ref); }

TYPED_TEST(MRRefTest, AllocateZeroBytes)
{
  void* ptr{nullptr};
  EXPECT_NO_THROW(ptr = this->ref.allocate_sync(0, rmm::CUDA_ALLOCATION_ALIGNMENT));
  EXPECT_NO_THROW(this->ref.deallocate_sync(ptr, 0, rmm::CUDA_ALLOCATION_ALIGNMENT));
}

TYPED_TEST(MRRefTest, AllocateWord)
{
  void* ptr{nullptr};
  EXPECT_NO_THROW(ptr = this->ref.allocate_sync(size_word, rmm::CUDA_ALLOCATION_ALIGNMENT));
  EXPECT_NE(nullptr, ptr);
  EXPECT_TRUE(is_aligned(ptr));
  EXPECT_FALSE(is_device_memory(ptr));
  EXPECT_NO_THROW(this->ref.deallocate_sync(ptr, size_word, rmm::CUDA_ALLOCATION_ALIGNMENT));
}

TYPED_TEST(MRRefTest, AllocateKB)
{
  void* ptr{nullptr};
  EXPECT_NO_THROW(ptr = this->ref.allocate_sync(size_kb, rmm::CUDA_ALLOCATION_ALIGNMENT));
  EXPECT_NE(nullptr, ptr);
  EXPECT_TRUE(is_aligned(ptr));
  EXPECT_FALSE(is_device_memory(ptr));
  EXPECT_NO_THROW(this->ref.deallocate_sync(ptr, size_kb, rmm::CUDA_ALLOCATION_ALIGNMENT));
}

TYPED_TEST(MRRefTest, AllocateMB)
{
  void* ptr{nullptr};
  EXPECT_NO_THROW(ptr = this->ref.allocate_sync(size_mb, rmm::CUDA_ALLOCATION_ALIGNMENT));
  EXPECT_NE(nullptr, ptr);
  EXPECT_TRUE(is_aligned(ptr));
  EXPECT_FALSE(is_device_memory(ptr));
  EXPECT_NO_THROW(this->ref.deallocate_sync(ptr, size_mb, rmm::CUDA_ALLOCATION_ALIGNMENT));
}

TYPED_TEST(MRRefTest, AllocateGB)
{
  void* ptr{nullptr};
  EXPECT_NO_THROW(ptr = this->ref.allocate_sync(size_gb, rmm::CUDA_ALLOCATION_ALIGNMENT));
  EXPECT_NE(nullptr, ptr);
  EXPECT_TRUE(is_aligned(ptr));
  EXPECT_FALSE(is_device_memory(ptr));
  EXPECT_NO_THROW(this->ref.deallocate_sync(ptr, size_gb, rmm::CUDA_ALLOCATION_ALIGNMENT));
}

TYPED_TEST(MRRefTest, AllocateTooMuch)
{
  void* ptr{nullptr};
  EXPECT_THROW(ptr = this->ref.allocate_sync(size_pb, rmm::CUDA_ALLOCATION_ALIGNMENT),
               std::bad_alloc);
  EXPECT_EQ(nullptr, ptr);
}

TYPED_TEST(MRRefTest, RandomAllocations)
{
  constexpr std::size_t num_allocations{100};
  std::vector<allocation> allocations(num_allocations);

  constexpr std::size_t MAX_ALLOCATION_SIZE{5 * size_mb};

  std::default_random_engine generator;
  std::uniform_int_distribution<std::size_t> distribution(1, MAX_ALLOCATION_SIZE);

  // 100 allocations from [0,5MB)
  std::for_each(
    allocations.begin(), allocations.end(), [&generator, &distribution, this](allocation& alloc) {
      alloc.size = distribution(generator);
      EXPECT_NO_THROW(alloc.ptr =
                        this->ref.allocate_sync(alloc.size, rmm::CUDA_ALLOCATION_ALIGNMENT));
      EXPECT_NE(nullptr, alloc.ptr);
      EXPECT_TRUE(is_aligned(alloc.ptr));
    });

  std::for_each(allocations.begin(), allocations.end(), [this](allocation& alloc) {
    EXPECT_NO_THROW(
      this->ref.deallocate_sync(alloc.ptr, alloc.size, rmm::CUDA_ALLOCATION_ALIGNMENT));
  });
}

TYPED_TEST(MRRefTest, MixedRandomAllocationFree)
{
  std::default_random_engine generator;

  constexpr std::size_t MAX_ALLOCATION_SIZE{10 * size_mb};
  std::uniform_int_distribution<std::size_t> size_distribution(1, MAX_ALLOCATION_SIZE);

  // How often a free will occur. For example, if `1`, then every allocation
  // will immediately be free'd. Or, if 4, on average, a free will occur after
  // every 4th allocation
  constexpr std::size_t FREE_FREQUENCY{4};
  std::uniform_int_distribution<int> free_distribution(1, FREE_FREQUENCY);

  std::deque<allocation> allocations;

  constexpr std::size_t num_allocations{100};
  for (std::size_t i = 0; i < num_allocations; ++i) {
    std::size_t allocation_size = size_distribution(generator);
    EXPECT_NO_THROW(allocations.emplace_back(
      this->ref.allocate_sync(allocation_size, rmm::CUDA_ALLOCATION_ALIGNMENT), allocation_size));
    auto new_allocation = allocations.back();
    EXPECT_NE(nullptr, new_allocation.ptr);
    EXPECT_TRUE(is_aligned(new_allocation.ptr));

    bool const free_front{free_distribution(generator) == free_distribution.max()};

    if (free_front) {
      auto front = allocations.front();
      EXPECT_NO_THROW(
        this->ref.deallocate_sync(front.ptr, front.size, rmm::CUDA_ALLOCATION_ALIGNMENT));
      allocations.pop_front();
    }
  }
  // free any remaining allocations
  for (auto alloc : allocations) {
    EXPECT_NO_THROW(
      this->ref.deallocate_sync(alloc.ptr, alloc.size, rmm::CUDA_ALLOCATION_ALIGNMENT));
    allocations.pop_front();
  }
}

static constexpr std::size_t MinTestedAlignment{16};
static constexpr std::size_t TestedAlignmentMultiplier{2};
static constexpr std::size_t NUM_TRIALS{100};

TYPED_TEST(MRRefTest, AlignmentTest)
{
  std::default_random_engine generator(0);
  constexpr std::size_t MAX_ALLOCATION_SIZE{10 * size_mb};
  std::uniform_int_distribution<std::size_t> size_distribution(1, MAX_ALLOCATION_SIZE);

  const std::size_t max_alignment = TestFixture::get_max_alignment();

  for (std::size_t num_trials = 0; num_trials < NUM_TRIALS; ++num_trials) {
    for (std::size_t alignment = MinTestedAlignment; alignment <= max_alignment;
         alignment *= TestedAlignmentMultiplier) {
      auto allocation_size = size_distribution(generator);
      void* ptr{nullptr};
      EXPECT_NO_THROW(ptr = this->ref.allocate_sync(allocation_size, alignment));
      EXPECT_TRUE(is_aligned(ptr, alignment));
      EXPECT_NO_THROW(this->ref.deallocate_sync(ptr, allocation_size, alignment));
    }
  }
}

TEST(PinnedHostResource, isPinned)
{
  rmm::mr::pinned_host_memory_resource mr;
  cuda::mr::synchronous_resource_ref<cuda::mr::host_accessible> ref{mr};
  void* ptr{nullptr};
  EXPECT_NO_THROW(ptr = ref.allocate_sync(100, rmm::CUDA_ALLOCATION_ALIGNMENT));
  EXPECT_TRUE(is_pinned_memory(ptr));
  EXPECT_NO_THROW(ref.deallocate_sync(ptr, 100, rmm::CUDA_ALLOCATION_ALIGNMENT));
}

TEST(PinnedHostResource, InitializerRunsBeforeRegistration)
{
  constexpr std::size_t bytes{size_mb + 256};
  std::size_t callback_count{};
  rmm::mr::pinned_host_memory_resource mr{[&](void* ptr, std::size_t callback_bytes) {
    ++callback_count;
    EXPECT_NE(nullptr, ptr);
    EXPECT_EQ(bytes, callback_bytes);
    std::memset(ptr, 0x5a, callback_bytes);
  }};

  void* ptr{nullptr};
  EXPECT_NO_THROW(ptr = mr.allocate_sync(bytes));
  EXPECT_EQ(1, callback_count);
  EXPECT_TRUE(is_aligned(ptr, rmm::CUDA_ALLOCATION_ALIGNMENT));
  EXPECT_TRUE(is_pinned_memory(ptr));
  auto const* data = static_cast<unsigned char const*>(ptr);
  EXPECT_EQ(0x5a, data[0]);
  EXPECT_EQ(0x5a, data[bytes - 1]);
  EXPECT_NO_THROW(mr.deallocate_sync(ptr, bytes));
}

TEST(PinnedHostResource, InitializerExceptionRollsBackAllocation)
{
  std::size_t callback_count{};
  rmm::mr::pinned_host_memory_resource mr{[&](void* ptr, std::size_t bytes) {
    if (callback_count++ == 0) { throw std::runtime_error{"injected initializer failure"}; }
    std::memset(ptr, 0, bytes);
  }};

  EXPECT_THROW((void)mr.allocate_sync(size_kb), std::runtime_error);
  void* ptr{nullptr};
  EXPECT_NO_THROW(ptr = mr.allocate_sync(size_kb));
  EXPECT_EQ(2, callback_count);
  EXPECT_TRUE(is_pinned_memory(ptr));
  EXPECT_NO_THROW(mr.deallocate_sync(ptr, size_kb));
}

TEST(PinnedHostResource, InitializerSkipsUnallocatedMemory)
{
  bool callback_called{false};
  rmm::mr::pinned_host_memory_resource mr{[&](void*, std::size_t) { callback_called = true; }};

  EXPECT_EQ(nullptr, mr.allocate_sync(0));
  EXPECT_FALSE(callback_called);
  void* ptr{nullptr};
  EXPECT_THROW(ptr = mr.allocate_sync(size_pb), std::bad_alloc);
  EXPECT_EQ(nullptr, ptr);
  EXPECT_FALSE(callback_called);
}

TEST(PinnedHostResource, InitializerSupportsConcurrentAllocations)
{
  std::atomic<std::size_t> callback_count{};
  rmm::mr::pinned_host_memory_resource mr{[&](void* ptr, std::size_t bytes) {
    callback_count.fetch_add(1, std::memory_order_relaxed);
    std::memset(ptr, 0, bytes);
  }};

  constexpr std::size_t thread_count{8};
  std::vector<std::exception_ptr> errors(thread_count);
  std::vector<std::thread> threads;
  threads.reserve(thread_count);
  for (std::size_t index = 0; index < thread_count; ++index) {
    threads.emplace_back([&, index] {
      try {
        auto* ptr = mr.allocate_sync(size_mb);
        mr.deallocate_sync(ptr, size_mb);
      } catch (...) {
        errors[index] = std::current_exception();
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_EQ(thread_count, callback_count.load(std::memory_order_relaxed));
  EXPECT_TRUE(std::all_of(
    errors.cbegin(), errors.cend(), [](auto const& error) { return error == nullptr; }));
}

TEST(PinnedHostResource, EqualityReflectsAllocationStrategy)
{
  rmm::mr::pinned_host_memory_resource default_mr;
  rmm::mr::host_memory_initializer_t empty_initializer;
  rmm::mr::pinned_host_memory_resource empty_mr{empty_initializer};
  rmm::mr::pinned_host_memory_resource registered_a{[](void*, std::size_t) {}};
  rmm::mr::pinned_host_memory_resource registered_b{[](void*, std::size_t) {}};

  EXPECT_EQ(default_mr, empty_mr);
  EXPECT_NE(default_mr, registered_a);
  EXPECT_EQ(registered_a, registered_b);

  void* ptr{nullptr};
  EXPECT_NO_THROW(ptr = registered_a.allocate_sync(size_kb));
  EXPECT_NO_THROW(registered_b.deallocate_sync(ptr, size_kb));
}
}  // namespace rmm::test
