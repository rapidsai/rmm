/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/detail/error.hpp>
#include <rmm/detail/export.hpp>
#include <rmm/detail/format.hpp>
#include <rmm/logger.hpp>
#include <rmm/process_is_exiting.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef RMM_DEBUG_PRINT
#include <iostream>
#endif

RMM_NAMESPACE_BEGIN
namespace mr::detail {

inline std::atomic<std::uint64_t> next_stream_ordered_pool_id{1};

using cu_stream_get_id_fn = int (*)(cudaStream_t, unsigned long long*);
using cu_event_record_fn  = int (*)(cudaEvent_t, cudaStream_t);

#if CUDART_VERSION >= 12000
template <typename FnPtr>
[[nodiscard]] inline FnPtr resolve_driver_entry_point(char const* symbol) noexcept
{
  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult query_result{};
  if (cudaGetDriverEntryPointByVersion(
        symbol, &ptr, 12000U, static_cast<unsigned long long>(cudaEnableDefault), &query_result) ==
        cudaSuccess &&
      query_result == cudaDriverEntryPointSuccess && ptr != nullptr) {
    FnPtr fn = nullptr;
    static_assert(sizeof(fn) == sizeof(ptr));
    std::memcpy(&fn, &ptr, sizeof(fn));
    return fn;
  }
  return nullptr;
}
#endif

[[nodiscard]] inline unsigned long long query_stream_id(cudaStream_t stream) noexcept
{
  unsigned long long stream_id{};
#if CUDART_VERSION >= 12000
  static auto const cu_stream_get_id =
    resolve_driver_entry_point<cu_stream_get_id_fn>("cuStreamGetId");
  if (cu_stream_get_id != nullptr && cu_stream_get_id(stream, &stream_id) == 0) {
    return stream_id;
  }
#endif
  RMM_ASSERT_CUDA_SUCCESS(cudaStreamGetId(stream, &stream_id));
  return stream_id;
}

inline cudaError_t record_stream_event(cudaEvent_t event, cudaStream_t stream) noexcept
{
#if CUDART_VERSION >= 12000
  static auto const cu_event_record =
    resolve_driver_entry_point<cu_event_record_fn>("cuEventRecord");
  if (cu_event_record != nullptr && cu_event_record(event, stream) == 0) { return cudaSuccess; }
#endif
  return cudaEventRecord(event, stream);
}

struct ptds_tls_cache {
  static constexpr std::size_t max_fast_devices = 16;
  static constexpr std::size_t cache_ways       = 2;

  struct slot_entry {
    std::uint64_t pool_id{};
    void* entry{};
  };

  std::array<slot_entry, cache_ways> slots{};
  std::array<cudaEvent_t, max_fast_devices> events{};
};

[[nodiscard]] inline cudaEvent_t get_or_create_tls_event_slow(std::size_t device_index)
{
  // Deliberately leaked: calling into the CUDA runtime from thread_local destructors
  // after main returns is undefined behavior.
  thread_local std::vector<cudaEvent_t> extra_events;
  if (device_index >= extra_events.size()) { extra_events.resize(device_index + 1, nullptr); }
  auto& event = extra_events[device_index];
  if (event == nullptr) {
    RMM_ASSERT_CUDA_SUCCESS(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  }
  return event;
}

[[nodiscard]] inline cudaEvent_t get_or_create_tls_event(ptds_tls_cache& tls,
                                                         rmm::cuda_device_id device_id)
{
  auto const device_index = static_cast<std::size_t>(device_id.value());
  if (device_index < ptds_tls_cache::max_fast_devices) [[likely]] {
    auto& event = tls.events[device_index];
    if (event == nullptr) [[unlikely]] {
      RMM_ASSERT_CUDA_SUCCESS(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    return event;
  }
  return get_or_create_tls_event_slow(device_index);
}

/**
 * @brief A CRTP helper function
 *
 * https://www.fluentcpp.com/2017/05/19/crtp-helper/
 *
 * Does two things:
 * 1. Makes "crtp" explicit in the inheritance structure of a CRTP base class.
 * 2. Avoids having to `static_cast` in a lot of places
 *
 * @tparam T The derived class in a CRTP hierarchy
 */
template <typename T>
struct crtp {
  [[nodiscard]] T& underlying() { return static_cast<T&>(*this); }
  [[nodiscard]] T const& underlying() const { return static_cast<T const&>(*this); }
};

/**
 * @brief Base class for a stream-ordered memory resource
 *
 * This base class uses CRTP (https://en.wikipedia.org/wiki/Curiously_recurring_template_pattern)
 * to provide static polymorphism to enable defining suballocator resources that maintain separate
 * pools per stream. All of the stream-ordering logic is contained in this class, but the logic
 * to determine how memory pools are managed and the type of allocation is implemented in a derived
 * class and in a free list class.
 *
 * For example, a coalescing pool memory resource uses a coalescing_free_list and maintains data
 * structures for allocated blocks and has functions to allocate and free blocks and to expand the
 * pool.
 *
 * Classes derived from stream_ordered_memory_resource must implement the following four methods,
 * documented separately:
 *
 * 1. `std::size_t get_maximum_allocation_size() const`
 * 2. `block_type expand_pool(std::size_t size, free_list& blocks, cuda::stream_ref stream)`
 * 3. `split_block allocate_from_block(block_type const& b, std::size_t size)`
 * 4. `block_type free_block(void* ptr, std::size_t size) noexcept`
 */
template <typename PoolResource, typename FreeListType>
class stream_ordered_memory_resource : public crtp<PoolResource> {
 public:
  ~stream_ordered_memory_resource() { release(); }

  stream_ordered_memory_resource()                                                 = default;
  stream_ordered_memory_resource(stream_ordered_memory_resource const&)            = delete;
  stream_ordered_memory_resource(stream_ordered_memory_resource&&)                 = delete;
  stream_ordered_memory_resource& operator=(stream_ordered_memory_resource const&) = delete;
  stream_ordered_memory_resource& operator=(stream_ordered_memory_resource&&)      = delete;

  /**
   * @brief Allocates memory of size at least `bytes` bytes.
   *
   * The returned pointer has at least 256B alignment.
   *
   * @throws `std::bad_alloc` if the requested allocation could not be fulfilled
   *
   * @param stream The stream in which to order this allocation
   * @param bytes The size in bytes of the allocation
   * @param alignment Unused; alignment is always at least `CUDA_ALLOCATION_ALIGNMENT`
   * @return void* Pointer to the newly allocated memory
   */
  [[nodiscard]] void* allocate(cuda::stream_ref stream,
                               std::size_t bytes,
                               std::size_t /*alignment*/)
  {
    RMM_LOG_TRACE("[A][stream %s][%zuB]", rmm::detail::format_stream(stream), bytes);

    if (bytes == 0) { return nullptr; }

    lock_guard lock(mtx_);

    auto* const entry = get_entry(stream);

    // Check the size before aligning it: a size within the alignment of SIZE_MAX would otherwise
    // wrap around to zero in `align_up` and be served from an existing block.
    RMM_EXPECTS(bytes <= rmm::align_down(this->underlying().get_maximum_allocation_size(),
                                         rmm::CUDA_ALLOCATION_ALIGNMENT),
                std::string("Maximum allocation size exceeded (failed to allocate ") +
                  rmm::detail::format_bytes(bytes) + ")",
                rmm::out_of_memory);
    bytes            = rmm::align_up(bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
    auto const block = this->underlying().get_block(bytes, entry);

    RMM_LOG_TRACE("[A][stream %s][%zuB][%p]",
                  rmm::detail::format_stream(entry->stream),
                  bytes,
                  block.pointer());

    log_summary_trace();

    return block.pointer();
  }

  /**
   * @brief Deallocate memory pointed to by `ptr`.
   *
   * @param stream The stream in which to order this deallocation
   * @param ptr Pointer to be deallocated
   * @param bytes The size in bytes of the allocation to deallocate
   * @param alignment Unused
   */
  void deallocate(cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t /*alignment*/) noexcept
  {
    RMM_LOG_TRACE("[D][stream %s][%zuB][%p]", rmm::detail::format_stream(stream), bytes, ptr);

    if (bytes == 0 || ptr == nullptr) { return; }

    lock_guard lock(mtx_);
    auto* const entry = get_entry(stream);

    bytes            = rmm::align_up(bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
    auto const block = this->underlying().free_block(ptr, bytes);

    // TODO: cudaEventRecord has significant overhead on deallocations. For the non-PTDS case
    // we may be able to delay recording the event in some situations. But using events rather
    // than streams allows stealing from deleted streams.
    RMM_ASSERT_CUDA_SUCCESS(record_stream_event(entry->event, entry->stream));

    entry->blocks.insert(block);

    log_summary_trace();
  }

  /**
   * @brief Allocates memory of size at least `bytes` synchronously.
   *
   * @throws `std::bad_alloc` if the requested allocation could not be fulfilled
   *
   * @param bytes The size in bytes of the allocation
   * @param alignment Alignment of the allocation
   * @return void* Pointer to the newly allocated memory
   */
  [[nodiscard]] void* allocate_sync(std::size_t bytes,
                                    std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    auto const stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
    void* ptr         = allocate(stream, bytes, alignment);
    RMM_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    return ptr;
  }

  /**
   * @brief Deallocate memory pointed to by `ptr` synchronously.
   *
   * @param ptr Pointer to be deallocated
   * @param bytes The size in bytes of the allocation to deallocate
   * @param alignment Alignment of the allocation
   */
  void deallocate_sync(
    void* ptr,
    std::size_t bytes,
    [[maybe_unused]] std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    auto const stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
    deallocate(stream, ptr, bytes, alignment);
    RMM_ASSERT_CUDA_SUCCESS_SAFE_SHUTDOWN(cudaStreamSynchronize(stream.get()));
  }

 protected:
  using free_list  = FreeListType;
  using block_type = typename free_list::block_type;
  using lock_guard = std::lock_guard<std::mutex>;

  using stream_id_type = unsigned long long;  ///< Stream identifier returned by cudaStreamGetId
  // Derived classes must implement these four methods

  /*
   * @brief Get the maximum size of a single allocation supported by this suballocator memory
   * resource
   *
   * Default implementation is the maximum `std::size_t` value, but fixed-size allocators will have
   * a lower limit. Override this function in derived classes as necessary.
   *
   * @return std::size_t The maximum size of a single allocation supported by this memory resource
   */
  // std::size_t get_maximum_allocation_size() const

  /*
   * @brief Allocate space (typically from upstream) to supply the suballocation pool and return
   * a sufficiently sized block.
   *
   * This function returns a block because in some suballocators, a single block is allocated
   * from upstream and returned. In other suballocators, many blocks are created from upstream. In
   * the latter case, the function returns one block and inserts all the rest into the free list
   * `blocks`.
   *
   * @param size The minimum size block to return
   * @param blocks The free list into which to optionally insert new blocks
   * @param stream The stream on which the memory is to be used.
   * @return block_type a block of at least `size` bytes
   */
  // block_type expand_pool(std::size_t size, free_list& blocks, cuda::stream_ref stream)

  /// Pair representing a block that has been split for allocation
  using split_block = std::pair<block_type, block_type>;

  /*
   * @brief Split block `b` if necessary to return a pointer to memory of `size` bytes.
   *
   * If the block is split, the remainder is returned as the remainder element in the output
   * `split_block`.
   *
   * @param b The block to allocate from.
   * @param size The size in bytes of the requested allocation.
   * @param stream_event The stream and associated event on which the allocation will be used.
   * @return A `split_block` comprising the allocated pointer and any unallocated remainder of the
   * input block.
   */
  // split_block allocate_from_block(block_type const& b, std::size_t size)

  /*
   * @brief Finds, frees and returns the block associated with pointer `ptr`.
   *
   * @param ptr The pointer to the memory to free.
   * @param size The size of the memory to free. Must be equal to the original allocation size.
   * @return The (now freed) block associated with `ptr`. The caller is expected to return the block
   * to the pool.
   */
  // block_type free_block(void* ptr, std::size_t size) noexcept

  /**
   * @brief Returns the block `b` (last used on stream `stream_event`) to the pool.
   *
   * @param block The block to insert into the pool.
   * @param stream The stream on which the memory was last used.
   */
  void insert_block(block_type const& block, cuda::stream_ref stream)
  {
    get_entry(stream)->blocks.insert(block);
  }

  void insert_blocks(free_list&& blocks, cuda::stream_ref stream)
  {
    get_entry(stream)->blocks.insert(std::move(blocks));
  }

#ifdef RMM_DEBUG_PRINT
  void print_free_blocks() const
  {
    auto print_entry = [](stream_entry const& entry) {
      if (entry.blocks.is_empty()) { return; }
      std::cout << "stream: " << entry.stream << " event: " << entry.event << " ";
      entry.blocks.print();
      std::cout << std::endl;
    };
    std::cout << "stream free blocks: ";
    print_entry(legacy_entry_);
    for (auto const* entry : all_other_entries_) {
      print_entry(*entry);
    }
    std::cout << std::endl;
  }
#endif

  /**
   * @brief Get the mutex object
   *
   * @return std::mutex
   */
  std::mutex& get_mutex() { return mtx_; }

 private:
  static constexpr std::size_t inline_entry_capacity = 8;
  static constexpr std::size_t linear_index_capacity = 16;

  struct stream_entry {
    stream_id_type stream_id{};
    cudaStream_t stream{};
    cudaEvent_t event{nullptr};
    free_list blocks{};
    bool is_tls_event{false};
  };

  struct explicit_key {
    stream_id_type id{};
    stream_entry* entry{};
  };

  struct ptds_key {
    cudaEvent_t event{};
    stream_entry* entry{};
  };

  static bool is_per_thread_default(cuda::stream_ref stream) noexcept
  {
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
    return stream.get() == cudaStreamPerThread || stream.get() == nullptr;
#else
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
    return stream.get() == cudaStreamPerThread;
#endif
  }

  static bool is_default(cuda::stream_ref stream) noexcept
  {
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
    return stream.get() == cudaStreamLegacy;
#else
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
    return stream.get() == cudaStreamLegacy || stream.get() == nullptr;
#endif
  }

  stream_entry* allocate_entry(stream_id_type stream_id,
                               cudaStream_t stream,
                               cudaEvent_t event,
                               bool is_tls_event)
  {
    stream_entry* entry = nullptr;
    if (inline_count_ < inline_entry_capacity) {
      auto& slot = inline_entries_[inline_count_++];
      slot.emplace();
      entry = &(*slot);
    } else {
      entry = &overflow_entries_.emplace_back();
    }
    entry->stream_id    = stream_id;
    entry->stream       = stream;
    entry->event        = event;
    entry->is_tls_event = is_tls_event;
    all_other_entries_.push_back(entry);
    return entry;
  }

  stream_entry* get_legacy_entry()
  {
    if (legacy_entry_.event == nullptr) [[unlikely]] {
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
      legacy_entry_.stream = cudaStreamLegacy;
      RMM_ASSERT_CUDA_SUCCESS(
        cudaEventCreateWithFlags(&legacy_entry_.event, cudaEventDisableTiming));
    }
    return &legacy_entry_;
  }

  stream_entry* find_or_create_ptds_entry(cudaEvent_t event)
  {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
    auto* const ptds_stream = cudaStreamPerThread;
    if (ptds_index_.empty()) {
      for (std::size_t i = 0; i < small_ptds_count_; ++i) {
        if (small_ptds_keys_[i].event == event) { return small_ptds_keys_[i].entry; }
      }
      auto* const entry = allocate_entry(0, ptds_stream, event, true);
      if (small_ptds_count_ < linear_index_capacity) {
        small_ptds_keys_[small_ptds_count_++] = {event, entry};
      } else {
        ptds_index_.reserve(linear_index_capacity * 2);
        for (std::size_t i = 0; i < small_ptds_count_; ++i) {
          ptds_index_.emplace(small_ptds_keys_[i].event, small_ptds_keys_[i].entry);
        }
        ptds_index_.emplace(event, entry);
      }
      return entry;
    }
    if (auto const iter = ptds_index_.find(event); iter != ptds_index_.end()) {
      return iter->second;
    }
    auto* const entry = allocate_entry(0, ptds_stream, event, true);
    ptds_index_.emplace(event, entry);
    return entry;
  }

  stream_entry* get_ptds_entry()
  {
    // Direct-mapped 2-way TLS cache keyed by monotonic pool_id_ avoids pool-address ABA
    // and skips per-pool event lookup on the steady-state PTDS path.
    thread_local ptds_tls_cache tls{};
    if (tls.slots[0].pool_id == pool_id_) [[likely]] {
      return static_cast<stream_entry*>(tls.slots[0].entry);
    }
    if (tls.slots[1].pool_id == pool_id_) {
      std::swap(tls.slots[0], tls.slots[1]);
      return static_cast<stream_entry*>(tls.slots[0].entry);
    }
    auto* const entry = find_or_create_ptds_entry(get_or_create_tls_event(tls, device_id_));
    tls.slots[1]      = tls.slots[0];
    tls.slots[0]      = {pool_id_, entry};
    return entry;
  }

  stream_entry* get_explicit_entry(cuda::stream_ref stream)
  {
    auto const stream_id = query_stream_id(stream.get());
    if (mru_entry_ != nullptr && mru_stream_id_ == stream_id) [[likely]] { return mru_entry_; }
    stream_entry* found = nullptr;
    if (explicit_index_.empty()) {
      for (std::size_t i = 0; i < small_explicit_count_; ++i) {
        if (small_explicit_keys_[i].id == stream_id) {
          found = small_explicit_keys_[i].entry;
          break;
        }
      }
    } else if (auto const iter = explicit_index_.find(stream_id); iter != explicit_index_.end()) {
      found = iter->second;
    }
    if (found == nullptr) {
      cudaEvent_t event{};
      RMM_ASSERT_CUDA_SUCCESS(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
      found = allocate_entry(stream_id, stream.get(), event, false);
      if (explicit_index_.empty() && small_explicit_count_ < linear_index_capacity) {
        small_explicit_keys_[small_explicit_count_++] = {stream_id, found};
      } else {
        if (explicit_index_.empty()) {
          explicit_index_.reserve(linear_index_capacity * 2);
          for (std::size_t i = 0; i < small_explicit_count_; ++i) {
            explicit_index_.emplace(small_explicit_keys_[i].id, small_explicit_keys_[i].entry);
          }
        }
        explicit_index_.emplace(stream_id, found);
      }
    }
    mru_stream_id_ = stream_id;
    mru_entry_     = found;
    return found;
  }

  /**
   * @brief Get the unified stream entry (event and free list) associated with `stream`.
   *
   * Legacy default stream resolves directly to the inline `legacy_entry_` slot without querying
   * stream IDs. Per-thread default stream resolves via a thread-local slot cache backed by a
   * deliberately leaked per-device event. Explicit streams are keyed by CUDA stream ID.
   *
   * @param stream The stream for which to retrieve the entry.
   * @return Pointer to the pointer-stable `stream_entry` for `stream`.
   */
  stream_entry* get_entry(cuda::stream_ref stream)
  {
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    if (is_per_thread_default(stream)) { return get_ptds_entry(); }
    if (is_default(stream)) { return get_legacy_entry(); }
#else
    if (is_default(stream)) { return get_legacy_entry(); }
    if (is_per_thread_default(stream)) { return get_ptds_entry(); }
#endif
    return get_explicit_entry(stream);
  }

  /**
   * @brief Splits a block into an allocated block of `size` bytes and a remainder block, and
   * inserts the remainder into a free list.
   *
   * @param block The block to split into allocated and remainder portions.
   * @param size The size of the block to allocate from `b`.
   * @param blocks The `free_list` in which to insert the remainder block.
   * @return The allocated block.
   */
  block_type allocate_and_insert_remainder(block_type block, std::size_t size, free_list& blocks)
  {
    auto const [allocated, remainder] = this->underlying().allocate_from_block(block, size);
    if (remainder.is_valid()) { blocks.insert(remainder); }
    return allocated;
  }

  /**
   * @brief Get an available memory block of at least `size` bytes
   *
   * @param size The number of bytes to allocate
   * @param entry The stream entry on which the allocation will be used.
   * @return block_type A block of memory of at least `size` bytes
   */
  block_type get_block(std::size_t size, stream_entry* entry)
  {
    // Try to find a satisfactory block in free list for the same stream (no sync required)
    if (block_type const block = entry->blocks.get_block(size); block.is_valid()) {
      return allocate_and_insert_remainder(block, size, entry->blocks);
    }

    // Try to find an existing block in another stream
    if (block_type const block = get_block_from_other_stream(size, entry, false);
        block.is_valid()) {
      return block;
    }

    // no large enough blocks available on other streams, so sync and merge until we find one
    if (block_type const block = get_block_from_other_stream(size, entry, true); block.is_valid()) {
      return block;
    }

    log_summary_trace();

    // no large enough blocks available after merging, so grow the pool
    block_type const block = this->underlying().expand_pool(size, entry->blocks, entry->stream);

    return allocate_and_insert_remainder(block, size, entry->blocks);
  }

  block_type try_other_entry(std::size_t size,
                             stream_entry* dst,
                             stream_entry* other,
                             bool merge_first)
  {
    if (other == dst || other->blocks.is_empty()) { return block_type{}; }

    block_type result{};
    if (merge_first) {
      merge_lists(dst, other);

      RMM_LOG_DEBUG("[A][Stream %s][%zuB][Merged stream %s]",
                    rmm::detail::format_stream(dst->stream),
                    size,
                    rmm::detail::format_stream(other->stream));

      if (block_type const block = dst->blocks.get_block(size); block.is_valid()) {
        result = allocate_and_insert_remainder(block, size, dst->blocks);
      }
    } else if (block_type const block = other->blocks.get_block(size); block.is_valid()) {
      // Since we found a block associated with a different stream, we have to insert a wait
      // on the stream's associated event into the allocating stream.
      RMM_CUDA_TRY(cudaStreamWaitEvent(dst->stream, other->event, 0));
      result = allocate_and_insert_remainder(block, size, other->blocks);
    }

    if (result.is_valid()) {
      RMM_LOG_DEBUG((merge_first) ? "[A][Stream %s][%zuB][Found after merging stream %s]"
                                  : "[A][Stream %s][%zuB][Taken from stream %s]",
                    rmm::detail::format_stream(dst->stream),
                    size,
                    rmm::detail::format_stream(other->stream));
    }
    return result;
  }

  /**
   * @brief Find a free block of at least `size` bytes in a `free_list` with a different
   * stream/event than `dst`.
   *
   * If an appropriate block is found in a free list F associated with event E,
   * `dst->stream` will be made to wait on event E.
   *
   * @param size The requested size of the allocation.
   * @param dst The stream entry on which the allocation is being requested.
   * @param merge_first If true, merge other streams' free lists into `dst` before searching.
   * @return A block with non-null pointer and size >= `size`, or an invalid block if none is
   *         available.
   */
  block_type get_block_from_other_stream(std::size_t size, stream_entry* dst, bool merge_first)
  {
    if (block_type const block = try_other_entry(size, dst, &legacy_entry_, merge_first);
        block.is_valid()) {
      return block;
    }
    for (auto* other : all_other_entries_) {
      if (block_type const block = try_other_entry(size, dst, other, merge_first);
          block.is_valid()) {
        return block;
      }
    }
    return block_type{};
  }

  void merge_lists(stream_entry* dst, stream_entry* other)
  {
    // Since we found a block associated with a different stream, we have to insert a wait
    // on the stream's associated event into the allocating stream.
    RMM_CUDA_TRY(cudaStreamWaitEvent(dst->stream, other->event, 0));

    // Merge the two free lists and clear the donor because `coalescing_free_list::insert`
    // does not empty its rvalue input and `other` remains alive for pointer stability.
    dst->blocks.insert(std::move(other->blocks));
    other->blocks.clear();

    // The merged-in blocks are now keyed by `dst->event`, but that event's last
    // recorded position (if it was ever recorded) precedes the wait just enqueued above.
    // Re-record the event so that later consumers of these blocks that synchronize on it
    // (a cross-stream steal or merge, or `release()`) transitively wait on `other->event`,
    // and therefore on any work still in flight on the donor stream.
    RMM_CUDA_TRY(record_stream_event(dst->event, dst->stream));
  }

  /**
   * @brief Clear free lists and events
   *
   * Note: only called by destructor.
   */
  void release()
  {
    lock_guard lock(mtx_);

    if (rmm::process_is_exiting()) { return; }

    if (legacy_entry_.event != nullptr) {
      RMM_ASSERT_CUDA_SUCCESS_SAFE_SHUTDOWN(cudaEventSynchronize(legacy_entry_.event));
      RMM_ASSERT_CUDA_SUCCESS_SAFE_SHUTDOWN(cudaEventDestroy(legacy_entry_.event));
      legacy_entry_.event = nullptr;
    }
    legacy_entry_.blocks.clear();

    for (auto* entry : all_other_entries_) {
      if (!entry->is_tls_event && entry->event != nullptr) {
        RMM_ASSERT_CUDA_SUCCESS_SAFE_SHUTDOWN(cudaEventSynchronize(entry->event));
        RMM_ASSERT_CUDA_SUCCESS_SAFE_SHUTDOWN(cudaEventDestroy(entry->event));
        entry->event = nullptr;
      }
      entry->blocks.clear();
    }

    all_other_entries_.clear();
    explicit_index_.clear();
    ptds_index_.clear();
    overflow_entries_.clear();
    for (std::size_t i = 0; i < inline_count_; ++i) {
      inline_entries_[i].reset();
    }
    inline_count_         = 0;
    mru_stream_id_        = 0;
    mru_entry_            = nullptr;
    small_explicit_count_ = 0;
    small_ptds_count_     = 0;
  }

  void log_summary_trace()
  {
#if (RMM_LOG_ACTIVE_LEVEL <= RMM_LOG_LEVEL_TRACE)
    std::size_t num_free_lists{0};
    std::size_t num_blocks{0};
    std::size_t max_block{0};
    std::size_t free_mem{0};
    auto accumulate =
      [this, &num_free_lists, &num_blocks, &max_block, &free_mem](stream_entry const& entry) {
        if (entry.event == nullptr && entry.blocks.is_empty()) { return; }
        ++num_free_lists;
        num_blocks += entry.blocks.size();
        auto const summary = this->underlying().free_list_summary(entry.blocks);
        max_block          = std::max(summary.first, max_block);
        free_mem += summary.second;
      };
    accumulate(legacy_entry_);
    for (auto const* entry : all_other_entries_) {
      accumulate(*entry);
    }
    RMM_LOG_TRACE("[Summary][Free lists: %zu][Blocks: %zu][Max Block: %zu][Total Free: %zu]",
                  num_free_lists,
                  num_blocks,
                  max_block,
                  free_mem);
#endif
  }

  // Dedicated inline slot for the legacy default stream (and null stream in non-PTDS mode)
  stream_entry legacy_entry_{};

  // 1-entry MRU cache for repeated explicit-stream lookups
  stream_id_type mru_stream_id_{0};
  stream_entry* mru_entry_{nullptr};

  // Pointer-stable storage for explicit and PTDS stream entries
  std::array<std::optional<stream_entry>, inline_entry_capacity> inline_entries_{};
  std::size_t inline_count_{0};
  std::deque<stream_entry> overflow_entries_{};

  // Compact linear lookup tables with lazy unordered_map overflow beyond linear_index_capacity
  std::array<explicit_key, linear_index_capacity> small_explicit_keys_{};
  std::size_t small_explicit_count_{0};
  std::array<ptds_key, linear_index_capacity> small_ptds_keys_{};
  std::size_t small_ptds_count_{0};
  std::vector<stream_entry*> all_other_entries_;
  std::unordered_map<stream_id_type, stream_entry*> explicit_index_;
  std::unordered_map<cudaEvent_t, stream_entry*> ptds_index_;

  std::mutex mtx_;  // mutex for thread-safe access

  rmm::cuda_device_id device_id_{rmm::get_current_cuda_device()};
  std::uint64_t pool_id_{next_stream_ordered_pool_id.fetch_add(1, std::memory_order_relaxed)};
};  // namespace detail

}  // namespace mr::detail
RMM_NAMESPACE_END
