/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <rmm/detail/error.hpp>
#include <rmm/detail/export.hpp>
#include <rmm/mr/detail/free_list.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#ifdef RMM_DEBUG_PRINT
#include <iostream>
#endif
#include <iterator>
#include <vector>

RMM_NAMESPACE_BEGIN
namespace mr::detail {

/**
 * @brief A simple block structure specifying the size and location of a block
 *        of memory, with a flag indicating whether it is the head of a block
 *        of memory allocated from the heap (or upstream allocator).
 */
struct block : public block_base {
  block() = default;
  block(char* ptr, std::size_t size, bool is_head)
    : block_base{ptr}, size_bytes{size}, head{is_head}
  {
  }

  /**
   * @brief Returns the pointer to the memory represented by this block.
   *
   * @return the pointer to the memory represented by this block.
   */
  [[nodiscard]] inline char* pointer() const { return static_cast<char*>(ptr); }

  /**
   * @brief Returns the size of the memory represented by this block.
   *
   * @return the size in bytes of the memory represented by this block.
   */
  [[nodiscard]] inline std::size_t size() const { return size_bytes; }

  /**
   * @brief Returns whether this block is the start of an allocation from an upstream allocator.
   *
   * A block `b` may not be coalesced with a preceding contiguous block `a` if `b.is_head == true`.
   *
   * @return true if this block is the start of an allocation from an upstream allocator.
   */
  [[nodiscard]] inline bool is_head() const { return head; }

  /**
   * @brief Comparison operator to enable comparing blocks and storing in ordered containers.
   *
   * Orders by ptr address.

   * @param rhs
   * @return true if this block's ptr is < than `rhs` block pointer.
   * @return false if this block's ptr is >= than `rhs` block pointer.
   */
  inline bool operator<(block const& rhs) const noexcept { return pointer() < rhs.pointer(); };

  /**
   * @brief Coalesce two contiguous blocks into one.
   *
   * `this` must immediately precede `b` and both `this` and `b` must be from the same upstream
   * allocation. That is, `this->is_contiguous_before(b)`. Otherwise behavior is undefined.
   *
   * @param blk block to merge
   * @return The merged block
   */
  [[nodiscard]] inline block merge(block const& blk) const noexcept
  {
    assert(is_contiguous_before(blk));
    return {pointer(), size() + blk.size(), is_head()};
  }

  /**
   * @brief Verifies whether this block can be merged to the beginning of block b.
   *
   * @param blk The block to check for contiguity.
   * @return Returns true if this blocks's `ptr` + `size` == `b.ptr`, and `not b.is_head`,
             false otherwise.
   */
  [[nodiscard]] inline bool is_contiguous_before(block const& blk) const noexcept
  {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    return (pointer() + size() == blk.ptr) and not(blk.is_head());
  }

  /**
   * @brief Is this block large enough to fit `sz` bytes?
   *
   * @param bytes The size in bytes to check for fit.
   * @return true if this block is at least `bytes` bytes
   */
  [[nodiscard]] inline bool fits(std::size_t bytes) const noexcept { return size() >= bytes; }

  /**
   * @brief Is this block a better fit for `sz` bytes than block `b`?
   *
   * @param bytes The size in bytes to check for best fit.
   * @param blk The other block to check for fit.
   * @return true If this block is a tighter fit for `bytes` bytes than block `blk`.
   * @return false If this block does not fit `bytes` bytes or `blk` is a tighter fit.
   */
  [[nodiscard]] inline bool is_better_fit(std::size_t bytes, block const& blk) const noexcept
  {
    return fits(bytes) && (size() < blk.size() || blk.size() < bytes);
  }

#ifdef RMM_DEBUG_PRINT
  /**
   * @brief Print this block. For debugging.
   */
  inline void print() const { std::cout << pointer() << " " << size() << " B" << std::endl; }
#endif

 private:
  std::size_t size_bytes{};  ///< Size in bytes
  bool head{};               ///< Indicates whether ptr was allocated from the heap
};

#ifdef RMM_DEBUG_PRINT
/// Print block on an ostream
inline std::ostream& operator<<(std::ostream& out, const block& blk)
{
  out << blk.pointer() << " " << blk.size() << " B" << std::endl;
  return out;
}
#endif

/**
 * @brief Comparator for block types based on pointer address.
 *
 * This comparator allows searching associative containers of blocks by pointer rather than
 * having to search by the contained type. Saves potentially error-prone temporary construction of
 * a block when you just want to search by pointer.
 */
template <typename block_type>
struct compare_blocks {
  // is_transparent (C++14 feature) allows search key type for set<block_type>::find()
  using is_transparent = void;

  bool operator()(block_type const& lhs, block_type const& rhs) const { return lhs < rhs; }
  bool operator()(char const* ptr, block_type const& rhs) const { return ptr < rhs.pointer(); }
  bool operator()(block_type const& lhs, char const* ptr) const { return lhs.pointer() < ptr; };
};

/**
 * @brief A pointer-sorted list of free memory blocks that coalesces contiguous blocks on insertion.
 */
struct coalescing_free_list {
  using block_type     = block;
  using list_type      = std::vector<block_type>;
  using size_type      = typename list_type::size_type;
  using iterator       = typename list_type::iterator;
  using const_iterator = typename list_type::const_iterator;

  coalescing_free_list()  = default;
  ~coalescing_free_list() = default;

  coalescing_free_list(coalescing_free_list const&)            = delete;
  coalescing_free_list& operator=(coalescing_free_list const&) = delete;
  coalescing_free_list(coalescing_free_list&&)                 = delete;
  coalescing_free_list& operator=(coalescing_free_list&&)      = delete;

  /// beginning of the free list
  [[nodiscard]] iterator begin() noexcept { return blocks_.begin(); }
  /// beginning of the free list
  [[nodiscard]] const_iterator begin() const noexcept { return blocks_.begin(); }
  /// beginning of the free list
  [[nodiscard]] const_iterator cbegin() const noexcept { return blocks_.cbegin(); }

  /// end of the free list
  [[nodiscard]] iterator end() noexcept { return blocks_.end(); }
  /// end of the free list
  [[nodiscard]] const_iterator end() const noexcept { return blocks_.end(); }
  /// end of the free list
  [[nodiscard]] const_iterator cend() const noexcept { return blocks_.cend(); }

  /**
   * @brief The size of the free list in blocks.
   *
   * @return size_type The number of blocks in the free list.
   */
  [[nodiscard]] size_type size() const noexcept { return blocks_.size(); }

  /**
   * @brief Checks whether the free list is empty.
   *
   * @return true If there are no blocks in the free list.
   * @return false If there are blocks in the free list.
   */
  [[nodiscard]] bool is_empty() const noexcept { return blocks_.empty(); }

  /**
   * @brief Removes the block indicated by `iter` from the free list.
   *
   * @param iter An iterator referring to the block to erase.
   * @return Iterator following the last removed element.
   */
  iterator erase(const_iterator iter) { return blocks_.erase(iter); }

  /**
   * @brief Erase all blocks from the free list.
   */
  void clear() noexcept
  {
    blocks_.clear();
    invalidate_failed_lookup_cache();
  }

  /**
   * @brief Inserts a block into the free list in ascending pointer order, coalescing it with the
   *        preceding and following blocks if either is contiguous.
   *
   * @param block The block to insert.
   */
  void insert(block_type const& block)
  {
    invalidate_failed_lookup_cache();

    if (blocks_.empty()) {
      blocks_.push_back(block);
      return;
    }

    if (blocks_.back() < block) {
      if (blocks_.back().is_contiguous_before(block)) {
        blocks_.back() = blocks_.back().merge(block);
      } else {
        blocks_.push_back(block);
      }
      return;
    }

    auto const next = std::lower_bound(blocks_.begin(), blocks_.end(), block);
    bool const merge_prev =
      (next != blocks_.begin()) && std::prev(next)->is_contiguous_before(block);
    bool const merge_next = (next != blocks_.end()) && block.is_contiguous_before(*next);

    if (merge_prev && merge_next) {
      auto const previous = std::prev(next);
      *previous           = previous->merge(block).merge(*next);
      blocks_.erase(next);
    } else if (merge_prev) {
      auto const previous = std::prev(next);
      *previous           = previous->merge(block);
    } else if (merge_next) {
      *next = block.merge(*next);
    } else {
      blocks_.insert(next, block);  // cannot be coalesced, just insert
    }
  }

  /**
   * @brief Moves blocks from `other` into this free list in ascending pointer order,
   *        coalescing contiguous blocks in a single linear merge.
   *
   * @param other Free list of blocks to insert.
   */
  void insert(coalescing_free_list&& other)
  {
    if (this == &other || other.blocks_.empty()) { return; }

    invalidate_failed_lookup_cache();

    if (blocks_.empty()) {
      blocks_.swap(other.blocks_);
      other.clear();
      return;
    }

    list_type merged;
    merged.reserve(blocks_.size() + other.blocks_.size());

    auto append_coalesced = [&merged](block_type const& blk) {
      if (!merged.empty() && merged.back().is_contiguous_before(blk)) {
        merged.back() = merged.back().merge(blk);
      } else {
        merged.push_back(blk);
      }
    };

    auto lhs = blocks_.cbegin();
    auto rhs = other.blocks_.cbegin();
    while (lhs != blocks_.cend() && rhs != other.blocks_.cend()) {
      if (*lhs < *rhs) {
        append_coalesced(*lhs++);
      } else {
        append_coalesced(*rhs++);
      }
    }
    while (lhs != blocks_.cend()) {
      append_coalesced(*lhs++);
    }
    while (rhs != other.blocks_.cend()) {
      append_coalesced(*rhs++);
    }

    blocks_.swap(merged);
    other.clear();
  }

  /**
   * @brief Finds the smallest block in the free list large enough to fit `size` bytes.
   *
   * This is a "best fit" search, breaking ties by lowest address.
   *
   * @param size The size in bytes of the desired block.
   * @return Iterator to the best-fit block, or `end()` if no block fits.
   */
  [[nodiscard]] iterator find_best_fit(std::size_t size) noexcept
  {
    if (blocks_.empty() || (has_failed_lookup_ && size >= smallest_known_failed_request_)) {
      return blocks_.end();
    }

    auto best = blocks_.begin();
    if (best->size() == size) { return best; }

    for (auto iter = std::next(best); iter != blocks_.end(); ++iter) {
      if (iter->is_better_fit(size, *best)) {
        best = iter;
        if (best->size() == size) { return best; }
      }
    }

    if (best->fits(size)) { return best; }

    if (!has_failed_lookup_ || size < smallest_known_failed_request_) {
      has_failed_lookup_             = true;
      smallest_known_failed_request_ = size;
    }
    return blocks_.end();
  }

  /**
   * @brief Updates a matched block in-place with its split remainder, or erases it if consumed
   *        whole.
   *
   * Splitting `[ptr, ptr + S)` into `[ptr, ptr + size)` and `[ptr + size, ptr + S)` preserves
   * sorted pointer order and cannot coalesce with neighbors.
   *
   * @param iter Valid iterator referring to the matched block.
   * @param remainder Unallocated tail of `*iter`, or an invalid block if consumed whole.
   */
  void replace_or_erase(iterator iter, block_type const& remainder)
  {
    if (remainder.is_valid()) {
      *iter = remainder;
    } else {
      blocks_.erase(iter);
    }
  }

  /**
   * @brief Finds the smallest block in the free list large enough to fit `size` bytes.
   *
   * This is a "best fit" search.
   *
   * @param size The size in bytes of the desired block.
   * @return A block large enough to store `size` bytes, or an invalid block if none fits.
   */
  block_type get_block(std::size_t size)
  {
    auto const iter = find_best_fit(size);
    if (iter != blocks_.end()) {
      block_type const found = *iter;
      blocks_.erase(iter);
      return found;
    }

    return block_type{};  // not found
  }

#ifdef RMM_DEBUG_PRINT
  /**
   * @brief Print all blocks in the free list.
   */
  void print() const
  {
    std::cout << size() << '\n';
    std::for_each(cbegin(), cend(), [](auto const iter) { iter.print(); });
  }
#endif

 private:
  void invalidate_failed_lookup_cache() noexcept { has_failed_lookup_ = false; }

  list_type blocks_;
  bool has_failed_lookup_{false};
  std::size_t smallest_known_failed_request_{0};
};  // coalescing_free_list

}  // namespace mr::detail
RMM_NAMESPACE_END
