/*
 * H.265 video codec.
 *
 * This file is part of libde265.
 *
 * libde265 is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as
 * published by the Free Software Foundation, either version 3 of
 * the License, or (at your option) any later version.
 *
 * libde265 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with libde265.  If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef DE265_REFPOOL_H
#define DE265_REFPOOL_H

#include "libde265/de265.h"

#include <stdint.h>
#include <vector>

// Maximum number of referrer frame IDs stored per pool entry. If more frames
// reference the same frame, the reference count stays correct, but the
// referrer IDs are no longer stored (referrers_overflow flag is set).
#define REFPOOL_MAX_REFERRERS 64

#define REFPOOL_DEFAULT_CAPACITY 32
#define REFPOOL_MAX_CAPACITY 256

// Default maximum POC distance up to which a frame is protected from eviction
// even when its reference count is zero.
#define REFPOOL_DEFAULT_MAX_REFERENCE_DISTANCE 16


enum ref_frame_state {
  REF_FRAME_FREE = 0,  // slot is not occupied
  REF_FRAME_ACTIVE,    // frame is on the reference list (ref_count may be 0)
  REF_FRAME_EVICTED    // frame was removed from the pool by capacity management
};


/* One row of the reference-frame table:
 * frame - reference count - referenced-by set - state.
 */
struct ref_frame_entry {
  int32_t frame_id = -1;       // decoder picture ID of the frame
  int32_t poc = 0;             // picture order count
  uint32_t ref_count = 0;      // number of frames currently referencing this frame
  uint32_t n_referrers = 0;    // number of valid entries in referenced_by[]
  bool referrers_overflow = false; // more referrers than REFPOOL_MAX_REFERRERS
  int32_t referenced_by[REFPOOL_MAX_REFERRERS]; // set of referrer frame IDs
  ref_frame_state state = REF_FRAME_FREE;
};


/* Reference-frame pool with capacity management and eviction protection.
 *
 * The pool tracks, for every reference frame, how many other frames still
 * reference it (ref_count) and which frames these are (referenced_by set).
 * A frame is protected from eviction while
 *   - it is still referenced (ref_count > 0), or
 *   - its POC distance to the current frame is within max_reference_distance.
 *
 * All lookups are bounds-checked; invalid frame IDs or slot indices are
 * reported as errors instead of accessing out-of-range memory.
 *
 * update_after_frame_decode() is O(capacity) with small constants and no
 * heap allocation, so it stays far below 0.5 ms per call at 120 fps.
 */
class reference_frame_pool {
public:
  reference_frame_pool();

  void reset();

  void set_capacity(int n); // maximum number of frames held in the pool
  int  get_capacity() const { return m_capacity; }

  void set_max_reference_distance(int d) { m_max_reference_distance = d; }
  int  get_max_reference_distance() const { return m_max_reference_distance; }

  /* Number of frames currently on the reference list (state==ACTIVE). */
  int size() const { return m_size; }

  /* Add a frame to the pool and return its slot index.
     Adding the same frame twice is a no-op and returns the existing slot.
     If the pool is full, the unprotected frame with the largest POC distance
     to 'poc' is evicted to make room. If no frame can be evicted (pool
     exhausted), the negative error code -(DE265_ERROR_IMAGE_BUFFER_FULL)
     is returned. */
  int add_frame(int32_t frame_id, int32_t poc);

  /* Record that frame 'referrer_id' references frame 'frame_id'.
     Recording the same reference twice is a no-op (no double counting).
     Unknown frame IDs are rejected with DE265_ERROR_INVALID_ARGUMENT. */
  de265_error add_reference(int32_t referrer_id, int32_t frame_id);

  /* Remove a previously recorded reference. A frame whose reference count
     drops to zero stays on the list (state remains REF_FRAME_ACTIVE) until
     capacity management evicts it. */
  de265_error remove_reference(int32_t referrer_id, int32_t frame_id);

  /* Remove a frame from the pool (e.g. when the stream marks it 'unused for
     reference'). Its outgoing references are dropped from the referenced-by
     sets of the remaining frames. */
  de265_error remove_frame(int32_t frame_id);

  /* Called once after each frame has been completely decoded. Registers the
     frame if it is new and enforces the pool capacity by evicting
     unprotected frames. */
  de265_error update_after_frame_decode(int32_t frame_id, int32_t poc);

  /* A frame is protected from eviction while it is still referenced or
     within the maximum reference distance of the current picture. */
  bool is_protected(int slot, int32_t current_poc) const;

  /* Bounds-checked accessors. Return nullptr / -1 for invalid input. */
  const ref_frame_entry* get_entry(int32_t frame_id) const;
  const ref_frame_entry* entry_at(int slot) const;
  int find_frame(int32_t frame_id) const;

  // --- statistics (mainly for testing) ---

  int eviction_count() const { return m_eviction_count; }
  int rejected_count() const { return m_rejected_count; }

private:
  /* Evict the unprotected frame with the largest POC distance to
     'current_poc'. Returns the freed slot or -1 if all frames are protected. */
  int evict_farthest_unprotected(int32_t current_poc);

  /* Enforce the capacity limit by evicting unprotected frames. Frames that
     are still protected are never evicted, even if the pool temporarily
     exceeds its capacity. */
  void enforce_capacity(int32_t current_poc);

  /* Drop all outgoing references of 'frame_id', i.e. remove it from the
     referenced-by sets of all remaining frames. */
  void drop_outgoing_references(int32_t frame_id);

  int find_referrer(const ref_frame_entry& e, int32_t referrer_id) const;

  std::vector<ref_frame_entry> m_entries;
  int m_capacity = REFPOOL_DEFAULT_CAPACITY;
  int m_max_reference_distance = REFPOOL_DEFAULT_MAX_REFERENCE_DISTANCE;
  int m_size = 0; // number of ACTIVE entries
  int m_eviction_count = 0;
  int m_rejected_count = 0;
};

#endif
