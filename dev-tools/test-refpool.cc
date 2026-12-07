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

#include "tests.h"
#include "libde265/refpool.h"
#include <stdio.h>
#include <chrono>


#define CHECK(cond) do {                                            \
    if (!(cond)) {                                                  \
      printf("FAILED: %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      return false;                                                 \
    }                                                               \
  } while (0)


// Edge case 1: reference count drops to 0, but the frame stays on the list.
class TestRefPool_ZeroRefCountStaysOnList : public Test
{
public:
  const char* getName() const { return "refpool-zero-refcount"; }
  const char* getDescription() const {
    return "frame with reference count 0 remains on the reference list";
  }
  bool work(bool quiet) {
    reference_frame_pool pool;
    pool.set_capacity(8);
    pool.set_max_reference_distance(4);

    CHECK(pool.add_frame(1, 10) >= 0);
    CHECK(pool.add_frame(2, 11) >= 0);

    CHECK(pool.add_reference(2, 1) == DE265_OK);
    const ref_frame_entry* e = pool.get_entry(1);
    CHECK(e != nullptr);
    CHECK(e->ref_count == 1);
    CHECK(e->n_referrers == 1);
    CHECK(e->referenced_by[0] == 2);

    CHECK(pool.remove_reference(2, 1) == DE265_OK);

    // ref_count is 0 now, but the frame must still be on the list
    e = pool.get_entry(1);
    CHECK(e != nullptr);
    CHECK(e->ref_count == 0);
    CHECK(e->n_referrers == 0);
    CHECK(e->state == REF_FRAME_ACTIVE);
    CHECK(pool.size() == 2);

    // ... and it must still be protected while within the max reference distance
    CHECK(pool.is_protected(pool.find_frame(1), 12));

    // removing the same reference twice must be detected as an error
    CHECK(pool.remove_reference(2, 1) == DE265_ERROR_INVALID_ARGUMENT);

    return true;
  }
} test_refpool_zero_refcount;


// Edge case 2: more frames than the maximum number of reference frames.
class TestRefPool_ExceedsMaxRefFrames : public Test
{
public:
  const char* getName() const { return "refpool-exceeds-max-frames"; }
  const char* getDescription() const {
    return "exceeding the maximum number of reference frames evicts only unprotected frames";
  }
  bool work(bool quiet) {
    reference_frame_pool pool;
    pool.set_capacity(4);
    pool.set_max_reference_distance(2);

    // fill the pool
    for (int i=0;i<4;i++) {
      CHECK(pool.add_frame(i+1, 100+i) >= 0);
    }
    CHECK(pool.size() == 4);

    // frame 1 is referenced -> protected; frame 4 is the most recent one
    CHECK(pool.add_reference(4, 1) == DE265_OK);

    // adding a 5th frame: pool is full. Frame 1 is protected by its
    // reference count, frames 3/4 are protected by the reference distance,
    // so frame 2 (farthest unprotected) must be evicted.
    CHECK(pool.add_frame(5, 104) >= 0);
    CHECK(pool.size() == 4);
    CHECK(pool.get_entry(2) == nullptr);          // evicted
    CHECK(pool.get_entry(1) != nullptr);          // protected by ref_count
    CHECK(pool.get_entry(5) != nullptr);          // newly added
    CHECK(pool.eviction_count() == 1);

    // move the current POC far ahead so that distance protection expires,
    // then verify that capacity enforcement evicts down to the limit
    CHECK(pool.update_after_frame_decode(6, 200) == DE265_OK);
    CHECK(pool.size() <= 4);
    CHECK(pool.get_entry(1) != nullptr); // still referenced -> never evicted

    return true;
  }
} test_refpool_exceeds_max;


// Edge case 3: the same frame is added (or referenced) twice.
class TestRefPool_DuplicateAdd : public Test
{
public:
  const char* getName() const { return "refpool-duplicate-add"; }
  const char* getDescription() const {
    return "adding a frame or a reference twice is detected and counted once";
  }
  bool work(bool quiet) {
    reference_frame_pool pool;
    pool.set_capacity(8);

    int slot1 = pool.add_frame(7, 50);
    int slot2 = pool.add_frame(7, 50); // duplicate
    CHECK(slot1 >= 0);
    CHECK(slot1 == slot2);             // same slot, no new entry
    CHECK(pool.size() == 1);

    CHECK(pool.add_frame(8, 51) >= 0);

    // duplicate reference from the same referrer must not be counted twice
    CHECK(pool.add_reference(8, 7) == DE265_OK);
    CHECK(pool.add_reference(8, 7) == DE265_OK);
    const ref_frame_entry* e = pool.get_entry(7);
    CHECK(e != nullptr);
    CHECK(e->ref_count == 1);
    CHECK(e->n_referrers == 1);

    // update_after_frame_decode on an already known frame is also idempotent
    CHECK(pool.update_after_frame_decode(7, 50) == DE265_OK);
    CHECK(pool.size() == 2);

    return true;
  }
} test_refpool_duplicate_add;


// Edge case 4: pool exhausted (every frame is protected).
class TestRefPool_PoolExhausted : public Test
{
public:
  const char* getName() const { return "refpool-pool-exhausted"; }
  const char* getDescription() const {
    return "pool exhaustion is reported when all frames are protected";
  }
  bool work(bool quiet) {
    reference_frame_pool pool;
    pool.set_capacity(2);
    pool.set_max_reference_distance(100); // everything is distance-protected

    CHECK(pool.add_frame(1, 0) >= 0);
    CHECK(pool.add_frame(2, 1) >= 0);

    // all frames protected by distance -> no slot can be freed
    CHECK(pool.add_frame(3, 2) == -DE265_ERROR_IMAGE_BUFFER_FULL);
    CHECK(pool.size() == 2);
    CHECK(pool.rejected_count() == 1);

    // same via update_after_frame_decode
    CHECK(pool.update_after_frame_decode(3, 2) == DE265_ERROR_IMAGE_BUFFER_FULL);

    // also exhausted when all frames are reference-protected
    reference_frame_pool pool2;
    pool2.set_capacity(2);
    pool2.set_max_reference_distance(0);
    CHECK(pool2.add_frame(1, 0) >= 0);
    CHECK(pool2.add_frame(2, 1) >= 0);
    CHECK(pool2.add_reference(2, 1) == DE265_OK);
    CHECK(pool2.add_reference(1, 2) == DE265_OK);
    CHECK(pool2.add_frame(3, 2) == -DE265_ERROR_IMAGE_BUFFER_FULL);

    // out-of-bounds access attempts must be caught
    CHECK(pool2.get_entry(999) == nullptr);
    CHECK(pool2.entry_at(-1) == nullptr);
    CHECK(pool2.entry_at(2) == nullptr);
    CHECK(pool2.add_reference(999, 1) == DE265_ERROR_INVALID_ARGUMENT);
    CHECK(pool2.add_reference(1, 999) == DE265_ERROR_INVALID_ARGUMENT);
    CHECK(pool2.add_reference(-1, 1) == DE265_ERROR_INVALID_ARGUMENT);
    CHECK(pool2.add_frame(-5, 0) == -DE265_ERROR_INVALID_ARGUMENT);

    return true;
  }
} test_refpool_pool_exhausted;


// Reference removal when a frame leaves the pool (table consistency).
class TestRefPool_RemoveFrameDropsReferences : public Test
{
public:
  const char* getName() const { return "refpool-remove-frame"; }
  const char* getDescription() const {
    return "removing a frame drops its outgoing references from the table";
  }
  bool work(bool quiet) {
    reference_frame_pool pool;
    pool.set_capacity(8);
    pool.set_max_reference_distance(0);

    CHECK(pool.add_frame(1, 0) >= 0);
    CHECK(pool.add_frame(2, 1) >= 0);
    CHECK(pool.add_reference(2, 1) == DE265_OK); // frame 2 references frame 1
    CHECK(pool.get_entry(1)->ref_count == 1);

    // removing frame 2 must release its reference to frame 1
    CHECK(pool.remove_frame(2) == DE265_OK);
    CHECK(pool.get_entry(2) == nullptr);
    CHECK(pool.get_entry(1)->ref_count == 0);
    CHECK(pool.size() == 1);

    // removing an unknown frame is an error
    CHECK(pool.remove_frame(2) == DE265_ERROR_INVALID_ARGUMENT);

    return true;
  }
} test_refpool_remove_frame;


// Performance gate: reference updates at 120 fps must stay below 0.5 ms.
class TestRefPool_UpdatePerformance : public Test
{
public:
  const char* getName() const { return "refpool-update-perf"; }
  const char* getDescription() const {
    return "reference update after each frame must take less than 0.5 ms at 120 fps";
  }
  bool work(bool quiet) {
    reference_frame_pool pool;
    pool.set_capacity(REFPOOL_MAX_CAPACITY); // worst case: largest table
    pool.set_max_reference_distance(16);

    const int nFrames = 120 * 10; // simulate 10 seconds at 120 fps

    // pre-fill the pool so that every update runs capacity enforcement
    for (int i=0;i<REFPOOL_MAX_CAPACITY;i++) {
      CHECK(pool.add_frame(i+1, i) >= 0);
    }

    auto t0 = std::chrono::steady_clock::now();

    for (int i=0;i<nFrames;i++) {
      int frame_id = REFPOOL_MAX_CAPACITY + 1 + i;
      // a few reference updates as they occur during slice processing
      pool.add_reference(frame_id > 1 ? frame_id-1 : 1, 1);
      pool.update_after_frame_decode(frame_id, REFPOOL_MAX_CAPACITY + i);
    }

    auto t1 = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double,std::milli>(t1-t0).count();
    double per_frame_ms = total_ms / nFrames;

    if (!quiet) {
      printf("  %d reference updates at 120 fps: %.3f ms total, %.6f ms/frame\n",
             nFrames, total_ms, per_frame_ms);
    }

    CHECK(per_frame_ms < 0.5);

    return true;
  }
} test_refpool_update_perf;
