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

#include "refpool.h"

#include <stdlib.h>


reference_frame_pool::reference_frame_pool()
{
  m_entries.resize(m_capacity);
}


void reference_frame_pool::reset()
{
  for (size_t i=0;i<m_entries.size();i++) {
    m_entries[i] = ref_frame_entry();
  }

  m_size = 0;
  m_eviction_count = 0;
  m_rejected_count = 0;
}


void reference_frame_pool::set_capacity(int n)
{
  if (n < 1) n = 1;
  if (n > REFPOOL_MAX_CAPACITY) n = REFPOOL_MAX_CAPACITY;

  m_capacity = n;

  if ((int)m_entries.size() < n) {
    m_entries.resize(n);
  }
}


int reference_frame_pool::find_frame(int32_t frame_id) const
{
  if (frame_id < 0) {
    return -1;
  }

  for (int i=0;i<m_capacity;i++) {
    if (m_entries[i].state == REF_FRAME_ACTIVE &&
        m_entries[i].frame_id == frame_id) {
      return i;
    }
  }

  return -1;
}


const ref_frame_entry* reference_frame_pool::get_entry(int32_t frame_id) const
{
  int slot = find_frame(frame_id);
  if (slot < 0) {
    return nullptr;
  }

  return &m_entries[slot];
}


const ref_frame_entry* reference_frame_pool::entry_at(int slot) const
{
  if (slot < 0 || slot >= m_capacity) {
    return nullptr;
  }

  return &m_entries[slot];
}


bool reference_frame_pool::is_protected(int slot, int32_t current_poc) const
{
  if (slot < 0 || slot >= m_capacity) {
    return false;
  }

  const ref_frame_entry& e = m_entries[slot];

  if (e.state != REF_FRAME_ACTIVE) {
    return false;
  }

  // still referenced by other frames -> must not be evicted
  if (e.ref_count > 0) {
    return true;
  }

  // within the maximum reference distance -> likely to be referenced soon
  if (abs(e.poc - current_poc) <= m_max_reference_distance) {
    return true;
  }

  return false;
}


int reference_frame_pool::find_referrer(const ref_frame_entry& e, int32_t referrer_id) const
{
  for (uint32_t i=0;i<e.n_referrers;i++) {
    if (e.referenced_by[i] == referrer_id) {
      return (int)i;
    }
  }

  return -1;
}


int reference_frame_pool::evict_farthest_unprotected(int32_t current_poc)
{
  int best_slot = -1;
  int best_distance = -1;

  for (int i=0;i<m_capacity;i++) {
    if (m_entries[i].state != REF_FRAME_ACTIVE) {
      continue;
    }

    if (is_protected(i, current_poc)) {
      continue;
    }

    int distance = abs(m_entries[i].poc - current_poc);
    if (distance > best_distance) {
      best_distance = distance;
      best_slot = i;
    }
  }

  if (best_slot >= 0) {
    drop_outgoing_references(m_entries[best_slot].frame_id);
    m_entries[best_slot].state = REF_FRAME_EVICTED;
    m_entries[best_slot].ref_count = 0;
    m_entries[best_slot].n_referrers = 0;
    m_entries[best_slot].referrers_overflow = false;
    m_size--;
    m_eviction_count++;
  }

  return best_slot;
}


void reference_frame_pool::enforce_capacity(int32_t current_poc)
{
  while (m_size > m_capacity) {
    if (evict_farthest_unprotected(current_poc) < 0) {
      // All remaining frames are protected (still referenced or within the
      // maximum reference distance). Protection takes precedence over the
      // capacity limit; the pool temporarily exceeds its nominal capacity.
      break;
    }
  }
}


void reference_frame_pool::drop_outgoing_references(int32_t frame_id)
{
  for (int i=0;i<m_capacity;i++) {
    if (m_entries[i].state != REF_FRAME_ACTIVE) {
      continue;
    }

    int idx = find_referrer(m_entries[i], frame_id);
    if (idx >= 0) {
      m_entries[i].referenced_by[idx] = m_entries[i].referenced_by[m_entries[i].n_referrers-1];
      m_entries[i].n_referrers--;
      if (m_entries[i].ref_count > 0) {
        m_entries[i].ref_count--;
      }
    }
  }
}


de265_error reference_frame_pool::remove_frame(int32_t frame_id)
{
  int slot = find_frame(frame_id);
  if (slot < 0) {
    m_rejected_count++;
    return DE265_ERROR_INVALID_ARGUMENT;
  }

  drop_outgoing_references(frame_id);

  m_entries[slot].state = REF_FRAME_EVICTED;
  m_entries[slot].ref_count = 0;
  m_entries[slot].n_referrers = 0;
  m_entries[slot].referrers_overflow = false;
  m_size--;

  return DE265_OK;
}


int reference_frame_pool::add_frame(int32_t frame_id, int32_t poc)
{
  if (frame_id < 0) {
    m_rejected_count++;
    return -(DE265_ERROR_INVALID_ARGUMENT);
  }

  // frame already in the pool -> adding it twice is a no-op
  int slot = find_frame(frame_id);
  if (slot >= 0) {
    m_entries[slot].poc = poc;
    return slot;
  }

  // --- find a free slot ---

  int free_slot = -1;
  for (int i=0;i<m_capacity;i++) {
    if (m_entries[i].state != REF_FRAME_ACTIVE) {
      free_slot = i;
      break;
    }
  }

  // --- no free slot: evict the farthest unprotected frame ---

  if (free_slot < 0) {
    free_slot = evict_farthest_unprotected(poc);
  }

  // --- pool exhausted: every frame is still protected ---

  if (free_slot < 0) {
    m_rejected_count++;
    return -(DE265_ERROR_IMAGE_BUFFER_FULL);
  }

  ref_frame_entry& e = m_entries[free_slot];
  e.frame_id = frame_id;
  e.poc = poc;
  e.ref_count = 0;
  e.n_referrers = 0;
  e.referrers_overflow = false;
  e.state = REF_FRAME_ACTIVE;

  m_size++;

  return free_slot;
}


de265_error reference_frame_pool::add_reference(int32_t referrer_id, int32_t frame_id)
{
  if (referrer_id < 0 || frame_id < 0) {
    m_rejected_count++;
    return DE265_ERROR_INVALID_ARGUMENT;
  }

  int slot = find_frame(frame_id);
  if (slot < 0 || find_frame(referrer_id) < 0) {
    // out-of-bounds: referencing a frame that is not in the pool
    m_rejected_count++;
    return DE265_ERROR_INVALID_ARGUMENT;
  }

  ref_frame_entry& e = m_entries[slot];

  // duplicate reference from the same referrer -> do not count twice
  if (find_referrer(e, referrer_id) >= 0) {
    return DE265_OK;
  }

  if (e.n_referrers < REFPOOL_MAX_REFERRERS) {
    e.referenced_by[e.n_referrers++] = referrer_id;
  }
  else {
    // referrer set is full: keep the count correct, drop the ID
    e.referrers_overflow = true;
  }

  e.ref_count++;

  return DE265_OK;
}


de265_error reference_frame_pool::remove_reference(int32_t referrer_id, int32_t frame_id)
{
  if (referrer_id < 0 || frame_id < 0) {
    m_rejected_count++;
    return DE265_ERROR_INVALID_ARGUMENT;
  }

  int slot = find_frame(frame_id);
  if (slot < 0) {
    m_rejected_count++;
    return DE265_ERROR_INVALID_ARGUMENT;
  }

  ref_frame_entry& e = m_entries[slot];

  int idx = find_referrer(e, referrer_id);
  if (idx >= 0) {
    // remove from the referenced-by set (swap with last element)
    e.referenced_by[idx] = e.referenced_by[e.n_referrers-1];
    e.n_referrers--;
    if (e.ref_count > 0) {
      e.ref_count--;
    }
  }
  else if (e.referrers_overflow && e.ref_count > 0) {
    // referrer ID was not stored anymore, only counted
    e.ref_count--;
  }
  else {
    // reference does not exist
    m_rejected_count++;
    return DE265_ERROR_INVALID_ARGUMENT;
  }

  // Note: a frame with ref_count==0 intentionally stays on the list
  // (state remains REF_FRAME_ACTIVE) until capacity management evicts it.

  return DE265_OK;
}


de265_error reference_frame_pool::update_after_frame_decode(int32_t frame_id, int32_t poc)
{
  int slot = add_frame(frame_id, poc);
  if (slot < 0) {
    // pool exhausted and every frame is protected
    return (de265_error)(-slot);
  }

  enforce_capacity(poc);

  return DE265_OK;
}
