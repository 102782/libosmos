/* shared KV-pool admission, Tier 1 idle eviction, Tier 2 prefill pacing, and Tier 3 lossless preemption (multi.h) */
#include "multi.h"
#include "osmos/mem/kv_pool.h"

uint32_t multi_kv_page_tokens(const Multi *m)
{
  return m->kv_page_tokens ? m->kv_page_tokens : KV_PAGE_TOKENS;
}

/* fast O(lanes) free page count using cached immutable kv_pages and sum of oseq_pages() (zero osmos_stats per round) */
uint32_t multi_kv_free(const Multi *m, uint32_t *total_out)
{
  if (total_out)
    *total_out = m->kv_pages;
  if (!m->kv_pages)
    return 0;
  uint32_t used = 0;
  for (int i = 0; i < m->n; i++)
    used += oseq_pages(m->lane[i].c.s);
  return m->kv_pages > used ? m->kv_pages - used : 0;
}

uint32_t multi_count_state(const Multi *m, LaneState st)
{
  uint32_t n = 0;
  for (int i = 0; i < m->n; i++)
    n += m->lane[i].st == st;
  return n;
}

/* uncommitted prompt pages (+ 1st answer token page boundary) already promised to READING lanes */
static uint32_t committed_reading_pages(const Multi *m, uint32_t pt)
{
  uint32_t sum = 0;
  for (int i = 0; i < m->n; i++)
  {
    const Lane *ln = &m->lane[i];
    if (ln->st != READING)
      continue;
    const uint32_t want = kv_pages_for((uint64_t)ln->g.n + 1, pt), cur = oseq_pages(ln->c.s);
    if (want > cur)
      sum += want - cur;
  }
  return sum;
}

/* Tier 1: evict LRU IDLE lanes holding GPU KV pages (saving to Slots if kept) until free_pages >= want */
uint32_t multi_reclaim_idle(Multi *m, uint32_t want, int skip_lane)
{
  uint32_t free_p = multi_kv_free(m, NULL);
  while (free_p < want)
  {
    int victim = -1;
    for (int i = 0; i < m->n; i++)
    {
      if (i == skip_lane || m->lane[i].st != IDLE || !oseq_pages(m->lane[i].c.s))
        continue;
      if (victim < 0 || m->lane[i].used < m->lane[victim].used)
        victim = i;
    }
    if (victim < 0)
      break;
    Lane *ln = &m->lane[victim];
    const uint32_t had = oseq_pages(ln->c.s);
    conv_set_aside(&ln->c, m->sv);
    if (!conv_restart(&ln->c, m->sv))
      conv_failed(&ln->c, m->sv);
    free_p = multi_kv_free(m, NULL);
    out("NOTE kv-pool: evicted idle lane %d (%u pages freed, %u free)\n", victim, had, free_p);
  }
  return free_p;
}

/* Tier 3: losslessly preempt the youngest READING lane admitted after `after` (0 tokens emitted) back to the front of
   the wait deque - never one older than the lane it makes room for (0: any) */
bool multi_preempt_reading(Multi *m, uint64_t after)
{
  int victim = -1;
  for (int i = 0; i < m->n; i++)
  {
    if (m->lane[i].st != READING || m->lane[i].used <= after || !oseq_pages(m->lane[i].c.s))
      continue;
    if (victim < 0 || m->lane[i].used > m->lane[victim].used)
      victim = i;
  }
  if (victim < 0)
    return false;
  Lane *ln = &m->lane[victim];
  const Gen saved = ln->g;
  if (!multi_wait_push_front(m, &saved))
    return false;
  const uint32_t had = oseq_pages(ln->c.s);
  ln->g.ids = NULL, ln->g.img = NULL, ln->g.n_img = 0, ln->st = IDLE;
  if (!conv_cancel_read(&ln->c, m->sv))
    conv_failed(&ln->c, m->sv);
  conv_set_aside(&ln->c, m->sv);
  if (!conv_restart(&ln->c, m->sv))
    conv_failed(&ln->c, m->sv);
  out("NOTE kv-pool: preempted reading lane %d rid=%lld (%u pages freed, %u free)\n", victim, saved.rid, had,
      multi_kv_free(m, NULL));
  return true;
}

uint32_t multi_pages_reachable(const Multi *m)
{
  uint32_t p = multi_kv_free(m, NULL);
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st == IDLE)
      p += oseq_pages(m->lane[i].c.s);
  return p;
}

/* Tier 1 + Tier 2 admission gate: account for prompt + 1st answer token boundary, already-committed READING pages,
   and 1 reserve page per ANSWERING lane */
bool multi_can_admit(Multi *m, const Gen *g, int lane_idx)
{
  uint32_t total_p = 0;
  multi_kv_free(m, &total_p);
  if (!total_p)
    return true;
  const uint32_t pt = multi_kv_page_tokens(m);
  const uint32_t want_p = kv_pages_for((uint64_t)g->n + 1, pt);
  const uint32_t had_i = oseq_pages(m->lane[lane_idx].c.s);
  const uint32_t committed = committed_reading_pages(m, pt);
  const uint32_t reserve = multi_count_state(m, ANSWERING);
  const uint32_t target = want_p + committed + reserve;
  if (multi_pages_reachable(m) < target)
    return false;
  const uint32_t need_before = target > had_i ? target - had_i : 0;
  return multi_reclaim_idle(m, need_before, lane_idx) >= need_before;
}

uint32_t multi_piece_need(const Multi *m, const Lane *ln, uint32_t pt)
{
  const uint32_t rem = ln->g.n - ln->c.held.n, k = rem < m->sv->max_tokens ? rem : m->sv->max_tokens;
  const uint32_t cur = oseq_pages(ln->c.s), want = kv_pages_for((uint64_t)ln->c.held.n + k, pt);
  return want > cur ? want - cur : 0;
}

bool multi_piece_fits(const Multi *m, const Lane *ln, uint32_t pt, uint32_t reach, uint32_t reserve)
{
  if (!m->kv_pages)
    return true;
  const uint32_t need = multi_piece_need(m, ln, pt);
  return !need || reach >= need + reserve;
}

bool multi_can_read_piece(const Multi *m)
{
  if (!m->kv_pages)
  {
    for (int i = 0; i < m->n; i++)
      if (m->lane[i].st == READING)
        return true;
    return false;
  }
  const uint32_t pt = multi_kv_page_tokens(m), reach = multi_pages_reachable(m);
  const uint32_t reserve = multi_count_state(m, ANSWERING);
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st == READING && multi_piece_fits(m, &m->lane[i], pt, reach, reserve))
      return true;
  return false;
}
