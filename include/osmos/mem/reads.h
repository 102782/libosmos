#ifndef READS_H
#define READS_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/mem/pool.h"

#define READS_POOLS 2 /* the pools one Reads reads for: the membrane and its stream */

typedef struct Reads Reads;

Reads *reads_create(uint32_t n_units, int threads, char err[OSMOS_ERR]);
void reads_destroy(Reads *r);

Fetcher reads_fetcher(Reads *r, int pool);
bool reads_pump(Reads *r, Pool *const pools[READS_POOLS], bool wait, char err[OSMOS_ERR]);
int reads_out(const Reads *r);
uint64_t reads_split(const Reads *r);
void reads_ahead_limit(Reads *r, uint64_t bytes);
uint64_t reads_drop_before(Reads *r, uint64_t cutoff_need, bool (*may_drop)(uint32_t unit, void *arg), void *arg);
bool reads_cancelled(const Reads *r, uint32_t unit);
uint32_t reads_parts_ready(const Reads *r, uint32_t unit);

#endif

/*
Reads
  the pool's reads on libevt: given to the readers at their need, their ends coming back as events. one thread is the
  consumer - the forward's, the pool's only caller; fetchq's `threads` workers pread. a read is a unit's (the pool
  never has two of one unit out), its record the unit's own: nothing is allocated a read but the event that brings its
  end back.
  - the order: each read goes to the readers at once with its need (a pin's 0, a want's next + 1), and the readers
    take the job needed soonest. a need that moves (Fetcher.need) moves the read's jobs not yet begun. no read is held
    back from the readers: holding them back leaves the SSD idle between the consumer's pumps.
  - the batch: under a decode ahead_limit (> 0), every read splits into FETCHQ_CHUNK jobs so workers gang-read
    experts sequentially and keep speculative reads tightly bounded; without a bound (prompt passes), a pin is split
    only when alone and reads ahead read whole to preserve sequential readahead.
  - the ends: a reader's last chunk posts an event to the consumer's libevt Engine; reads_pump runs them there -
    pool_ready, in the order they ended.

reads_create
  `n_units`: the pool's units (a read's record each); `threads`: fetchq's readers (1 to 64). NULL, the reason in
  `err`, when a reader or the engine cannot start.

reads_destroy
  the readers stopped (each after the read it is in), then the reads queued and the ends posted dropped - no
  pool_ready for them, so destroy the pool after. NULL is nothing to do.

reads_fetcher
  the Fetcher pool `pool` (0 to READS_POOLS - 1) is created with: fetch gives a unit's read to the readers at its need,
  its end then that pool's; need moves a read's jobs not yet begun. a read the readers refuse fails closed: its end
  posted as failed (pool_ready's ok false: a FAILED event), never dropped. a unit is out for one pool at a time: a
  fetch of one already out (for either) stops the reads - the pump fails from then on.

reads_pump
  the consumer: the reads that ended handed to their pools (pools[k] pool k's: pool_ready, in the order they ended;
  NULL for a pool not in use - a read's end for one fails the pump closed). wait false: those ended so far, no wait;
  true: at least one, waiting for it. false, the reason in `err`, when an end could not be posted (no memory) - the
  forward fails closed from then on.

reads_out / reads_split
  the reads out now (given to the readers, their ends not yet pumped); those given out split, so far.

reads_ahead_limit
  fetchq_ahead_limit of the readers: the most bytes of reads ahead (a pool's wants, not its pins) being read at
  once; 0: no bound. NULL is nothing to do.

reads_drop_before, reads_cancelled
  fetchq_drop_before of the readers: cancels stale reads ahead with 0 < need <= cutoff_need (both unstarted and
  partially in-flight) - only the units may_drop(unit, arg) names (NULL: every one). reads_cancelled is true on the consumer thread while a partially-cancelled read's in-flight
  chunks have not yet finished and been pumped into its pool. NULL or cutoff_need 0 returns 0.
*/
