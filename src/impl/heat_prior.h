#ifndef HEAT_PRIOR_H
#define HEAT_PRIOR_H

#include "../ent/letter_distribution.h"
#include "../util/io_util.h"
#include "census.h"
#include <stdbool.h>
#include <stdint.h>

// The opponent's kept leave, skewed to what players keep (2026-12-05, user:
// "skew the random racks towards the average opponent rack which is better
// than average, unless they exchanged 7 or bingoed").
//
// The prior is a table of kept leaves counted in HastyBot self-play
// (S/magpie/leave_counts_by_bag.csv: unseen-count bag, leave, count). For a
// leave K of k tiles its keep ratio is
//     r(K) = P_data(kept K | bag, k) / P_random(K)
// with P_random the chance that k tiles drawn from the full distribution are
// K. On a pool P the opponent's kept part is then drawn with weight
//     w(K) = r(K) * (ways to draw K from P)
// so the skew is the table's but the tiles are the pool's.

typedef struct HeatLeavePrior HeatLeavePrior;

HeatLeavePrior *heat_leave_prior_load(const char *csv_path,
                                      const LetterDistribution *ld,
                                      const CensusLattice *lattice,
                                      ErrorStack *error_stack);
void heat_leave_prior_destroy(HeatLeavePrior *prior);

typedef struct HeatKeptSampler HeatKeptSampler;

// The csv is "bag,leave,count" (all kept leaves, one table) or
// "bag,type,leave,count" with type play / exch (leave_counter.h output; a
// header line is skipped). After an exchange the exchange table is used,
// smoothed toward the play table: n_exch(K) + HEAT_PRIOR_EXCH_PSEUDO *
// P_play(K | bag, k), so sparse exchange leaves fall back to play leaves.

// A sampler of the kept part, kept tiles from pool (tally over the letter
// distribution) at the bag `bag` (unseen count when they kept it), after a
// tile placement or (after_exchange) an exchange; NULL when kept is not
// 1..RACK_SIZE-1 or no leave the pool can hold has weight.
HeatKeptSampler *heat_kept_sampler_create(const HeatLeavePrior *prior,
                                          const uint8_t *pool, int kept,
                                          int bag, bool after_exchange);

// A sampler of the tiles thrown back by an exchange of `thrown` tiles (1 to
// RACK_SIZE), from the csv's "thrown" rows, on pool at bag, weighted as the
// kept leaves are (count over the full distribution's ways, times the pool's
// ways); NULL when the prior has no thrown rows or none fits.
HeatKeptSampler *heat_thrown_sampler_create(const HeatLeavePrior *prior,
                                            const uint8_t *pool, int thrown,
                                            int bag);
void heat_kept_sampler_destroy(HeatKeptSampler *sampler);
// 2026-12-14 (user: "implement it in the heatmap bot as an option"): a kept
// sampler from an explicit list -- n kept multisets (tallies, n *
// MAX_ALPHABET_SIZE bytes) with weights, e.g. multi-turn rack inference.
// Entries of the wrong size, with weight <= 0, or that the pool cannot hold
// are skipped. NULL when nothing is left or kept is not 1..RACK_SIZE-1.
HeatKeptSampler *heat_kept_sampler_create_from_list(
    const CensusLattice *lattice, const uint8_t *tallies, const double *weights,
    int n, int kept, const uint8_t *pool, int ld_size);
int heat_kept_sampler_get_kept(const HeatKeptSampler *sampler);
// One kept multiset, from 64 random bits, into tally (zeroed first).
void heat_kept_sampler_draw(const HeatKeptSampler *sampler, uint64_t bits,
                            uint8_t *tally);

#endif
