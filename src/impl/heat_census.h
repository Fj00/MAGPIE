#ifndef HEAT_CENSUS_H
#define HEAT_CENSUS_H

#include "../def/board_defs.h"
#include "../ent/equity.h"
#include "../ent/game.h"
#include "../ent/move.h"
#include "../ent/vmodel_hier.h"
#include "../util/string_util.h"
#include "census.h"
#include "heat_prior.h"
#include <stdbool.h>
#include <stdint.h>

// Board heat maps from the unseen pool (2026-12-04).
//
// After a candidate move, what can the next rack do on the board? One move
// generation runs with the whole pool as the rack (census_play_scores_search,
// at most RACK_SIZE tiles a play), every play spelled with each choice of
// blanks; then every distinct rack the pool can deal is visited with its
// weight, the number of ways to draw it, and over its subracks gives
//   any    the squares some play of the rack puts a tile on,
//   bingo  the squares some RACK_SIZE-tile play of it puts a tile on,
//   reply  the squares of its best play by score + leave (a static-equity
//          player like HastyBot), or none when exchanging is better,
// each summed per square as a probability over the racks.
//
// Kinds:
//   HEAT_KIND_OPP   the opponent's next rack: RACK_SIZE tiles (or all of them
//                   when fewer) of the pool unseen to the mover, which is the
//                   letter distribution less the board and the mover's rack.
//   HEAT_KIND_SELF  the mover's next rack: the leave of the candidate plus the
//                   tiles it draws from that same pool, on the board after the
//                   candidate (the opponent's move in between is not played).

enum {
  HEAT_SQUARES = BOARD_DIM * BOARD_DIM,
  HEAT_MASK_WORDS = (HEAT_SQUARES + 63) / 64,
  HEAT_TOP_REPLIES = 15,
  // Entries of opp_vmh_by_bag (autoplay.c's VMH_MAX_BAG).
  HEAT_VMH_BAGS = 94,
  // Bins of reply_score_hist: 0..255 points, the last bin holding the rest.
  HEAT_SCORE_HIST = 256,
};

typedef enum {
  HEAT_KIND_OPP,
  HEAT_KIND_SELF,
} heat_kind_t;

// What the census needs that is the same for every position: the multiset
// lattice and the leave value of every multiset in it.
typedef struct HeatCensusShared HeatCensusShared;

HeatCensusShared *heat_census_shared_create(const Game *game,
                                            ErrorStack *error_stack);
void heat_census_shared_destroy(HeatCensusShared *shared);
const CensusLattice *
heat_census_shared_get_lattice(const HeatCensusShared *shared);

typedef struct HeatReply {
  // The reply as a move on the board it is made on, or an exchange / pass.
  Move move;
  double probability;
} HeatReply;

typedef struct HeatCensusResult {
  heat_kind_t kind;
  // The racks visited: distinct multisets, and their total weight.
  uint64_t number_of_racks;
  double total_weight;
  int rack_size;
  // The tiles of the pool the racks are drawn from, and of the fixed part
  // (the leave, for HEAT_KIND_SELF).
  int pool_size;
  int fixed_size;
  int bag_after;
  bool exchange_allowed;
  bool leaves_used;
  uint64_t number_of_plays;
  uint32_t number_of_multisets;
  // Per square, row * BOARD_DIM + col, as probabilities over the racks.
  double any[HEAT_SQUARES];
  double bingo[HEAT_SQUARES];
  double reply[HEAT_SQUARES];
  double reply_bingo[HEAT_SQUARES];
  // 2026-12-14 (user: "aggregated proportionally by points scored"): per square,
  // E[best reply's score x (the reply covers the square)] -- the expected points
  // of the best reply that goes through the square (exchange / pass: 0).
  double reply_pts[HEAT_SQUARES];
  // P(some bingo is playable), P(the best reply is a bingo), the expected
  // score and equity of the best reply, P(exchanging is best), P(no play and
  // no exchange: pass).
  double p_bingo;
  double p_reply_bingo;
  double e_reply_score;
  double e_reply_equity;
  double p_exchange;
  double p_pass;
  // The distribution of the best reply's score (the reply chosen by equity, as
  // e_reply_score): the share of rack weight whose best reply scores s points,
  // s = 0..HEAT_SCORE_HIST-1 (exchange and pass count as 0; higher scores go in
  // the last bin). Sums to 1 over the racks.
  double reply_score_hist[HEAT_SCORE_HIST];
  // With opp_vmh_by_bag (HEAT_KIND_OPP): whether the opponent's bag had a
  // model; the opponent's expected win probability when the model chooses
  // their reply on each rack (the max over every play split and exchange);
  // and the share of rack weight it scored (racks with no scoreable reply
  // are left out).
  bool vmh_scored;
  double e_reply_winp;
  double vmh_scored_weight;
  int number_of_top_replies;
  HeatReply top_replies[HEAT_TOP_REPLIES];
  double seconds;
} HeatCensusResult;

typedef struct HeatCensusArgs {
  // The position before the candidate, the mover on turn with their rack.
  const Game *game;
  // The candidate (a tile placement, exchange or pass of the mover's rack),
  // or NULL for the position as it is: for HEAT_KIND_OPP the same as a pass,
  // for HEAT_KIND_SELF the mover's own rack with nothing drawn.
  const Move *candidate;
  heat_kind_t kind;
  int number_of_threads;
  const HeatCensusShared *shared;
  // 0: every distinct rack the pool can deal, weighted by its ways to be
  // drawn. N > 0: N racks drawn at random (without replacement within a rack)
  // from the pool with sample_seed, weight 1 each -- the same racks for the
  // same seed and pool, so candidates compare on common racks.
  int sample_racks;
  uint64_t sample_seed;
  // Only the summaries: no top replies.
  bool summary_only;
  // HEAT_KIND_SELF with no candidate: the mover's rack (their leave, as the
  // position gives it) plus this many tiles drawn from the bag (at most what
  // the bag holds). 0: the rack as it is.
  int self_draws;
  // With sample_racks > 0, the opponent's rack and the bag are sampled
  // together (heat_prior.h): the opponent's rack is a kept part K drawn from
  // opp_kept_sampler plus fresh tiles drawn from the pool less K and less T,
  // the tiles their exchange threw back (from opp_thrown_sampler, set only
  // after an exchange; T is then in the bag, not on their rack); the bag is
  // the rest of the pool. HEAT_KIND_OPP racks are those opponent racks;
  // HEAT_KIND_SELF racks are the leave plus draws from each sample's bag. Both
  // NULL: uniform (the same as drawing from the whole pool).
  const HeatKeptSampler *opp_kept_sampler;
  const HeatKeptSampler *opp_thrown_sampler;
  // HEAT_KIND_OPP: the bot's per-bag win models (indexed by bag key, the
  // physical bag + RACK_SIZE, HEAT_VMH_BAGS entries) and their static-leave
  // function. When the opponent's bag after the candidate has a model, each
  // rack's reply is the play split or exchange with the highest predicted win
  // probability from the opponent's side: their rack, their unseen pool (the
  // pool less their rack plus the mover's leave), their lead after the reply.
  // The model does not see the board, so a split's best-scoring play is its
  // best play. NULL: no model scoring.
  const VModelHier *const *opp_vmh_by_bag;
  VmhStaticFn vmh_static;
  void *vmh_static_ctx;
} HeatCensusArgs;

// Fills result. The board of the replies (the position after the candidate)
// goes to board_after_game if it is not NULL, for writing the replies.
void heat_census_run(const HeatCensusArgs *args, HeatCensusResult *result,
                     Game *board_after_game);

// One JSON object (no newline) for the result: the move label given, the kind,
// the four maps (rounded to 1e-6), the summaries and the top replies written
// on board_after_game's board.
void heat_census_result_add_json(StringBuilder *sb,
                                 const HeatCensusResult *result,
                                 const char *move_label,
                                 const Game *board_after_game);

// For tests: the per-rack values the census computes for one rack (as a tally
// over the letter distribution, holding every tile the rack plays from),
// after heat_census_prepare on the same args. any_mask / bingo_mask /
// reply_mask are HEAT_MASK_WORDS words; best_equity is the best play's (or
// exchange's) equity, and reply_is_play says which.
typedef struct HeatCensusPrepared HeatCensusPrepared;
HeatCensusPrepared *heat_census_prepare(const HeatCensusArgs *args,
                                        Game *board_after_game);
void heat_census_prepared_destroy(HeatCensusPrepared *prepared);
void heat_census_rack_values(const HeatCensusPrepared *prepared,
                             const uint8_t *rack_tally, uint64_t *any_mask,
                             uint64_t *bingo_mask, uint64_t *reply_mask,
                             Equity *best_equity, bool *reply_is_play,
                             bool *has_play);

#endif
