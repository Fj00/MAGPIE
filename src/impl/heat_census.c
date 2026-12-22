#include "heat_census.h"

#include "../def/board_defs.h"
#include "../def/game_history_defs.h"
#include "../def/letter_distribution_defs.h"
#include "../def/move_defs.h"
#include "../def/rack_defs.h"
#include "../ent/board.h"
#include "../ent/equity.h"
#include "../ent/game.h"
#include "../ent/klv.h"
#include "../ent/letter_distribution.h"
#include "../ent/move.h"
#include "../ent/player.h"
#include "../ent/rack.h"
#include "../str/move_string.h"
#include "../util/io_util.h"
#include "../util/string_util.h"
#include "census.h"
#include "census_play_scores.h"
#include "gameplay.h"
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  HEAT_NO_ENTRY = UINT32_MAX,
  HEAT_REPLY_EXCHANGE = UINT32_MAX - 1,
  HEAT_REPLY_PASS = UINT32_MAX - 2,
  HEAT_CHUNK_RACKS = 1024,
  HEAT_SPLIT_BATCH = 1 << RACK_SIZE,
  HEAT_MAX_THREADS = 512,
};

struct HeatCensusShared {
  CensusLattice *lattice;
  Equity *leave;
  uint32_t lattice_size;
  int ld_size;
};

HeatCensusShared *heat_census_shared_create(const Game *game,
                                            ErrorStack *error_stack) {
  const int ld_size = ld_get_size(game_get_ld(game));
  CensusLattice *lattice =
      census_lattice_create(ld_size, RACK_SIZE, error_stack);
  if (lattice == NULL) {
    return NULL;
  }
  HeatCensusShared *shared = malloc_or_die(sizeof(HeatCensusShared));
  shared->lattice = lattice;
  shared->lattice_size = census_lattice_get_size(lattice);
  shared->ld_size = ld_size;
  shared->leave = malloc_or_die(sizeof(Equity) * shared->lattice_size);
  census_leaves_from_klv(lattice, player_get_klv(game_get_player(game, 0)),
                         shared->leave);
  return shared;
}

const CensusLattice *
heat_census_shared_get_lattice(const HeatCensusShared *shared) {
  return shared->lattice;
}

void heat_census_shared_destroy(HeatCensusShared *shared) {
  if (shared == NULL) {
    return;
  }
  census_lattice_destroy(shared->lattice);
  free(shared->leave);
  free(shared);
}

// A play the pool search found, as it was spelled (naturals where the pool
// has them), with each placed tile's blank drop.
typedef struct HeatPlay {
  uint8_t dir;
  uint8_t lane;
  uint8_t leftstrip;
  uint8_t rightstrip;
  uint8_t tiles_played;
  uint8_t col[RACK_SIZE];
  MachineLetter ml[RACK_SIZE];
  Equity drop[RACK_SIZE];
  Equity score;
} HeatPlay;

// A placed multiset: the squares any of its plays covers, and its best play
// (by score, which is what a rack holding it can do with it).
typedef struct HeatEntry {
  uint64_t any[HEAT_MASK_WORDS];
  uint64_t best_mask[HEAT_MASK_WORDS];
  Equity best_score;
  uint32_t best_play;
  uint32_t rank;
} HeatEntry;

// A rack to visit: its distinct letters in increasing order with their
// counts, and its weight.
typedef struct HeatRack {
  MachineLetter letters[RACK_SIZE];
  uint8_t counts[RACK_SIZE];
  uint8_t number_of_letters;
  uint8_t size;
  double weight;
} HeatRack;

struct HeatCensusPrepared {
  const HeatCensusShared *shared;
  heat_kind_t kind;
  int ld_size;
  uint8_t pool[MAX_ALPHABET_SIZE];
  uint8_t fixed[MAX_ALPHABET_SIZE];
  uint8_t search_pool[MAX_ALPHABET_SIZE];
  int pool_size;
  int fixed_size;
  int number_to_draw;
  int bag_after;
  bool exchange_allowed;
  bool leaves_used;
  int search_player;
  uint32_t *entry_of_rank;
  HeatEntry *entries;
  uint32_t number_of_entries;
  uint32_t entries_capacity;
  HeatPlay *plays;
  uint64_t number_of_plays;
  uint64_t plays_capacity;
  Game *after;
  bool owns_after;
  // Model scoring of the opponent's replies (HEAT_KIND_OPP with
  // opp_vmh_by_bag): their bag's model, their lead before the reply, and the
  // mover's leave (in the opponent's unseen pool).
  const VModelHier *vmh;
  VmhStaticFn vmh_static;
  void *vmh_static_ctx;
  int opp_lead;
  uint8_t mover_leave[MAX_ALPHABET_SIZE];
};

static inline int heat_square(int dir, int lane, int col) {
  return board_is_dir_vertical(dir) ? col * BOARD_DIM + lane
                                    : lane * BOARD_DIM + col;
}

static inline void mask_set(uint64_t *mask, int square) {
  mask[square >> 6] |= (uint64_t)1 << (square & 63);
}

static inline void mask_or(uint64_t *dst, const uint64_t *src) {
  for (int word = 0; word < HEAT_MASK_WORDS; word++) {
    dst[word] |= src[word];
  }
}

static inline bool mask_is_empty(const uint64_t *mask) {
  for (int word = 0; word < HEAT_MASK_WORDS; word++) {
    if (mask[word]) {
      return false;
    }
  }
  return true;
}

static inline void mask_add_weight(double *sums, const uint64_t *mask,
                                   double weight) {
  for (int word = 0; word < HEAT_MASK_WORDS; word++) {
    uint64_t bits = mask[word];
    while (bits) {
      const int bit = __builtin_ctzll(bits);
      sums[word * 64 + bit] += weight;
      bits &= bits - 1;
    }
  }
}

// Pool search recording

typedef struct HeatVisitContext {
  HeatCensusPrepared *prepared;
  const uint64_t *mask;
  uint32_t play_idx;
} HeatVisitContext;

static void heat_visit_variant(uint32_t rank, Equity score, void *context) {
  HeatVisitContext *visit = context;
  HeatCensusPrepared *prepared = visit->prepared;
  uint32_t entry_idx = prepared->entry_of_rank[rank];
  if (entry_idx == HEAT_NO_ENTRY) {
    if (prepared->number_of_entries == prepared->entries_capacity) {
      prepared->entries_capacity = prepared->entries_capacity * 2 + 4096;
      prepared->entries =
          realloc_or_die(prepared->entries,
                         sizeof(HeatEntry) * prepared->entries_capacity);
    }
    entry_idx = prepared->number_of_entries++;
    prepared->entry_of_rank[rank] = entry_idx;
    HeatEntry *entry = &prepared->entries[entry_idx];
    memset(entry, 0, sizeof(HeatEntry));
    entry->best_score = CENSUS_UNPLAYABLE;
    entry->rank = rank;
  }
  HeatEntry *entry = &prepared->entries[entry_idx];
  mask_or(entry->any, visit->mask);
  if (score > entry->best_score) {
    entry->best_score = score;
    memcpy(entry->best_mask, visit->mask, sizeof(entry->best_mask));
    entry->best_play = visit->play_idx;
  }
}

static void heat_record_play(const CensusPlay *play, void *context) {
  HeatCensusPrepared *prepared = context;
  if (prepared->number_of_plays == prepared->plays_capacity) {
    prepared->plays_capacity = prepared->plays_capacity * 2 + 4096;
    prepared->plays = realloc_or_die(
        prepared->plays, sizeof(HeatPlay) * prepared->plays_capacity);
  }
  const uint32_t play_idx = (uint32_t)prepared->number_of_plays++;
  HeatPlay *stored = &prepared->plays[play_idx];
  stored->dir = (uint8_t)play->dir;
  stored->lane = (uint8_t)play->lane_index;
  stored->leftstrip = (uint8_t)play->leftstrip;
  stored->rightstrip = (uint8_t)play->rightstrip;
  stored->tiles_played = (uint8_t)play->tiles_played;
  stored->score = play->score;
  uint64_t mask[HEAT_MASK_WORDS] = {0};
  CensusPlacedTile placed[RACK_SIZE];
  for (int tile_idx = 0; tile_idx < play->tiles_played; tile_idx++) {
    const CensusPlayTile *tile = &play->tiles[tile_idx];
    stored->col[tile_idx] = (uint8_t)tile->col;
    stored->ml[tile_idx] = tile->ml;
    stored->drop[tile_idx] = census_play_blank_drop(play, tile_idx);
    mask_set(mask, heat_square(play->dir, play->lane_index, tile->col));
    placed[tile_idx] = (CensusPlacedTile){.ml = (uint8_t)tile->ml,
                                          .blank_drop = stored->drop[tile_idx]};
  }
  const int pool_blanks = prepared->search_pool[BLANK_MACHINE_LETTER];
  const int num_blanks = pool_blanks < RACK_SIZE ? pool_blanks : RACK_SIZE;
  HeatVisitContext visit = {
      .prepared = prepared, .mask = mask, .play_idx = play_idx};
  census_for_each_blank_variant(prepared->shared->lattice, play->score, placed,
                                play->tiles_played, prepared->search_pool,
                                num_blanks, heat_visit_variant, &visit);
}

// Setup

static int tally_total(const uint8_t *tally, int ld_size) {
  int total = 0;
  for (int ml = 0; ml < ld_size; ml++) {
    total += tally[ml];
  }
  return total;
}

HeatCensusPrepared *heat_census_prepare(const HeatCensusArgs *args,
                                        Game *board_after_game) {
  const Game *game = args->game;
  const HeatCensusShared *shared = args->shared;
  const int ld_size = shared->ld_size;
  HeatCensusPrepared *prepared = calloc_or_die(1, sizeof(HeatCensusPrepared));
  prepared->shared = shared;
  prepared->kind = args->kind;
  prepared->ld_size = ld_size;

  const int mover = game_get_player_on_turn_index(game);
  const Rack *rack = player_get_rack(game_get_player(game, mover));
  // Unseen to the mover: the distribution less the board and their rack.
  uint8_t unseen[MAX_ALPHABET_SIZE] = {0};
  census_get_unseen_tally(game, unseen);
  uint8_t leave[MAX_ALPHABET_SIZE] = {0};
  for (int ml = 0; ml < ld_size; ml++) {
    const int held = rack_get_letter(rack, (MachineLetter)ml);
    assert(unseen[ml] >= held);
    unseen[ml] = (uint8_t)(unseen[ml] - held);
    leave[ml] = (uint8_t)held;
  }
  int tiles_used = 0;
  const Move *candidate = args->candidate;
  if (candidate != NULL) {
    const game_event_t type = move_get_type(candidate);
    if (type == GAME_EVENT_TILE_PLACEMENT_MOVE) {
      for (int idx = 0; idx < move_get_tiles_length(candidate); idx++) {
        const MachineLetter ml = move_get_tile(candidate, idx);
        if (ml == PLAYED_THROUGH_MARKER) {
          continue;
        }
        const MachineLetter from =
            get_is_blanked(ml) ? BLANK_MACHINE_LETTER : ml;
        assert(leave[from] > 0);
        leave[from]--;
        tiles_used++;
      }
    } else if (type == GAME_EVENT_EXCHANGE) {
      for (int idx = 0; idx < move_get_tiles_played(candidate); idx++) {
        const MachineLetter ml = move_get_tile(candidate, idx);
        assert(leave[ml] > 0);
        leave[ml]--;
        tiles_used++;
      }
    }
  }
  const bool given_draws = candidate == NULL &&
                           args->kind == HEAT_KIND_SELF && args->self_draws > 0;
  if (given_draws) {
    tiles_used = args->self_draws;
  }
  const int unseen_size = tally_total(unseen, ld_size);
  const int bag_before = unseen_size > RACK_SIZE ? unseen_size - RACK_SIZE : 0;
  int drawn = tiles_used < bag_before ? tiles_used : bag_before;
  prepared->bag_after = bag_before - drawn;
  if (given_draws) {
    // The board after a move and the opponent's reply: the mover drew
    // self_draws tiles (the caller caps them at the bag of the time) before
    // the reply, so they are among the unseen tiles here beside the
    // opponent's rack, which need not be full; what is beyond the two is
    // the bag.
    drawn = args->self_draws < unseen_size ? args->self_draws : unseen_size;
    prepared->bag_after = unseen_size - drawn > RACK_SIZE
                              ? unseen_size - drawn - RACK_SIZE
                              : 0;
  }
  prepared->exchange_allowed = prepared->bag_after >= RACK_SIZE;
  prepared->leaves_used = prepared->bag_after > 0;
  memcpy(prepared->mover_leave, leave, sizeof(leave));
  if (args->kind == HEAT_KIND_OPP && args->opp_vmh_by_bag != NULL) {
    // The opponent's bag key: the bag after the mover's draw, plus RACK_SIZE.
    const int bag_key = prepared->bag_after + RACK_SIZE;
    if (prepared->bag_after > 0 && bag_key < HEAT_VMH_BAGS) {
      prepared->vmh = args->opp_vmh_by_bag[bag_key];
    }
    prepared->vmh_static = args->vmh_static;
    prepared->vmh_static_ctx = args->vmh_static_ctx;
    int mover_score = equity_to_int(player_get_score(game_get_player(game, mover)));
    if (candidate != NULL &&
        move_get_type(candidate) == GAME_EVENT_TILE_PLACEMENT_MOVE) {
      mover_score += equity_to_int(move_get_score(candidate));
    }
    prepared->opp_lead =
        equity_to_int(player_get_score(game_get_player(game, 1 - mover))) -
        mover_score;
  }
  memcpy(prepared->pool, unseen, sizeof(unseen));
  prepared->pool_size = unseen_size;
  if (args->kind == HEAT_KIND_OPP) {
    prepared->number_to_draw =
        unseen_size < RACK_SIZE ? unseen_size : RACK_SIZE;
    prepared->search_player = 1 - mover;
    memcpy(prepared->search_pool, unseen, sizeof(unseen));
  } else {
    memcpy(prepared->fixed, leave, sizeof(leave));
    prepared->fixed_size = tally_total(leave, ld_size);
    prepared->number_to_draw =
        candidate == NULL && args->self_draws <= 0 ? 0 : drawn;
    prepared->search_player = mover;
    for (int ml = 0; ml < ld_size; ml++) {
      prepared->search_pool[ml] = (uint8_t)(unseen[ml] + leave[ml]);
    }
  }

  // The board the replies are made on.
  if (board_after_game != NULL) {
    game_copy(board_after_game, game);
    prepared->after = board_after_game;
  } else {
    prepared->after = game_duplicate(game);
    prepared->owns_after = true;
  }
  if (candidate != NULL &&
      move_get_type(candidate) == GAME_EVENT_TILE_PLACEMENT_MOVE) {
    play_move_without_drawing_tiles(candidate, prepared->after);
  }

  prepared->entry_of_rank =
      malloc_or_die(sizeof(uint32_t) * shared->lattice_size);
  memset(prepared->entry_of_rank, 0xFF,
         sizeof(uint32_t) * shared->lattice_size);
  census_play_scores_search(prepared->after, prepared->search_player,
                            prepared->search_pool, heat_record_play, prepared);
  return prepared;
}

void heat_census_prepared_destroy(HeatCensusPrepared *prepared) {
  if (prepared == NULL) {
    return;
  }
  if (prepared->owns_after) {
    game_destroy(prepared->after);
  }
  free(prepared->entry_of_rank);
  free(prepared->entries);
  free(prepared->plays);
  free(prepared);
}

// One rack

typedef struct HeatRackValues {
  uint64_t any[HEAT_MASK_WORDS];
  uint64_t bingo[HEAT_MASK_WORDS];
  bool has_play;
  Equity best_play_equity;
  uint32_t best_entry;
  bool has_exchange;
  Equity best_exchange_equity;
} HeatRackValues;

static void heat_eval_rack(const HeatCensusPrepared *prepared,
                           const MachineLetter *letters, const uint8_t *counts,
                           int number_of_letters, int size,
                           HeatRackValues *values) {
  memset(values, 0, sizeof(HeatRackValues));
  values->best_entry = HEAT_NO_ENTRY;
  if (size == 0) {
    return;
  }
  const HeatCensusShared *shared = prepared->shared;
  const Equity *leave = shared->leave;
  const bool leaves_used = prepared->leaves_used;
  const bool exchange_allowed = prepared->exchange_allowed;
  CensusRackSplitter splitter;
  census_rack_splitter_init(&splitter, shared->lattice, letters, counts,
                            number_of_letters);
  uint32_t played[HEAT_SPLIT_BATCH];
  uint32_t kept[HEAT_SPLIT_BATCH];
  uint8_t tiles_played[HEAT_SPLIT_BATCH];
  int number_of_splits;
  while ((number_of_splits = census_rack_splitter_next(
              &splitter, HEAT_SPLIT_BATCH, played, kept, tiles_played, NULL)) >
         0) {
    for (int split = 0; split < number_of_splits; split++) {
      if (exchange_allowed) {
        const Equity exchange_equity = leave[kept[split]];
        if (!values->has_exchange ||
            exchange_equity > values->best_exchange_equity) {
          values->has_exchange = true;
          values->best_exchange_equity = exchange_equity;
        }
      }
      const uint32_t entry_idx = prepared->entry_of_rank[played[split]];
      if (entry_idx == HEAT_NO_ENTRY) {
        continue;
      }
      const HeatEntry *entry = &prepared->entries[entry_idx];
      mask_or(values->any, entry->any);
      if (tiles_played[split] == RACK_SIZE) {
        mask_or(values->bingo, entry->any);
      }
      const Equity equity =
          entry->best_score + (leaves_used ? leave[kept[split]] : 0);
      if (!values->has_play || equity > values->best_play_equity) {
        values->has_play = true;
        values->best_play_equity = equity;
        values->best_entry = entry_idx;
      }
    }
  }
}

// The reply the rack's values choose: an entry, exchange or pass.
static uint32_t heat_reply_of(const HeatRackValues *values, Equity *equity) {
  if (values->has_play &&
      (!values->has_exchange ||
       values->best_play_equity >= values->best_exchange_equity)) {
    *equity = values->best_play_equity;
    return values->best_entry;
  }
  if (values->has_exchange) {
    *equity = values->best_exchange_equity;
    return HEAT_REPLY_EXCHANGE;
  }
  *equity = 0;
  return HEAT_REPLY_PASS;
}

// The opponent's best predicted win probability with this rack when the model
// chooses: the max over every play split (its best-scoring play: the model
// does not see the board, so a higher score is a higher lead and nothing
// else changes) and, when allowed, every exchange; a pass only when there is
// neither. False when nothing was scoreable.
static bool heat_vmh_rack(const HeatCensusPrepared *prepared, VmhTurnCache *tc,
                          const MachineLetter *letters, const uint8_t *counts,
                          int number_of_letters, int size, double *best_p) {
  assert(prepared->ld_size <= VMH_NT);
  int unseen[VMH_NT] = {0};
  uint8_t rack_counts[VMH_NT] = {0};
  for (int ml = 0; ml < prepared->ld_size; ml++) {
    unseen[ml] = prepared->pool[ml] + prepared->mover_leave[ml];
  }
  uint8_t rack_idx[RACK_SIZE];
  int rack_len = 0;
  for (int idx = 0; idx < number_of_letters; idx++) {
    unseen[letters[idx]] -= counts[idx];
    rack_counts[letters[idx]] = counts[idx];
    for (int copy = 0; copy < counts[idx]; copy++) {
      rack_idx[rack_len++] = (uint8_t)letters[idx];
    }
  }
  assert(rack_len == size);
  vmh_turn_begin(tc, prepared->vmh, rack_idx, rack_len, unseen,
                 prepared->vmh_static, prepared->vmh_static_ctx);
  const int lead = prepared->opp_lead;
  double best = -1.0;
  bool any_move = false;
  CensusRackSplitter splitter;
  census_rack_splitter_init(&splitter, prepared->shared->lattice, letters,
                            counts, number_of_letters);
  uint32_t played[HEAT_SPLIT_BATCH];
  uint32_t kept[HEAT_SPLIT_BATCH];
  uint8_t tiles_played[HEAT_SPLIT_BATCH];
  uint8_t kept_counts[HEAT_SPLIT_BATCH][RACK_SIZE];
  int number_of_splits;
  while ((number_of_splits = census_rack_splitter_next(
              &splitter, HEAT_SPLIT_BATCH, played, kept, tiles_played,
              kept_counts)) > 0) {
    for (int split = 0; split < number_of_splits; split++) {
      const uint32_t entry_idx = prepared->entry_of_rank[played[split]];
      const bool can_exchange =
          prepared->exchange_allowed && tiles_played[split] > 0;
      if (entry_idx == HEAT_NO_ENTRY && !can_exchange) {
        continue;
      }
      uint8_t leave_idx[RACK_SIZE];
      int leave_len = 0;
      for (int idx = 0; idx < number_of_letters; idx++) {
        for (int copy = 0; copy < kept_counts[split][idx]; copy++) {
          leave_idx[leave_len++] = (uint8_t)letters[idx];
        }
      }
      if (can_exchange) {
        any_move = true;
        const double p = vmh_turn_predict(tc, leave_idx, leave_len, 1, lead);
        if (p > best) {
          best = p;
        }
      }
      if (entry_idx != HEAT_NO_ENTRY) {
        any_move = true;
        const int diff =
            lead + equity_to_int(prepared->entries[entry_idx].best_score);
        const double p = vmh_turn_predict(tc, leave_idx, leave_len, 2, diff);
        if (p > best) {
          best = p;
        }
      }
    }
  }
  if (!any_move) {
    const int diff = prepared->vmh->pass_sixpass
                         ? vmodel_hier_sixpass_diff(rack_counts, unseen, lead)
                         : lead;
    best = vmh_turn_predict(tc, rack_idx, rack_len, 0, diff);
  }
  *best_p = best;
  return best >= 0.0;
}

void heat_census_rack_values(const HeatCensusPrepared *prepared,
                             const uint8_t *rack_tally, uint64_t *any_mask,
                             uint64_t *bingo_mask, uint64_t *reply_mask,
                             Equity *best_equity, bool *reply_is_play,
                             bool *has_play) {
  MachineLetter letters[RACK_SIZE];
  uint8_t counts[RACK_SIZE];
  int number_of_letters = 0;
  int size = 0;
  for (int ml = 0; ml < prepared->ld_size; ml++) {
    if (rack_tally[ml] > 0) {
      assert(number_of_letters < RACK_SIZE);
      letters[number_of_letters] = (MachineLetter)ml;
      counts[number_of_letters] = rack_tally[ml];
      number_of_letters++;
      size += rack_tally[ml];
    }
  }
  HeatRackValues values;
  heat_eval_rack(prepared, letters, counts, number_of_letters, size, &values);
  memcpy(any_mask, values.any, sizeof(values.any));
  memcpy(bingo_mask, values.bingo, sizeof(values.bingo));
  memset(reply_mask, 0, sizeof(uint64_t) * HEAT_MASK_WORDS);
  const uint32_t reply = heat_reply_of(&values, best_equity);
  *reply_is_play = reply < HEAT_REPLY_PASS;
  *has_play = values.has_play;
  if (*reply_is_play) {
    memcpy(reply_mask, prepared->entries[reply].best_mask,
           sizeof(uint64_t) * HEAT_MASK_WORDS);
  }
}

// Every rack

typedef struct HeatRackList {
  HeatRack *racks;
  uint64_t count;
  uint64_t capacity;
} HeatRackList;

static double heat_choose(int n, int k) {
  if (k < 0 || k > n) {
    return 0;
  }
  double result = 1;
  for (int idx = 1; idx <= k; idx++) {
    result = result * (double)(n - k + idx) / (double)idx;
  }
  return result;
}

static void heat_enumerate_racks(const HeatCensusPrepared *prepared, int ml,
                                 int left, uint8_t *drawn, double weight,
                                 HeatRackList *list) {
  if (left == 0 || ml == prepared->ld_size) {
    if (left > 0) {
      return;
    }
    if (list->count == list->capacity) {
      list->capacity = list->capacity * 2 + 65536;
      list->racks =
          realloc_or_die(list->racks, sizeof(HeatRack) * list->capacity);
    }
    HeatRack *rack = &list->racks[list->count++];
    memset(rack, 0, sizeof(HeatRack));
    for (int letter = 0; letter < prepared->ld_size; letter++) {
      const int count = prepared->fixed[letter] + (letter < ml ? drawn[letter]
                                                               : 0);
      if (count > 0) {
        rack->letters[rack->number_of_letters] = (MachineLetter)letter;
        rack->counts[rack->number_of_letters] = (uint8_t)count;
        rack->number_of_letters++;
        rack->size = (uint8_t)(rack->size + count);
      }
    }
    rack->weight = weight;
    return;
  }
  const int available = prepared->pool[ml];
  for (int count = 0; count <= available && count <= left; count++) {
    drawn[ml] = (uint8_t)count;
    heat_enumerate_racks(prepared, ml + 1, left - count, drawn,
                         weight * heat_choose(available, count), list);
  }
  drawn[ml] = 0;
}

static inline uint64_t heat_splitmix64(uint64_t *state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Draws `count` tiles at random, without replacement, from left (a tally,
// which loses them) into out (which gains them).
static void heat_draw_tiles(uint8_t *left, int ld_size, int count,
                            uint64_t *state, uint8_t *out) {
  MachineLetter tiles[MAX_ALPHABET_SIZE * RACK_SIZE * 4];
  int number_of_tiles = 0;
  for (int ml = 0; ml < ld_size; ml++) {
    for (int copy = 0; copy < left[ml]; copy++) {
      tiles[number_of_tiles++] = (MachineLetter)ml;
    }
  }
  assert(count <= number_of_tiles);
  for (int draw = 0; draw < count; draw++) {
    const int pick =
        draw + (int)(heat_splitmix64(state) %
                     (uint64_t)(number_of_tiles - draw));
    const MachineLetter ml = tiles[pick];
    tiles[pick] = tiles[draw];
    tiles[draw] = ml;
    out[ml]++;
    left[ml]--;
  }
}

static inline bool heat_tally_fits(const uint8_t *part, const uint8_t *whole,
                                   int ld_size) {
  for (int ml = 0; ml < ld_size; ml++) {
    if (part[ml] > whole[ml]) {
      return false;
    }
  }
  return true;
}

enum {
  // Tries at a thrown set that fits beside the kept part before going without.
  HEAT_THROWN_TRIES = 32,
};

// number_of_racks racks, weight 1 each. Without the opponent samplers: the
// fixed tiles plus number_to_draw tiles drawn from the pool. With them (see
// HeatCensusArgs): the opponent's rack and the bag sampled together, the
// rack the opponent's (HEAT_KIND_OPP) or the fixed tiles plus draws from
// that bag (HEAT_KIND_SELF).
static void heat_sample_racks(const HeatCensusPrepared *prepared,
                              int number_of_racks, uint64_t seed,
                              const HeatKeptSampler *kept_sampler,
                              const HeatKeptSampler *thrown_sampler,
                              HeatRackList *list) {
  list->capacity = (uint64_t)number_of_racks;
  list->racks = malloc_or_die(sizeof(HeatRack) * list->capacity);
  list->count = 0;
  uint64_t state = seed;
  const int ld_size = prepared->ld_size;
  const bool joint = (kept_sampler != NULL || thrown_sampler != NULL) &&
                     prepared->pool_size > RACK_SIZE;
  for (int rack_idx = 0; rack_idx < number_of_racks; rack_idx++) {
    uint8_t tally[MAX_ALPHABET_SIZE];
    memcpy(tally, prepared->fixed, sizeof(tally));
    uint8_t left[MAX_ALPHABET_SIZE];
    memcpy(left, prepared->pool, sizeof(left));
    if (!joint) {
      heat_draw_tiles(left, ld_size, prepared->number_to_draw, &state, tally);
    } else {
      uint8_t opponent[MAX_ALPHABET_SIZE] = {0};
      int opponent_size = 0;
      if (kept_sampler != NULL) {
        uint8_t kept[MAX_ALPHABET_SIZE];
        heat_kept_sampler_draw(kept_sampler, heat_splitmix64(&state), kept);
        assert(heat_tally_fits(kept, left, ld_size));
        for (int ml = 0; ml < ld_size; ml++) {
          opponent[ml] = kept[ml];
          left[ml] = (uint8_t)(left[ml] - kept[ml]);
          opponent_size += kept[ml];
        }
      }
      uint8_t thrown[MAX_ALPHABET_SIZE] = {0};
      if (thrown_sampler != NULL) {
        for (int attempt = 0; attempt < HEAT_THROWN_TRIES; attempt++) {
          heat_kept_sampler_draw(thrown_sampler, heat_splitmix64(&state),
                                 thrown);
          int thrown_size = 0;
          for (int ml = 0; ml < ld_size; ml++) {
            thrown_size += thrown[ml];
          }
          if (heat_tally_fits(thrown, left, ld_size) &&
              prepared->pool_size - opponent_size - thrown_size >=
                  RACK_SIZE - opponent_size) {
            break;
          }
          memset(thrown, 0, sizeof(thrown));
        }
        for (int ml = 0; ml < ld_size; ml++) {
          left[ml] = (uint8_t)(left[ml] - thrown[ml]);
        }
      }
      // The opponent's fresh tiles come from the bag without the thrown
      // tiles, which go back in after.
      heat_draw_tiles(left, ld_size, RACK_SIZE - opponent_size, &state,
                      opponent);
      for (int ml = 0; ml < ld_size; ml++) {
        left[ml] = (uint8_t)(left[ml] + thrown[ml]);
      }
      if (prepared->kind == HEAT_KIND_OPP) {
        for (int ml = 0; ml < ld_size; ml++) {
          tally[ml] = (uint8_t)(tally[ml] + opponent[ml]);
        }
      } else {
        heat_draw_tiles(left, ld_size, prepared->number_to_draw, &state,
                        tally);
      }
    }
    HeatRack *rack = &list->racks[list->count++];
    memset(rack, 0, sizeof(HeatRack));
    for (int ml = 0; ml < prepared->ld_size; ml++) {
      if (tally[ml] > 0) {
        rack->letters[rack->number_of_letters] = (MachineLetter)ml;
        rack->counts[rack->number_of_letters] = tally[ml];
        rack->number_of_letters++;
        rack->size = (uint8_t)(rack->size + tally[ml]);
      }
    }
    rack->weight = 1.0;
  }
}

typedef struct HeatWorker {
  const HeatCensusPrepared *prepared;
  const HeatRackList *racks;
  uint32_t *reply_of_rack;
  int worker_idx;
  int number_of_workers;
  double any[HEAT_SQUARES];
  double bingo[HEAT_SQUARES];
  double reply[HEAT_SQUARES];
  double reply_bingo[HEAT_SQUARES];
  double reply_pts[HEAT_SQUARES];
  double total_weight;
  double p_bingo;
  double p_reply_bingo;
  double e_reply_score;
  double e_reply_equity;
  double p_exchange;
  double p_pass;
  double e_reply_winp;
  double vmh_weight;
  double reply_score_hist[HEAT_SCORE_HIST];
} HeatWorker;

static void *heat_worker_run(void *arg) {
  HeatWorker *worker = arg;
  const HeatCensusPrepared *prepared = worker->prepared;
  const HeatRackList *racks = worker->racks;
  const uint64_t number_of_chunks =
      (racks->count + HEAT_CHUNK_RACKS - 1) / HEAT_CHUNK_RACKS;
  HeatRackValues values;
  VmhTurnCache *vmh_cache =
      prepared->vmh != NULL ? vmh_turn_cache_create() : NULL;
  for (uint64_t chunk = (uint64_t)worker->worker_idx; chunk < number_of_chunks;
       chunk += (uint64_t)worker->number_of_workers) {
    const uint64_t end = (chunk + 1) * HEAT_CHUNK_RACKS < racks->count
                             ? (chunk + 1) * HEAT_CHUNK_RACKS
                             : racks->count;
    for (uint64_t rack_idx = chunk * HEAT_CHUNK_RACKS; rack_idx < end;
         rack_idx++) {
      const HeatRack *rack = &racks->racks[rack_idx];
      const double weight = rack->weight;
      heat_eval_rack(prepared, rack->letters, rack->counts,
                     rack->number_of_letters, rack->size, &values);
      worker->total_weight += weight;
      if (vmh_cache != NULL) {
        double best_p;
        if (heat_vmh_rack(prepared, vmh_cache, rack->letters, rack->counts,
                          rack->number_of_letters, rack->size, &best_p)) {
          worker->e_reply_winp += weight * best_p;
          worker->vmh_weight += weight;
        }
      }
      mask_add_weight(worker->any, values.any, weight);
      if (!mask_is_empty(values.bingo)) {
        mask_add_weight(worker->bingo, values.bingo, weight);
        worker->p_bingo += weight;
      }
      Equity equity = 0;
      const uint32_t reply = heat_reply_of(&values, &equity);
      worker->reply_of_rack[rack_idx] = reply;
      worker->e_reply_equity += weight * equity_to_double(equity);
      if (reply == HEAT_REPLY_EXCHANGE) {
        worker->p_exchange += weight;
        worker->reply_score_hist[0] += weight;
      } else if (reply == HEAT_REPLY_PASS) {
        worker->p_pass += weight;
        worker->reply_score_hist[0] += weight;
      } else {
        const HeatEntry *entry = &prepared->entries[reply];
        mask_add_weight(worker->reply, entry->best_mask, weight);
        mask_add_weight(worker->reply_pts, entry->best_mask,
                        weight * equity_to_double(entry->best_score));
        worker->e_reply_score += weight * equity_to_double(entry->best_score);
        int score_bin = equity_to_int(entry->best_score);
        if (score_bin < 0) {
          score_bin = 0;
        } else if (score_bin >= HEAT_SCORE_HIST) {
          score_bin = HEAT_SCORE_HIST - 1;
        }
        worker->reply_score_hist[score_bin] += weight;
        if (prepared->plays[entry->best_play].tiles_played == RACK_SIZE) {
          mask_add_weight(worker->reply_bingo, entry->best_mask, weight);
          worker->p_reply_bingo += weight;
        }
      }
    }
  }
  if (vmh_cache != NULL) {
    vmh_turn_cache_destroy(vmh_cache);
  }
  return NULL;
}

// The move an entry's best play makes: its play, with the entry's blanks on
// the cheapest of their letter's tiles (as the census spells it).
static void heat_entry_move(const HeatCensusPrepared *prepared,
                            const HeatEntry *entry, Move *move) {
  const HeatPlay *play = &prepared->plays[entry->best_play];
  uint8_t tally[MAX_ALPHABET_SIZE] = {0};
  census_lattice_unrank(prepared->shared->lattice, entry->rank, tally);
  int naturals[MAX_ALPHABET_SIZE] = {0};
  for (int tile_idx = 0; tile_idx < play->tiles_played; tile_idx++) {
    naturals[play->ml[tile_idx]]++;
  }
  bool is_blank[RACK_SIZE] = {false};
  for (int ml = 1; ml < prepared->ld_size; ml++) {
    int blanks = naturals[ml] - tally[ml];
    while (blanks-- > 0) {
      int cheapest = -1;
      for (int tile_idx = 0; tile_idx < play->tiles_played; tile_idx++) {
        if (play->ml[tile_idx] != ml || is_blank[tile_idx]) {
          continue;
        }
        if (cheapest < 0 || play->drop[tile_idx] < play->drop[cheapest] ||
            (play->drop[tile_idx] == play->drop[cheapest] &&
             play->col[tile_idx] < play->col[cheapest])) {
          cheapest = tile_idx;
        }
      }
      assert(cheapest >= 0);
      is_blank[cheapest] = true;
    }
  }
  MachineLetter strip[BOARD_DIM];
  for (int col = play->leftstrip; col <= play->rightstrip; col++) {
    strip[col] = PLAYED_THROUGH_MARKER;
  }
  for (int tile_idx = 0; tile_idx < play->tiles_played; tile_idx++) {
    strip[play->col[tile_idx]] = is_blank[tile_idx]
                                     ? get_blanked_machine_letter(
                                           play->ml[tile_idx])
                                     : play->ml[tile_idx];
  }
  move_set_all_except_equity(move, strip, play->leftstrip, play->rightstrip,
                             entry->best_score, play->lane, play->leftstrip,
                             play->tiles_played, play->dir,
                             GAME_EVENT_TILE_PLACEMENT_MOVE);
  if (board_is_dir_vertical(play->dir)) {
    move_set_row_start(move, play->leftstrip);
    move_set_col_start(move, play->lane);
  }
}

static double heat_seconds_since(const struct timespec *start) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (double)(now.tv_sec - start->tv_sec) +
         (double)(now.tv_nsec - start->tv_nsec) / 1e9;
}

void heat_census_run(const HeatCensusArgs *args, HeatCensusResult *result,
                     Game *board_after_game) {
  struct timespec start;
  clock_gettime(CLOCK_MONOTONIC, &start);
  memset(result, 0, sizeof(HeatCensusResult));
  HeatCensusPrepared *prepared = heat_census_prepare(args, board_after_game);
  result->kind = args->kind;
  result->pool_size = prepared->pool_size;
  result->fixed_size = prepared->fixed_size;
  result->rack_size = prepared->fixed_size + prepared->number_to_draw;
  result->bag_after = prepared->bag_after;
  result->exchange_allowed = prepared->exchange_allowed;
  result->leaves_used = prepared->leaves_used;
  result->number_of_plays = prepared->number_of_plays;
  result->number_of_multisets = prepared->number_of_entries;

  HeatRackList racks = {0};
  if (args->sample_racks > 0 && prepared->number_to_draw > 0 &&
      prepared->pool_size > prepared->number_to_draw) {
    heat_sample_racks(prepared, args->sample_racks, args->sample_seed,
                      args->opp_kept_sampler, args->opp_thrown_sampler,
                      &racks);
  } else {
    uint8_t drawn[MAX_ALPHABET_SIZE] = {0};
    heat_enumerate_racks(prepared, 0, prepared->number_to_draw, drawn, 1.0,
                         &racks);
  }
  result->number_of_racks = racks.count;
  uint32_t *reply_of_rack =
      malloc_or_die(sizeof(uint32_t) * (racks.count ? racks.count : 1));

  int number_of_workers = args->number_of_threads;
  const uint64_t number_of_chunks =
      (racks.count + HEAT_CHUNK_RACKS - 1) / HEAT_CHUNK_RACKS;
  if ((uint64_t)number_of_workers > number_of_chunks) {
    number_of_workers = (int)number_of_chunks;
  }
  if (number_of_workers > HEAT_MAX_THREADS) {
    number_of_workers = HEAT_MAX_THREADS;
  }
  if (number_of_workers < 1) {
    number_of_workers = 1;
  }
  HeatWorker *workers =
      calloc_or_die((size_t)number_of_workers, sizeof(HeatWorker));
  for (int worker_idx = 0; worker_idx < number_of_workers; worker_idx++) {
    workers[worker_idx].prepared = prepared;
    workers[worker_idx].racks = &racks;
    workers[worker_idx].reply_of_rack = reply_of_rack;
    workers[worker_idx].worker_idx = worker_idx;
    workers[worker_idx].number_of_workers = number_of_workers;
  }
  census_run_phase(workers, sizeof(HeatWorker), number_of_workers,
                   heat_worker_run);

  // Summed in worker order, so the same on the same number of threads.
  double total = 0;
  for (int worker_idx = 0; worker_idx < number_of_workers; worker_idx++) {
    const HeatWorker *worker = &workers[worker_idx];
    total += worker->total_weight;
    for (int square = 0; square < HEAT_SQUARES; square++) {
      result->any[square] += worker->any[square];
      result->bingo[square] += worker->bingo[square];
      result->reply[square] += worker->reply[square];
      result->reply_bingo[square] += worker->reply_bingo[square];
      result->reply_pts[square] += worker->reply_pts[square];
    }
    result->p_bingo += worker->p_bingo;
    result->p_reply_bingo += worker->p_reply_bingo;
    result->e_reply_score += worker->e_reply_score;
    result->e_reply_equity += worker->e_reply_equity;
    result->p_exchange += worker->p_exchange;
    result->p_pass += worker->p_pass;
    result->e_reply_winp += worker->e_reply_winp;
    result->vmh_scored_weight += worker->vmh_weight;
    for (int bin = 0; bin < HEAT_SCORE_HIST; bin++) {
      result->reply_score_hist[bin] += worker->reply_score_hist[bin];
    }
  }
  result->vmh_scored = prepared->vmh != NULL && result->vmh_scored_weight > 0;
  if (result->vmh_scored_weight > 0) {
    result->e_reply_winp /= result->vmh_scored_weight;
  }
  if (total > 0) {
    result->vmh_scored_weight /= total;
  }
  result->total_weight = total;
  if (total > 0) {
    for (int bin = 0; bin < HEAT_SCORE_HIST; bin++) {
      result->reply_score_hist[bin] /= total;
    }
    for (int square = 0; square < HEAT_SQUARES; square++) {
      result->any[square] /= total;
      result->bingo[square] /= total;
      result->reply[square] /= total;
      result->reply_bingo[square] /= total;
      result->reply_pts[square] /= total;
    }
    result->p_bingo /= total;
    result->p_reply_bingo /= total;
    result->e_reply_score /= total;
    result->e_reply_equity /= total;
    result->p_exchange /= total;
    result->p_pass /= total;
  }

  if (args->summary_only) {
    free(workers);
    free(reply_of_rack);
    free(racks.racks);
    heat_census_prepared_destroy(prepared);
    result->seconds = heat_seconds_since(&start);
    return;
  }
  // The most likely replies, in rack order.
  const uint32_t number_of_entries = prepared->number_of_entries;
  double *entry_weight =
      calloc_or_die((size_t)number_of_entries + 2, sizeof(double));
  for (uint64_t rack_idx = 0; rack_idx < racks.count; rack_idx++) {
    const uint32_t reply = reply_of_rack[rack_idx];
    const uint32_t slot = reply == HEAT_REPLY_EXCHANGE ? number_of_entries
                          : reply == HEAT_REPLY_PASS   ? number_of_entries + 1
                                                       : reply;
    entry_weight[slot] += racks.racks[rack_idx].weight;
  }
  for (int top = 0; top < HEAT_TOP_REPLIES; top++) {
    int64_t best_slot = -1;
    for (uint32_t slot = 0; slot < number_of_entries + 2; slot++) {
      if (entry_weight[slot] > 0 &&
          (best_slot < 0 || entry_weight[slot] > entry_weight[best_slot])) {
        best_slot = slot;
      }
    }
    if (best_slot < 0) {
      break;
    }
    HeatReply *reply = &result->top_replies[result->number_of_top_replies++];
    reply->probability = total > 0 ? entry_weight[best_slot] / total : 0;
    if ((uint32_t)best_slot < number_of_entries) {
      heat_entry_move(prepared, &prepared->entries[best_slot], &reply->move);
    } else if ((uint32_t)best_slot == number_of_entries) {
      move_set_as_pass(&reply->move);
      move_set_type(&reply->move, GAME_EVENT_EXCHANGE);
    } else {
      move_set_as_pass(&reply->move);
    }
    entry_weight[best_slot] = 0;
  }
  free(entry_weight);
  free(workers);
  free(reply_of_rack);
  free(racks.racks);
  heat_census_prepared_destroy(prepared);
  result->seconds = heat_seconds_since(&start);
}

// JSON

static void add_json_map(StringBuilder *sb, const char *name,
                         const double *map) {
  string_builder_add_formatted_string(sb, ",\"%s\":[", name);
  for (int square = 0; square < HEAT_SQUARES; square++) {
    const double rounded = round(map[square] * 1e6) / 1e6;
    string_builder_add_formatted_string(sb, square ? ",%.6g" : "%.6g",
                                        rounded);
  }
  string_builder_add_char(sb, ']');
}

void heat_census_result_add_json(StringBuilder *sb,
                                 const HeatCensusResult *result,
                                 const char *move_label,
                                 const Game *board_after_game) {
  string_builder_add_formatted_string(
      sb, "{\"move\":\"%s\",\"kind\":\"%s\"", move_label,
      result->kind == HEAT_KIND_OPP ? "opp" : "self");
  string_builder_add_formatted_string(
      sb,
      ",\"racks\":%llu,\"rack_size\":%d,\"pool\":%d,\"fixed\":%d,"
      "\"bag_after\":%d,\"exchange_allowed\":%s,\"leaves_used\":%s,"
      "\"plays\":%llu,\"multisets\":%u,\"seconds\":%.3f",
      (unsigned long long)result->number_of_racks, result->rack_size,
      result->pool_size, result->fixed_size, result->bag_after,
      result->exchange_allowed ? "true" : "false",
      result->leaves_used ? "true" : "false",
      (unsigned long long)result->number_of_plays, result->number_of_multisets,
      result->seconds);
  string_builder_add_formatted_string(
      sb,
      ",\"summary\":{\"p_bingo\":%.6f,\"p_reply_bingo\":%.6f,"
      "\"e_reply_score\":%.4f,\"e_reply_equity\":%.4f,\"p_exchange\":%.6f,"
      "\"p_pass\":%.6f}",
      result->p_bingo, result->p_reply_bingo, result->e_reply_score,
      result->e_reply_equity, result->p_exchange, result->p_pass);
  add_json_map(sb, "any", result->any);
  add_json_map(sb, "bingo", result->bingo);
  add_json_map(sb, "reply", result->reply);
  add_json_map(sb, "reply_bingo", result->reply_bingo);
  add_json_map(sb, "reply_pts", result->reply_pts);
  string_builder_add_string(sb, ",\"top_replies\":[");
  const Board *board = game_get_board(board_after_game);
  const LetterDistribution *ld = game_get_ld(board_after_game);
  for (int idx = 0; idx < result->number_of_top_replies; idx++) {
    const HeatReply *reply = &result->top_replies[idx];
    string_builder_add_string(sb, idx ? ",{\"move\":\"" : "{\"move\":\"");
    const game_event_t type = move_get_type(&reply->move);
    if (type == GAME_EVENT_EXCHANGE) {
      string_builder_add_string(sb, "exchange");
    } else if (type == GAME_EVENT_PASS) {
      string_builder_add_string(sb, "pass");
    } else {
      string_builder_add_move(sb, board, &reply->move, ld, false);
    }
    string_builder_add_formatted_string(
        sb, "\",\"score\":%d,\"p\":%.6f}",
        type == GAME_EVENT_TILE_PLACEMENT_MOVE
            ? (int)equity_to_int(move_get_score(&reply->move))
            : 0,
        reply->probability);
  }
  string_builder_add_string(sb, "]}");
}
