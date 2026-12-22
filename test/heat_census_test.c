#include "heat_census_test.h"

#include "../src/def/board_defs.h"
#include "../src/def/equity_defs.h"
#include "../src/def/game_history_defs.h"
#include "../src/def/letter_distribution_defs.h"
#include "../src/def/move_defs.h"
#include "../src/def/rack_defs.h"
#include "../src/ent/bag.h"
#include "../src/ent/board.h"
#include "../src/ent/equity.h"
#include "../src/ent/game.h"
#include "../src/ent/letter_distribution.h"
#include "../src/ent/move.h"
#include "../src/ent/player.h"
#include "../src/ent/rack.h"
#include "../src/impl/census_play_scores.h"
#include "../src/impl/config.h"
#include "../src/impl/heat_census.h"
#include "../src/impl/move_gen.h"
#include "../src/util/io_util.h"
#include "../src/util/string_util.h"
#include "test_constants.h"
#include "test_util.h"
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  HEAT_TEST_MOVE_LIST_CAPACITY = 400000,
  HEAT_TEST_RACKS = 300,
};

// The test_constants positions, in CSW24: the dictionary and leaves the
// heat maps are used with.
#define HEAT_DOUG_V_EMELY_CGP                                                  \
  "15/15/15/15/15/15/15/3WINDY7/15/15/15/15/15/15/15 ADEEGIL/AEILOUY 0/32 0 "  \
  "-lex CSW24;"
#define HEAT_VS_ANDY_CGP                                                       \
  "12T2/11JOB1/11ORE1/B10LIDO/AEGISES1MAUT2R/G5THEW4I/N4ZA2LIFT1g/I5GYP5I/"    \
  "O13N/7DRUtHERS/7A1MOOL2/7C3EF2/7I7/7T7/7E7 UV/DENQRUW 277/240 0 -lex "      \
  "CSW24;"

static uint64_t heat_test_rng = 0x9E3779B97F4A7C15ULL;

static uint32_t heat_test_next(uint32_t bound) {
  heat_test_rng = heat_test_rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return (uint32_t)((heat_test_rng >> 33) % bound);
}

static void mask_set_square(uint64_t *mask, int row, int col) {
  const int square = row * BOARD_DIM + col;
  mask[square >> 6] |= (uint64_t)1 << (square & 63);
}

// The squares a tile placement puts new tiles on.
static void move_mask(const Move *move, uint64_t *mask) {
  memset(mask, 0, sizeof(uint64_t) * HEAT_MASK_WORDS);
  const int row = move_get_row_start(move);
  const int col = move_get_col_start(move);
  const bool vertical = board_is_dir_vertical(move_get_dir(move));
  for (int idx = 0; idx < move_get_tiles_length(move); idx++) {
    if (move_get_tile(move, idx) == PLAYED_THROUGH_MARKER) {
      continue;
    }
    mask_set_square(mask, vertical ? row + idx : row,
                    vertical ? col : col + idx);
  }
}

static bool masks_equal(const uint64_t *a, const uint64_t *b) {
  return memcmp(a, b, sizeof(uint64_t) * HEAT_MASK_WORDS) == 0;
}

// The pool and fixed tiles the census draws racks from, rebuilt as the
// census does (letter distribution less the board and the mover's rack;
// fixed = the mover's leave for self).
static void heat_test_rack_parts(const Game *game, const Move *candidate,
                                 heat_kind_t kind, uint8_t *pool,
                                 uint8_t *fixed, int *number_to_draw) {
  const int ld_size = ld_get_size(game_get_ld(game));
  const int mover = game_get_player_on_turn_index(game);
  const Rack *rack = player_get_rack(game_get_player(game, mover));
  census_get_unseen_tally(game, pool);
  memset(fixed, 0, MAX_ALPHABET_SIZE);
  int unseen_size = 0;
  for (int ml = 0; ml < ld_size; ml++) {
    pool[ml] = (uint8_t)(pool[ml] - rack_get_letter(rack, (MachineLetter)ml));
    unseen_size += pool[ml];
    fixed[ml] = (uint8_t)rack_get_letter(rack, (MachineLetter)ml);
  }
  int used = 0;
  if (candidate != NULL) {
    if (move_get_type(candidate) == GAME_EVENT_TILE_PLACEMENT_MOVE) {
      for (int idx = 0; idx < move_get_tiles_length(candidate); idx++) {
        const MachineLetter ml = move_get_tile(candidate, idx);
        if (ml != PLAYED_THROUGH_MARKER) {
          fixed[get_is_blanked(ml) ? BLANK_MACHINE_LETTER : ml]--;
          used++;
        }
      }
    } else if (move_get_type(candidate) == GAME_EVENT_EXCHANGE) {
      for (int idx = 0; idx < move_get_tiles_played(candidate); idx++) {
        fixed[move_get_tile(candidate, idx)]--;
        used++;
      }
    }
  }
  const int bag_before = unseen_size > RACK_SIZE ? unseen_size - RACK_SIZE : 0;
  if (kind == HEAT_KIND_OPP) {
    memset(fixed, 0, MAX_ALPHABET_SIZE);
    *number_to_draw = unseen_size < RACK_SIZE ? unseen_size : RACK_SIZE;
  } else {
    *number_to_draw =
        candidate == NULL ? 0 : (used < bag_before ? used : bag_before);
  }
}

// For sampled racks, the census's per-rack values equal those of
// generate_moves run with the rack on the board after the candidate.
static void assert_heat_matches_movegen(const Game *game, const Move *candidate,
                                        heat_kind_t kind,
                                        const HeatCensusShared *shared,
                                        MoveList *move_list) {
  const HeatCensusArgs args = {.game = game,
                               .candidate = candidate,
                               .kind = kind,
                               .number_of_threads = 1,
                               .shared = shared};
  Game *after = game_duplicate(game);
  HeatCensusPrepared *prepared = heat_census_prepare(&args, after);
  const int mover = game_get_player_on_turn_index(game);
  const int searcher = kind == HEAT_KIND_OPP ? 1 - mover : mover;
  Game *brute = game_duplicate(after);
  game_set_player_on_turn_index(brute, searcher);
  const int ld_size = ld_get_size(game_get_ld(game));

  uint8_t pool[MAX_ALPHABET_SIZE];
  uint8_t fixed[MAX_ALPHABET_SIZE];
  int number_to_draw = 0;
  heat_test_rack_parts(game, candidate, kind, pool, fixed, &number_to_draw);
  const bool exchanges_legal_in_brute =
      bag_get_letters(game_get_bag(brute)) >= RACK_SIZE;

  int compared_replies = 0;
  for (int sample = 0; sample < HEAT_TEST_RACKS; sample++) {
    uint8_t tally[MAX_ALPHABET_SIZE];
    memcpy(tally, fixed, MAX_ALPHABET_SIZE);
    uint8_t left[MAX_ALPHABET_SIZE];
    memcpy(left, pool, MAX_ALPHABET_SIZE);
    int left_total = 0;
    for (int ml = 0; ml < ld_size; ml++) {
      left_total += left[ml];
    }
    for (int draw = 0; draw < number_to_draw; draw++) {
      uint32_t pick = heat_test_next((uint32_t)left_total);
      int ml = 0;
      while (pick >= left[ml]) {
        pick -= left[ml];
        ml++;
      }
      left[ml]--;
      left_total--;
      tally[ml]++;
    }
    Rack *rack = player_get_rack(game_get_player(brute, searcher));
    rack_set_dist_size_and_reset(rack, ld_size);
    for (int ml = 0; ml < ld_size; ml++) {
      for (int count = 0; count < tally[ml]; count++) {
        rack_add_letter(rack, (MachineLetter)ml);
      }
    }
    const MoveGenArgs gen_args = {
        .game = brute,
        .move_list = move_list,
        .move_record_type = MOVE_RECORD_ALL,
        .move_sort_type = MOVE_SORT_EQUITY,
        .target_equity = EQUITY_MAX_VALUE,
    };
    generate_moves(&gen_args);
    assert(move_list_get_count(move_list) < HEAT_TEST_MOVE_LIST_CAPACITY);

    uint64_t any[HEAT_MASK_WORDS] = {0};
    uint64_t bingo[HEAT_MASK_WORDS] = {0};
    uint64_t mask[HEAT_MASK_WORDS];
    bool has_best = false;
    Equity best = 0;
    for (int move_idx = 0; move_idx < move_list_get_count(move_list);
         move_idx++) {
      const Move *move = move_list_get_move(move_list, move_idx);
      const game_event_t type = move_get_type(move);
      if (type == GAME_EVENT_PASS) {
        continue;
      }
      if (type == GAME_EVENT_TILE_PLACEMENT_MOVE) {
        move_mask(move, mask);
        for (int word = 0; word < HEAT_MASK_WORDS; word++) {
          any[word] |= mask[word];
          if (move_get_tiles_played(move) == RACK_SIZE) {
            bingo[word] |= mask[word];
          }
        }
      } else if (!exchanges_legal_in_brute) {
        continue;
      }
      if (!has_best || move_get_equity(move) > best) {
        has_best = true;
        best = move_get_equity(move);
      }
    }

    uint64_t heat_any[HEAT_MASK_WORDS];
    uint64_t heat_bingo[HEAT_MASK_WORDS];
    uint64_t heat_reply[HEAT_MASK_WORDS];
    Equity heat_best = 0;
    bool heat_reply_is_play = false;
    bool heat_has_play = false;
    heat_census_rack_values(prepared, tally, heat_any, heat_bingo, heat_reply,
                            &heat_best, &heat_reply_is_play, &heat_has_play);
    assert(masks_equal(any, heat_any));
    assert(masks_equal(bingo, heat_bingo));
    if (!has_best) {
      assert(!heat_reply_is_play);
      continue;
    }
    assert(heat_best == best);
    // The best reply's squares, when only one placement reaches the best.
    int placements_at_best = 0;
    bool exchange_at_best = false;
    uint64_t best_mask[HEAT_MASK_WORDS] = {0};
    for (int move_idx = 0; move_idx < move_list_get_count(move_list);
         move_idx++) {
      const Move *move = move_list_get_move(move_list, move_idx);
      if (move_get_equity(move) != best) {
        continue;
      }
      if (move_get_type(move) == GAME_EVENT_TILE_PLACEMENT_MOVE) {
        move_mask(move, mask);
        if (placements_at_best == 0 || !masks_equal(mask, best_mask)) {
          placements_at_best++;
          memcpy(best_mask, mask, sizeof(mask));
        }
      } else if (move_get_type(move) == GAME_EVENT_EXCHANGE &&
                 exchanges_legal_in_brute) {
        exchange_at_best = true;
      }
    }
    if (placements_at_best == 1 && !exchange_at_best) {
      assert(heat_reply_is_play);
      assert(masks_equal(best_mask, heat_reply));
      compared_replies++;
    } else if (placements_at_best == 0) {
      assert(!heat_reply_is_play);
    }
  }
  printf("heat census: kind %s, %d racks, %d unique best replies compared\n",
         kind == HEAT_KIND_OPP ? "opp" : "self", HEAT_TEST_RACKS,
         compared_replies);
  assert(compared_replies > HEAT_TEST_RACKS / 2);
  game_destroy(brute);
  heat_census_prepared_destroy(prepared);
  game_destroy(after);
}

// The mover's top move by equity, and an exchange of their first two tiles.
static void heat_test_candidates(Game *game, MoveList *move_list, Move *top,
                                 Move *exchange, bool *has_exchange) {
  const MoveGenArgs gen_args = {
      .game = game,
      .move_list = move_list,
      .move_record_type = MOVE_RECORD_ALL,
      .move_sort_type = MOVE_SORT_EQUITY,
      .target_equity = EQUITY_MAX_VALUE,
  };
  generate_moves(&gen_args);
  move_list_sort_moves(move_list);
  *has_exchange = false;
  bool has_top = false;
  for (int move_idx = 0; move_idx < move_list_get_count(move_list);
       move_idx++) {
    const Move *move = move_list_get_move(move_list, move_idx);
    if (!has_top && move_get_type(move) == GAME_EVENT_TILE_PLACEMENT_MOVE) {
      move_copy(top, move);
      has_top = true;
    }
    if (!*has_exchange && move_get_type(move) == GAME_EVENT_EXCHANGE &&
        move_get_tiles_played(move) == 2) {
      move_copy(exchange, move);
      *has_exchange = true;
    }
  }
  assert(has_top);
}

static void heat_test_position(Game *game, const HeatCensusShared *shared,
                               MoveList *move_list) {
  Move top;
  Move exchange;
  bool has_exchange = false;
  heat_test_candidates(game, move_list, &top, &exchange, &has_exchange);
  for (int kind_idx = 0; kind_idx < 2; kind_idx++) {
    const heat_kind_t kind = kind_idx == 0 ? HEAT_KIND_OPP : HEAT_KIND_SELF;
    assert_heat_matches_movegen(game, NULL, kind, shared, move_list);
    assert_heat_matches_movegen(game, &top, kind, shared, move_list);
    if (has_exchange) {
      assert_heat_matches_movegen(game, &exchange, kind, shared, move_list);
    }
  }
}

// The command: one JSON line per move and kind.
static void test_poolheat_command(void) {
  Config *config = config_create_or_die("set -lex CSW24 -threads 4");
  load_and_exec_config_or_die(config, "cgp " HEAT_DOUG_V_EMELY_CGP);
  ErrorStack *error_stack = error_stack_create();
  config_load_command(config, "poolheat both -", error_stack);
  assert(error_stack_is_empty(error_stack));
  char *output = NULL;
  config_run_str_api_command(config, error_stack, &output);
  assert(error_stack_is_empty(error_stack));
  int lines = 0;
  for (const char *ch = output; *ch; ch++) {
    lines += *ch == '\n';
  }
  assert(lines == 2);
  assert(strstr(output, "\"kind\":\"opp\"") != NULL);
  assert(strstr(output, "\"kind\":\"self\"") != NULL);
  free(output);
  config_load_command(config, "poolheat sideways", error_stack);
  assert(error_stack_is_empty(error_stack));
  output = NULL;
  config_run_str_api_command(config, error_stack, &output);
  assert(error_stack_top(error_stack) == ERROR_STATUS_HEATMAP_BAD_KIND);
  free(output);
  error_stack_destroy(error_stack);
  config_destroy(config);
}

// With HEAT_PRIOR_CSV set (the leave_counts_1B.csv table): the opponent's
// racks skewed by what they kept are better than uniform ones (higher
// expected best reply), after a play and after an exchange. The mover's
// expected best next play (draws from what that leaves in the bag, the
// exchange's thrown tiles included) is printed: early in the game it barely
// moves.
static void test_heat_prior_direction(Game *game, const HeatCensusShared *shared) {
  const char *path = getenv("HEAT_PRIOR_CSV");
  if (path == NULL || path[0] == '\0') {
    printf("heat prior: HEAT_PRIOR_CSV not set, skipped\n");
    return;
  }
  ErrorStack *error_stack = error_stack_create();
  HeatLeavePrior *prior = heat_leave_prior_load(
      path, game_get_ld(game), heat_census_shared_get_lattice(shared),
      error_stack);
  assert(prior != NULL);
  error_stack_destroy(error_stack);
  const int ld_size = ld_get_size(game_get_ld(game));
  const int mover = game_get_player_on_turn_index(game);
  const Rack *rack = player_get_rack(game_get_player(game, mover));
  uint8_t pool[MAX_ALPHABET_SIZE] = {0};
  census_get_unseen_tally(game, pool);
  int unseen = 0;
  for (int ml = 0; ml < ld_size; ml++) {
    pool[ml] = (uint8_t)(pool[ml] - rack_get_letter(rack, (MachineLetter)ml));
    unseen += pool[ml];
  }
  // The mover's top move, as the candidate.
  MoveList *move_list = move_list_create(1);
  const MoveGenArgs gen_args = {.game = game,
                                .move_list = move_list,
                                .move_record_type = MOVE_RECORD_BEST,
                                .move_sort_type = MOVE_SORT_EQUITY,
                                .target_equity = EQUITY_MAX_VALUE};
  generate_moves(&gen_args);
  const Move *top = move_list_get_move(move_list, 0);
  // After an opponent's 3-tile play (kept 4), and after an exchange of 4
  // (kept 3, threw 4).
  HeatKeptSampler *after_play =
      heat_kept_sampler_create(prior, pool, 4, unseen + 3, false);
  HeatKeptSampler *after_exch_kept =
      heat_kept_sampler_create(prior, pool, 3, unseen, true);
  HeatKeptSampler *after_exch_thrown =
      heat_thrown_sampler_create(prior, pool, 4, unseen);
  assert(after_play && after_exch_kept && after_exch_thrown);
  HeatCensusResult *result = malloc_or_die(sizeof(HeatCensusResult));
  double values[3][2];
  const HeatKeptSampler *kepts[3] = {NULL, after_play, after_exch_kept};
  const HeatKeptSampler *throwns[3] = {NULL, NULL, after_exch_thrown};
  for (int model = 0; model < 3; model++) {
    for (int kind_idx = 0; kind_idx < 2; kind_idx++) {
      const HeatCensusArgs args = {
          .game = game,
          .candidate = top,
          .kind = kind_idx == 0 ? HEAT_KIND_OPP : HEAT_KIND_SELF,
          .number_of_threads = 8,
          .shared = shared,
          .sample_racks = 20000,
          .sample_seed = 12345,
          .summary_only = true,
          .opp_kept_sampler = kepts[model],
          .opp_thrown_sampler = throwns[model]};
      heat_census_run(&args, result, NULL);
      values[model][kind_idx] = result->e_reply_score;
    }
  }
  printf("heat prior: E[opp best reply score] uniform %.2f, after play %.2f, "
         "after exchange %.2f\n",
         values[0][0], values[1][0], values[2][0]);
  printf("heat prior: E[own best next score]   uniform %.2f, after play %.2f, "
         "after exchange %.2f\n",
         values[0][1], values[1][1], values[2][1]);
  // The opponent's racks get better. The mover's draws barely change early
  // in the game (a 3-4 tile leave out of ~88 unseen hardly moves the bag),
  // so those are printed, not asserted.
  assert(values[1][0] > values[0][0]);
  assert(values[2][0] > values[0][0]);
  free(result);
  heat_kept_sampler_destroy(after_play);
  heat_kept_sampler_destroy(after_exch_kept);
  heat_kept_sampler_destroy(after_exch_thrown);
  move_list_destroy(move_list);
  heat_leave_prior_destroy(prior);
}

void test_heat_census(void) {
  if (BOARD_DIM != 15) {
    return;
  }
  Config *config = config_create_or_die("set -lex CSW24");
  Game *game = config_game_create(config);
  MoveList *move_list = move_list_create(HEAT_TEST_MOVE_LIST_CAPACITY);
  ErrorStack *error_stack = error_stack_create();
  HeatCensusShared *shared = heat_census_shared_create(game, error_stack);
  assert(shared != NULL);
  load_cgp_or_die(game, HEAT_DOUG_V_EMELY_CGP);
  heat_test_position(game, shared, move_list);
  test_heat_prior_direction(game, shared);
  load_cgp_or_die(game, HEAT_VS_ANDY_CGP);
  heat_test_position(game, shared, move_list);
  heat_census_shared_destroy(shared);
  error_stack_destroy(error_stack);
  move_list_destroy(move_list);
  game_destroy(game);
  config_destroy(config);
  test_poolheat_command();
}
