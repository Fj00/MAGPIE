#include "leave_counter.h"

#include "../compat/cpthread.h"
#include "../def/game_history_defs.h"
#include "../def/letter_distribution_defs.h"
#include "../def/move_defs.h"
#include "../def/rack_defs.h"
#include "../ent/bag.h"
#include "../ent/game.h"
#include "../ent/letter_distribution.h"
#include "../ent/move.h"
#include "../ent/player.h"
#include "../ent/rack.h"
#include "../util/io_util.h"
#include "census.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  LEAVE_COUNTER_MAX_BAG = 100,
  LEAVE_COUNTER_TYPES = 2,
};

static cpthread_mutex_t leave_counter_mutex = CPTHREAD_MUTEX_INITIALIZER;
static bool leave_counter_inited = false;
static bool leave_counter_on = false;
static const char *leave_counter_path = NULL;
static CensusLattice *leave_counter_lattice = NULL;
static uint32_t leave_counter_leaves = 0;
static uint32_t *leave_counter_counts = NULL;
// The tiles thrown back by each exchange (1 to RACK_SIZE of them), per bag:
// every multiset of the lattice.
static uint32_t leave_counter_multisets = 0;
static uint32_t *leave_counter_thrown = NULL;
static int leave_counter_ld_size = 0;

static void leave_counter_write(void) {
  FILE *file = fopen(leave_counter_path, "w");
  if (file == NULL) {
    fprintf(stderr, "leave counter: cannot write %s\n", leave_counter_path);
    return;
  }
  fprintf(file, "bag,type,leave,count\n");
  uint64_t total[LEAVE_COUNTER_TYPES] = {0};
  uint64_t rows = 0;
  for (int bag = 0; bag <= LEAVE_COUNTER_MAX_BAG; bag++) {
    for (int type = 0; type < LEAVE_COUNTER_TYPES; type++) {
      const uint32_t *counts =
          &leave_counter_counts[((uint64_t)bag * LEAVE_COUNTER_TYPES + type) *
                                leave_counter_leaves];
      for (uint32_t rank = 0; rank < leave_counter_leaves; rank++) {
        if (counts[rank] == 0) {
          continue;
        }
        uint8_t tally[MAX_ALPHABET_SIZE] = {0};
        census_lattice_unrank(leave_counter_lattice, rank, tally);
        char leave[RACK_SIZE + 1];
        int length = 0;
        for (int ml = 0; ml < leave_counter_ld_size; ml++) {
          for (int count = 0; count < tally[ml]; count++) {
            leave[length++] = ml == BLANK_MACHINE_LETTER ? '?' : (char)('A' + ml - 1);
          }
        }
        leave[length] = '\0';
        fprintf(file, "%d,%s,%s,%u\n", bag, type == 0 ? "play" : "exch", leave,
                counts[rank]);
        total[type] += counts[rank];
        rows++;
      }
    }
  }
  uint64_t thrown_total = 0;
  for (int bag = 0; bag <= LEAVE_COUNTER_MAX_BAG; bag++) {
    const uint32_t *counts =
        &leave_counter_thrown[(uint64_t)bag * leave_counter_multisets];
    for (uint32_t rank = 1; rank < leave_counter_multisets; rank++) {
      if (counts[rank] == 0) {
        continue;
      }
      uint8_t tally[MAX_ALPHABET_SIZE] = {0};
      census_lattice_unrank(leave_counter_lattice, rank, tally);
      char tiles[RACK_SIZE + 1];
      int length = 0;
      for (int ml = 0; ml < leave_counter_ld_size; ml++) {
        for (int count = 0; count < tally[ml]; count++) {
          tiles[length++] =
              ml == BLANK_MACHINE_LETTER ? '?' : (char)('A' + ml - 1);
        }
      }
      tiles[length] = '\0';
      fprintf(file, "%d,thrown,%s,%u\n", bag, tiles, counts[rank]);
      thrown_total += counts[rank];
      rows++;
    }
  }
  fclose(file);
  printf("leave counter: wrote %llu rows to %s (%llu plays, %llu exchanges, "
         "%llu thrown sets)\n",
         (unsigned long long)rows, leave_counter_path,
         (unsigned long long)total[0], (unsigned long long)total[1],
         (unsigned long long)thrown_total);
  fflush(stdout);
}

static void leave_counter_init(const Game *game) {
  cpthread_mutex_lock(&leave_counter_mutex);
  if (!leave_counter_inited) {
    const char *path = getenv("MAGPIE_LEAVE_COUNT_OUT");
    if (path && path[0]) {
      leave_counter_ld_size = ld_get_size(game_get_ld(game));
      if (leave_counter_ld_size != 27) {
        log_fatal("leave counter: English only");
      }
      ErrorStack *error_stack = error_stack_create();
      leave_counter_lattice = census_lattice_create(leave_counter_ld_size,
                                                    RACK_SIZE, error_stack);
      error_stack_destroy(error_stack);
      if (leave_counter_lattice == NULL) {
        log_fatal("leave counter: no lattice");
      }
      // Leaves have at most RACK_SIZE - 1 tiles: the ranks below the full
      // racks.
      leave_counter_leaves =
          census_lattice_get_size_start(leave_counter_lattice, RACK_SIZE);
      leave_counter_counts = calloc_or_die(
          (size_t)(LEAVE_COUNTER_MAX_BAG + 1) * LEAVE_COUNTER_TYPES *
              leave_counter_leaves,
          sizeof(uint32_t));
      leave_counter_multisets = census_lattice_get_size(leave_counter_lattice);
      leave_counter_thrown = calloc_or_die(
          (size_t)(LEAVE_COUNTER_MAX_BAG + 1) * leave_counter_multisets,
          sizeof(uint32_t));
      leave_counter_path = path;
      leave_counter_on = true;
      printf("leave counter: ON, writing %s at exit (%u leaves)\n", path,
             leave_counter_leaves);
      fflush(stdout);
      atexit(leave_counter_write);
    }
    leave_counter_inited = true;
  }
  cpthread_mutex_unlock(&leave_counter_mutex);
}

void leave_counter_record(const Game *game, const Move *move) {
  if (!leave_counter_inited) {
    leave_counter_init(game);
  }
  if (!leave_counter_on) {
    return;
  }
  const game_event_t type = move_get_type(move);
  int type_idx;
  if (type == GAME_EVENT_TILE_PLACEMENT_MOVE) {
    type_idx = 0;
  } else if (type == GAME_EVENT_EXCHANGE) {
    type_idx = 1;
  } else {
    return;
  }
  const int mover = game_get_player_on_turn_index(game);
  const Rack *rack = player_get_rack(game_get_player(game, mover));
  uint8_t tally[MAX_ALPHABET_SIZE] = {0};
  for (int ml = 0; ml < leave_counter_ld_size; ml++) {
    tally[ml] = (uint8_t)rack_get_letter(rack, (MachineLetter)ml);
  }
  if (type_idx == 0) {
    for (int idx = 0; idx < move_get_tiles_length(move); idx++) {
      const MachineLetter ml = move_get_tile(move, idx);
      if (ml == PLAYED_THROUGH_MARKER) {
        continue;
      }
      tally[get_is_blanked(ml) ? BLANK_MACHINE_LETTER : ml]--;
    }
  } else {
    uint8_t thrown[MAX_ALPHABET_SIZE] = {0};
    for (int idx = 0; idx < move_get_tiles_played(move); idx++) {
      tally[move_get_tile(move, idx)]--;
      thrown[move_get_tile(move, idx)]++;
    }
    int thrown_bag = bag_get_letters(game_get_bag(game)) +
                     rack_get_total_letters(
                         player_get_rack(game_get_player(game, 1 - mover)));
    if (thrown_bag > LEAVE_COUNTER_MAX_BAG) {
      thrown_bag = LEAVE_COUNTER_MAX_BAG;
    }
    __atomic_fetch_add(
        &leave_counter_thrown[(uint64_t)thrown_bag * leave_counter_multisets +
                              census_lattice_rank(leave_counter_lattice,
                                                  thrown)],
        1, __ATOMIC_RELAXED);
  }
  int size = 0;
  for (int ml = 0; ml < leave_counter_ld_size; ml++) {
    size += tally[ml];
  }
  if (size >= RACK_SIZE) {
    return;
  }
  int bag = bag_get_letters(game_get_bag(game)) +
            rack_get_total_letters(
                player_get_rack(game_get_player(game, 1 - mover)));
  if (bag > LEAVE_COUNTER_MAX_BAG) {
    bag = LEAVE_COUNTER_MAX_BAG;
  }
  const uint32_t rank = census_lattice_rank(leave_counter_lattice, tally);
  __atomic_fetch_add(
      &leave_counter_counts[((uint64_t)bag * LEAVE_COUNTER_TYPES + type_idx) *
                                leave_counter_leaves +
                            rank],
      1, __ATOMIC_RELAXED);
}
