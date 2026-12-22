#include "autoplay_solvers.h"

#include "../def/equity_defs.h"
#include "../def/game_defs.h"
#include "../def/game_history_defs.h"
#include "../def/move_defs.h"
#include "../def/thread_control_defs.h"
#include "../ent/autoplay_results.h"
#include "../ent/autoplay_solver_settings.h"
#include "../ent/bag.h"
#include "../ent/endgame_results.h"
#include "../ent/equity.h"
#include "../ent/game.h"
#include "../ent/move.h"
#include "../ent/player.h"
#include "../ent/thread_control.h"
#include "../ent/transposition_table.h"
#include "../compat/ctime.h"
#include "../str/move_string.h"
#include "../util/io_util.h"
#include "../util/string_util.h"
#include "cgp.h"
#include "endgame.h"
#include "move_gen.h"
#include "peg.h"
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
  // Capacity of the list an endgame move's static equity is looked up in. An
  // endgame position has far fewer plays than this; a play not found keeps
  // its score as its equity.
  AUTOPLAY_SOLVER_EQUITY_LIST_CAP = 16384,
};

// The most threads a solve has been given since the last reset; see
// autoplay_solver_get_max_num_threads.
static atomic_int max_solve_num_threads = 0;

int autoplay_solver_get_max_num_threads(void) {
  return atomic_load(&max_solve_num_threads);
}

void autoplay_solver_reset_max_num_threads(void) {
  atomic_store(&max_solve_num_threads, 0);
}

static void autoplay_solver_note_num_threads(int num_threads) {
  int seen = atomic_load(&max_solve_num_threads);
  while (num_threads > seen &&
         !atomic_compare_exchange_weak(&max_solve_num_threads, &seen,
                                       num_threads)) {
  }
}

// Whether the run the solve belongs to was asked to stop: by the user, or by
// a contribute task's time limit.
static bool autoplay_solver_stopped(ThreadControl *run_thread_control) {
  return run_thread_control != NULL &&
         thread_control_get_status(run_thread_control) ==
             THREAD_CONTROL_STATUS_USER_INTERRUPT;
}

// The solve's own thread control, which the solver sets and reads as it
// likes, linked to the run's so a stop of the run stops the solve.
static ThreadControl *
autoplay_solver_thread_control_create(ThreadControl *run_thread_control) {
  ThreadControl *thread_control = thread_control_create();
  thread_control_set_status(thread_control, THREAD_CONTROL_STATUS_STARTED);
  thread_control_set_parent(thread_control, run_thread_control);
  return thread_control;
}

struct AutoplaySolverCtx {
  EndgameCtx *endgame_ctx;
  EndgameResults *endgame_results;
  // Scratch for looking up an endgame move's static equity; created on first
  // use, since only a recorded endgame turn needs it.
  MoveList *equity_list;
  Move move;
  SolverRankedPlay *plays;
  int plays_capacity;
  SolverAnalysis analysis;
};

AutoplaySolverCtx *autoplay_solver_ctx_create(void) {
  AutoplaySolverCtx *ctx = calloc_or_die(1, sizeof(AutoplaySolverCtx));
  ctx->endgame_ctx = endgame_ctx_create();
  ctx->endgame_results = endgame_results_create();
  return ctx;
}

void autoplay_solver_ctx_destroy(AutoplaySolverCtx *ctx) {
  if (!ctx) {
    return;
  }
  endgame_ctx_destroy(ctx->endgame_ctx);
  endgame_results_destroy(ctx->endgame_results);
  move_list_destroy(ctx->equity_list);
  free(ctx->plays);
  free(ctx);
}

bool autoplay_solver_applies(const AutoplaySolverSettings *settings,
                             const Game *game) {
  if (!autoplay_solver_settings_solves(settings)) {
    return false;
  }
  const int bag = bag_get_letters(game_get_bag(game));
  return bag == 0 || autoplay_solver_settings_runs_peg(settings, bag);
}

uint64_t autoplay_solver_seed(uint64_t game_seed, int turn_number,
                              int player_index) {
  // splitmix64 over the three, so neighbouring turns and games get unrelated
  // seeds.
  uint64_t z = game_seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(turn_number + 1) +
               0xBF58476D1CE4E5B9ULL * (uint64_t)(player_index + 1);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= z >> 31;
  return z != 0 ? z : 1;
}

static void autoplay_solver_reserve_plays(AutoplaySolverCtx *ctx, int needed) {
  if (needed <= ctx->plays_capacity) {
    return;
  }
  int capacity = ctx->plays_capacity > 0 ? ctx->plays_capacity : 64;
  while (capacity < needed) {
    capacity *= 2;
  }
  ctx->plays =
      realloc_or_die(ctx->plays, sizeof(SolverRankedPlay) * (size_t)capacity);
  ctx->plays_capacity = capacity;
}

static bool moves_are_the_same_play(const Move *a, const Move *b) {
  if (move_get_type(a) != move_get_type(b)) {
    return false;
  }
  if (move_get_type(a) != GAME_EVENT_TILE_PLACEMENT_MOVE) {
    return true;
  }
  if (move_get_row_start(a) != move_get_row_start(b) ||
      move_get_col_start(a) != move_get_col_start(b) ||
      move_get_dir(a) != move_get_dir(b) ||
      move_get_tiles_length(a) != move_get_tiles_length(b)) {
    return false;
  }
  for (int i = 0; i < move_get_tiles_length(a); i++) {
    if (move_get_tile(a, i) != move_get_tile(b, i)) {
      return false;
    }
  }
  return true;
}

// Every play the player on turn has, in ctx->equity_list, ranked by static
// equity: what a PEG solve ranks as its candidates, and where an endgame
// play's static equity is looked up.
static int autoplay_solver_generate_all(AutoplaySolverCtx *ctx, Game *game) {
  if (!ctx->equity_list) {
    ctx->equity_list = move_list_create(AUTOPLAY_SOLVER_EQUITY_LIST_CAP);
  }
  const MoveGenArgs args = {
      .game = game,
      .move_list = ctx->equity_list,
      .move_record_type = MOVE_RECORD_ALL,
      .move_sort_type = MOVE_SORT_EQUITY,
      .override_kwg = NULL,
      .eq_margin_movegen = 0,
      .target_equity = EQUITY_MAX_VALUE,
  };
  generate_moves(&args);
  return move_list_get_count(ctx->equity_list);
}

// An endgame solve hands back a play without its static equity. Looked up in
// a full move generation for the same position, so a recorded endgame play's
// equity means what every other recorded play's does.
static void autoplay_solver_set_static_equity(AutoplaySolverCtx *ctx,
                                              Game *game, Move *move) {
  move_set_equity(move, move_get_score(move));
  if (move_get_type(move) != GAME_EVENT_TILE_PLACEMENT_MOVE) {
    return;
  }
  const int count = autoplay_solver_generate_all(ctx, game);
  for (int i = 0; i < count; i++) {
    const Move *candidate = move_list_get_move(ctx->equity_list, i);
    if (moves_are_the_same_play(candidate, move)) {
      move_set_equity(move, move_get_equity(candidate));
      return;
    }
  }
}

// The mover's spread before this turn, in points.
static double autoplay_solver_current_spread(const Game *game) {
  const int on_turn = game_get_player_on_turn_index(game);
  return equity_to_double(player_get_score(game_get_player(game, on_turn))) -
         equity_to_double(player_get_score(game_get_player(game, 1 - on_turn)));
}

static const Move *autoplay_solver_solve_endgame(
    AutoplaySolverCtx *ctx, const AutoplaySolverSettings *settings, Game *game,
    TranspositionTable *shared_tt, int num_threads, uint64_t seed,
    ThreadControl *run_thread_control, bool record, ErrorStack *error_stack) {
  ThreadControl *thread_control =
      autoplay_solver_thread_control_create(run_thread_control);
  EndgameArgs endgame_args;
  endgame_args_fill(
      thread_control, game, /*tt_fraction_of_mem=*/0.0, settings->endgame_plies,
      DEFAULT_INITIAL_SMALL_MOVE_ARENA_SIZE, num_threads,
      /*use_heuristics=*/true, /*num_top_moves=*/1,
      /*per_ply_callback=*/NULL, /*per_ply_callback_data=*/NULL,
      /*before_search_callback=*/NULL, /*before_search_callback_data=*/NULL,
      /*per_root_move_callback=*/NULL, /*per_root_move_callback_data=*/NULL,
      DUAL_LEXICON_MODE_IGNORANT, /*forced_pass_bypass=*/true,
      /*incremental_movegen=*/true, settings->disable_best_reply_shortcuts,
      /*enable_pv_display=*/false,
      // No time limit: the depth bounds the work (see
      // AutoplaySolverSettings).
      /*soft_time_limit=*/0.0, /*hard_time_limit=*/0.0,
      // Move selection, not outcome labelling: never stop on sign stability.
      /*sign_stable_k=*/0, seed,
      /*skip_word_pruning=*/false, shared_tt, /*max_workers=*/0,
      /*first_win=*/false, /*first_win_fallback_moves=*/0,
      /*use_initial_window=*/false, /*initial_alpha=*/0, /*initial_beta=*/0,
      /*external_deadline_ns=*/0, /*actual_move=*/NULL, &endgame_args);
  endgame_solve(&ctx->endgame_ctx, &endgame_args, ctx->endgame_results,
                error_stack);
  thread_control_destroy(thread_control);
  if (!error_stack_is_empty(error_stack) ||
      autoplay_solver_stopped(run_thread_control)) {
    return NULL;
  }
  const PVLine *pv_line =
      endgame_results_get_pvline(ctx->endgame_results, ENDGAME_RESULT_BEST);
  if (pv_line->num_moves == 0) {
    // A movegen budget spent before the first depth finished chose nothing,
    // and that is the budget's doing, not a failure: see
    // autoplay_solver_solve.
    if (gen_movegen_budget_spent()) {
      return NULL;
    }
    error_stack_push(error_stack, ERROR_STATUS_AUTOPLAY_SOLVER_NO_MOVE,
                     string_duplicate("the endgame solve chose no move"));
    return NULL;
  }
  small_move_to_move(&ctx->move, &pv_line->moves[0], game_get_board(game));
  if (record) {
    autoplay_solver_set_static_equity(ctx, game, &ctx->move);
    int depth = 0;
    int root_moves_completed = 0;
    int root_moves_total = 0;
    int ply2_completed = 0;
    int ply2_total = 0;
    endgame_ctx_get_progress(ctx->endgame_ctx, &depth, &root_moves_completed,
                             &root_moves_total, &ply2_completed, &ply2_total);
    autoplay_solver_reserve_plays(ctx, 1);
    SolverRankedPlay *play = &ctx->plays[0];
    play->move = ctx->move;
    play->has_win_percentage = false;
    play->win_percentage = 0.0;
    // The solve's value is the spread the rest of the game nets the mover, so
    // the projected final spread is that on top of the spread now.
    play->mean_spread = autoplay_solver_current_spread(game) +
                        (double)endgame_results_get_value(ctx->endgame_results,
                                                          ENDGAME_RESULT_BEST);
    play->fidelity_plies =
        endgame_results_get_depth(ctx->endgame_results, ENDGAME_RESULT_BEST);
    ctx->analysis = (SolverAnalysis){
        .type = POSITION_ANALYSIS_ENDGAME,
        .num_moves = root_moves_total > 0 ? root_moves_total : 1,
        .plays = ctx->plays,
        .num_plays = 1,
    };
  }
  return &ctx->move;
}

static void autoplay_solver_add_peg_play(AutoplaySolverCtx *ctx, int index,
                                         const PegRankedCand *cand,
                                         int fidelity) {
  SolverRankedPlay *play = &ctx->plays[index];
  play->move = cand->move;
  play->has_win_percentage = true;
  play->win_percentage = cand->win_pct * 100.0;
  play->mean_spread = cand->mean_spread;
  play->fidelity_plies = fidelity;
}

// PEG's graded ranking lists its tiers shallowest first, each best first, so
// the best-first ranking is the tiers in reverse with each kept in order. It
// holds only the plays a halving stage kept; the plays ranked at all are every
// play the position has, which is what PEG's greedy seed scores.
static void autoplay_solver_record_peg(AutoplaySolverCtx *ctx, Game *game,
                                       const PegResult *result) {
  int num_plays = 0;
  if (result->n_graded > 0) {
    autoplay_solver_reserve_plays(ctx, result->n_graded);
    int tier_end = result->n_graded;
    while (tier_end > 0) {
      const int fidelity = result->graded_fidelity[tier_end - 1];
      int tier_start = tier_end - 1;
      while (tier_start > 0 &&
             result->graded_fidelity[tier_start - 1] == fidelity) {
        tier_start--;
      }
      for (int i = tier_start; i < tier_end; i++) {
        autoplay_solver_add_peg_play(ctx, num_plays++, &result->graded_cands[i],
                                     fidelity);
      }
      tier_end = tier_start;
    }
  } else {
    autoplay_solver_reserve_plays(ctx, result->n_top_cands);
    const int fidelity =
        result->last_completed_stage >= 0 && result->n_stage_history > 0
            ? result->stage_history[result->n_stage_history - 1].fidelity_plies
            : 0;
    for (int i = 0; i < result->n_top_cands; i++) {
      autoplay_solver_add_peg_play(ctx, num_plays++, &result->top_cands[i],
                                   fidelity);
    }
  }
  const int num_moves = autoplay_solver_generate_all(ctx, game);
  ctx->analysis = (SolverAnalysis){
      .type = POSITION_ANALYSIS_PEG,
      .num_moves = num_moves > num_plays ? num_moves : num_plays,
      .plays = ctx->plays,
      .num_plays = num_plays,
  };
}

static const Move *autoplay_solver_solve_peg(
    AutoplaySolverCtx *ctx, const AutoplaySolverSettings *settings, Game *game,
    TranspositionTable *shared_tt, int num_threads,
    ThreadControl *run_thread_control, bool record, ErrorStack *error_stack) {
  ThreadControl *thread_control =
      autoplay_solver_thread_control_create(run_thread_control);
  // No time limit by default: the schedule bounds the work.
  // MAGPIE_AUTOPLAY_PEG_SECONDS sets a per-turn budget; PEG then returns the
  // last fully completed stage's ranking (see peg.h).
  double peg_seconds = 0.0;
  const char *peg_seconds_env = getenv("MAGPIE_AUTOPLAY_PEG_SECONDS");
  if (peg_seconds_env != NULL) {
    peg_seconds = atof(peg_seconds_env);
    if (peg_seconds < 0.0) {
      peg_seconds = 0.0;
    }
  }
  PegArgs peg_args;
  peg_args_fill(
      game, thread_control, num_threads, peg_seconds, /*max_stage=*/0,
      /*greedy_seed_only=*/false,
      settings->peg_stage_top_k, settings->peg_num_stages, /*inner_top_k=*/0,
      settings->peg_pessimistic ? PEG_OPP_PESSIMISTIC : PEG_OPP_RATIONAL,
      settings->peg_scenario_stride, settings->peg_nested,
      /*nested_cand_cap=*/0,
      settings->peg_nested ? settings->peg_nested_cand_caps : NULL,
      settings->peg_nested ? settings->peg_nested_num_cand_caps : 0,
      /*nested_stride=*/0,
      settings->peg_nested ? settings->peg_nested_strides : NULL,
      settings->peg_nested ? AUTOPLAY_SOLVER_NUM_NESTED_STRIDES : 0,
      /*nested_emptier_ply_cap=*/0,
      settings->peg_nested ? settings->peg_nested_max_depth : 0,
      /*nested_score_actual=*/false, /*nested_pessimistic=*/false,
      settings->disable_best_reply_shortcuts, /*first_win=*/false,
      /*early_cutoff=*/false, /*opp_rack_known=*/false,
      /*first_win_intermediate=*/false, /*skip_noncutting_stages=*/false,
      /*final_stage_cutoff=*/false,
      /*eval_bag_order=*/NULL,
      /*eval_bag_order_len=*/0, /*limit_tiles_left=*/false,
      /*max_tiles_left=*/0, /*only_moves=*/NULL,
      /*n_only_moves=*/0, /*protect_moves=*/NULL, /*n_protect_moves=*/0,
      /*include_per_scenario=*/false, /*on_stage_start=*/NULL,
      /*on_cand_done=*/NULL, /*on_scenario_done=*/NULL, /*user_data=*/NULL,
      /*poll=*/NULL, shared_tt, /*checkpoint=*/NULL, /*resume=*/false,
      &peg_args);
  PegResult result = {0};
  peg_solve(&peg_args, &result, error_stack);
  thread_control_destroy(thread_control);
  if (error_stack_is_empty(error_stack) &&
      autoplay_solver_stopped(run_thread_control)) {
    peg_result_destroy(&result);
    return NULL;
  }
  if (error_stack_is_empty(error_stack) &&
      (result.n_top_cands == 0 || result.best_win < 0.0)) {
    // As for the endgame: a spent movegen budget chose nothing.
    if (gen_movegen_budget_spent()) {
      peg_result_destroy(&result);
      return NULL;
    }
    error_stack_push(error_stack, ERROR_STATUS_AUTOPLAY_SOLVER_NO_MOVE,
                     string_duplicate("the pre-endgame solve chose no move"));
  }
  if (!error_stack_is_empty(error_stack)) {
    peg_result_destroy(&result);
    return NULL;
  }
  ctx->move = result.best_move;
  if (record) {
    autoplay_solver_record_peg(ctx, game, &result);
  }
  {
    const char *peg_log_env = getenv("MAGPIE_AUTOPLAY_PEG_LOG");
    if (peg_log_env != NULL && atoi(peg_log_env) > 0) {
      printf("peglog: bag %d threads %d seconds %.1f stage %d partial %d "
             "win %.4f\n",
             bag_get_letters(game_get_bag(game)), num_threads,
             ctimer_elapsed_seconds(&result.timer),
             result.last_completed_stage, result.last_stage_partial ? 1 : 0,
             result.best_win);
      fflush(stdout);
    }
  }
  peg_result_destroy(&result);
  return &ctx->move;
}

// ----- PEG time study (MAGPIE_PEG_STUDY) ---------------------------------
//
// One reference solve per position with every candidate's completion logged,
// so the move any shorter budget would have played (the top of the last stage
// finished in time) can be read off afterwards; then a follow-up solve that
// carries the reference best and every stage's top to the deepest fidelity, so
// each of those moves has a value at the reference's own fidelity.

enum { PEG_STUDY_MAX_EVENTS = 200000, PEG_STUDY_MAX_STAGES = 32 };

typedef struct PegStudyEvent {
  int stage;
  double win;
  double spread;
  int64_t ns;
  Move move;
} PegStudyEvent;

typedef struct PegStudyLog {
  PegStudyEvent *events;
  atomic_int n;
  int64_t stage_start_ns[PEG_STUDY_MAX_STAGES];
  int stage_k[PEG_STUDY_MAX_STAGES];
  int stage_plies[PEG_STUDY_MAX_STAGES];
  int max_stage_started;
} PegStudyLog;

static void peg_study_on_stage_start(int stage_idx, int k_cands, int inner_d,
                                     int emptier_plies, void *user_data) {
  (void)inner_d;
  PegStudyLog *log = (PegStudyLog *)user_data;
  if (stage_idx < 0 || stage_idx >= PEG_STUDY_MAX_STAGES) {
    return;
  }
  log->stage_start_ns[stage_idx] = ctimer_monotonic_ns();
  log->stage_k[stage_idx] = k_cands;
  log->stage_plies[stage_idx] = emptier_plies;
  if (stage_idx > log->max_stage_started) {
    log->max_stage_started = stage_idx;
  }
}

static void peg_study_on_cand_done(int stage_idx, int cand_rank,
                                   const Move *cand, double win_pct,
                                   double mean_spread, int scen_done,
                                   int64_t completed_ns, bool reordered,
                                   void *user_data) {
  (void)cand_rank;
  (void)scen_done;
  (void)reordered;
  PegStudyLog *log = (PegStudyLog *)user_data;
  const int i = atomic_fetch_add(&log->n, 1);
  if (i >= PEG_STUDY_MAX_EVENTS) {
    return;
  }
  log->events[i] = (PegStudyEvent){.stage = stage_idx,
                                   .win = win_pct,
                                   .spread = mean_spread,
                                   .ns = completed_ns,
                                   .move = *cand};
}

static void peg_study_fill_args(PegArgs *peg_args, Game *game,
                                ThreadControl *thread_control, int num_threads,
                                double seconds,
                                const AutoplaySolverSettings *settings,
                                TranspositionTable *shared_tt,
                                const Move *const *moves, int n_moves,
                                PegStudyLog *log) {
  peg_args_fill(
      game, thread_control, num_threads, seconds, /*max_stage=*/0,
      /*greedy_seed_only=*/false, settings->peg_stage_top_k,
      settings->peg_num_stages, /*inner_top_k=*/0, PEG_OPP_RATIONAL,
      settings->peg_scenario_stride, settings->peg_nested,
      /*nested_cand_cap=*/0, settings->peg_nested_cand_caps,
      settings->peg_nested_num_cand_caps, /*nested_stride=*/0,
      settings->peg_nested_strides, AUTOPLAY_SOLVER_NUM_NESTED_STRIDES,
      /*nested_emptier_ply_cap=*/0, settings->peg_nested_max_depth,
      /*nested_score_actual=*/false, /*nested_pessimistic=*/false,
      settings->disable_best_reply_shortcuts, /*first_win=*/false,
      /*early_cutoff=*/false, /*opp_rack_known=*/false,
      /*first_win_intermediate=*/false, /*skip_noncutting_stages=*/false,
      /*final_stage_cutoff=*/false, /*eval_bag_order=*/NULL,
      /*eval_bag_order_len=*/0, /*limit_tiles_left=*/false,
      /*max_tiles_left=*/0, moves, n_moves, moves, n_moves,
      /*include_per_scenario=*/false,
      log ? peg_study_on_stage_start : NULL,
      log ? peg_study_on_cand_done : NULL, /*on_scenario_done=*/NULL, log,
      /*poll=*/NULL, shared_tt, /*checkpoint=*/NULL, /*resume=*/false,
      peg_args);
}

static void peg_study_move_string(StringBuilder *sb, const Game *game,
                                  const Move *move) {
  string_builder_clear(sb);
  string_builder_add_move(sb, game_get_board(game), move, game_get_ld(game),
                          false);
}

bool autoplay_solver_peg_study(Game *game, TranspositionTable *shared_tt,
                               int num_threads, double seconds,
                               double followup_seconds, int position_id,
                               FILE *out, Move *best_out,
                               ErrorStack *error_stack) {
  AutoplaySolverSettings settings;
  autoplay_solver_settings_set_defaults(&settings);
  PegStudyLog *log = calloc_or_die(1, sizeof(PegStudyLog));
  log->events = malloc_or_die(sizeof(PegStudyEvent) * PEG_STUDY_MAX_EVENTS);
  atomic_init(&log->n, 0);
  log->max_stage_started = -1;

  // Reference solve.
  ThreadControl *thread_control = autoplay_solver_thread_control_create(NULL);
  PegArgs peg_args;
  peg_study_fill_args(&peg_args, game, thread_control, num_threads, seconds,
                      &settings, shared_tt, NULL, 0, log);
  const int64_t start_ns = ctimer_monotonic_ns();
  PegResult result = {0};
  peg_solve(&peg_args, &result, error_stack);
  thread_control_destroy(thread_control);
  if (!error_stack_is_empty(error_stack) || result.n_top_cands == 0) {
    peg_result_destroy(&result);
    free(log->events);
    free(log);
    return false;
  }
  *best_out = result.best_move;

  StringBuilder *sb = string_builder_create();
  char *cgp = game_get_cgp(game, true);
  fprintf(out, "pos %d bag %d threads %d budget %.1f cgp %s\n", position_id,
          bag_get_letters(game_get_bag(game)), num_threads, seconds, cgp);
  free(cgp);
  for (int s = 0; s <= log->max_stage_started && s < PEG_STUDY_MAX_STAGES;
       s++) {
    fprintf(out, "stage %d %d start %.3f k %d plies %d\n", position_id, s,
            (double)(log->stage_start_ns[s] - start_ns) / 1e9, log->stage_k[s],
            log->stage_plies[s]);
  }
  int n_events = atomic_load(&log->n);
  if (n_events > PEG_STUDY_MAX_EVENTS) {
    n_events = PEG_STUDY_MAX_EVENTS;
  }
  // Every halving-stage completion, and stage 0's best only (it scores every
  // root move). Also each stage's top, for the follow-up solve.
  int stage_top[PEG_STUDY_MAX_STAGES];
  for (int s = 0; s < PEG_STUDY_MAX_STAGES; s++) {
    stage_top[s] = -1;
  }
  int64_t stage0_last_ns = 0;
  int stage0_count = 0;
  for (int i = 0; i < n_events; i++) {
    const PegStudyEvent *e = &log->events[i];
    if (e->stage < 0 || e->stage >= PEG_STUDY_MAX_STAGES) {
      continue;
    }
    if (stage_top[e->stage] < 0 || e->win > log->events[stage_top[e->stage]].win ||
        (e->win == log->events[stage_top[e->stage]].win &&
         e->spread > log->events[stage_top[e->stage]].spread)) {
      stage_top[e->stage] = i;
    }
    if (e->stage == 0) {
      stage0_count++;
      if (e->ns > stage0_last_ns) {
        stage0_last_ns = e->ns;
      }
      continue;
    }
    peg_study_move_string(sb, game, &e->move);
    fprintf(out, "cand %d %d %.3f %.6f %.3f %s\n", position_id, e->stage,
            (double)(e->ns - start_ns) / 1e9, e->win, e->spread,
            string_builder_peek(sb));
  }
  if (stage_top[0] >= 0) {
    const PegStudyEvent *e = &log->events[stage_top[0]];
    peg_study_move_string(sb, game, &e->move);
    fprintf(out, "stage0 %d n %d done %.3f top %.6f %.3f %s\n", position_id,
            stage0_count, (double)(stage0_last_ns - start_ns) / 1e9, e->win,
            e->spread, string_builder_peek(sb));
  }
  peg_study_move_string(sb, game, &result.best_move);
  fprintf(out, "result %d seconds %.3f stage %d partial %d win %.6f spread "
               "%.3f best %s\n",
          position_id, ctimer_elapsed_seconds(&result.timer),
          result.last_completed_stage, result.last_stage_partial ? 1 : 0,
          result.best_win, result.best_spread, string_builder_peek(sb));

  // Follow-up: the reference best and every stage's top, deduplicated by
  // move string, all protected so each reaches the deepest fidelity.
  Move follow_moves[PEG_STUDY_MAX_STAGES + 1];
  const Move *follow_ptrs[PEG_STUDY_MAX_STAGES + 1];
  char *follow_strs[PEG_STUDY_MAX_STAGES + 1];
  int n_follow = 0;
  for (int s = -1; s < PEG_STUDY_MAX_STAGES; s++) {
    const Move *m = NULL;
    if (s < 0) {
      m = &result.best_move;
    } else if (stage_top[s] >= 0) {
      m = &log->events[stage_top[s]].move;
    }
    if (m == NULL) {
      continue;
    }
    peg_study_move_string(sb, game, m);
    bool dup = false;
    for (int j = 0; j < n_follow; j++) {
      if (strings_equal(follow_strs[j], string_builder_peek(sb))) {
        dup = true;
        break;
      }
    }
    if (dup) {
      continue;
    }
    follow_moves[n_follow] = *m;
    follow_strs[n_follow] = string_duplicate(string_builder_peek(sb));
    n_follow++;
  }
  peg_result_destroy(&result);
  for (int j = 0; j < n_follow; j++) {
    follow_ptrs[j] = &follow_moves[j];
  }
  if (n_follow >= 2) {
    ThreadControl *tc2 = autoplay_solver_thread_control_create(NULL);
    PegArgs follow_args;
    peg_study_fill_args(&follow_args, game, tc2, num_threads,
                        followup_seconds, &settings, shared_tt, follow_ptrs,
                        n_follow, NULL);
    PegResult follow = {0};
    peg_solve(&follow_args, &follow, error_stack);
    thread_control_destroy(tc2);
    if (error_stack_is_empty(error_stack)) {
      fprintf(out, "follow %d seconds %.3f stage %d partial %d n %d\n",
              position_id, ctimer_elapsed_seconds(&follow.timer),
              follow.last_completed_stage, follow.last_stage_partial ? 1 : 0,
              follow.n_top_cands);
      for (int j = 0; j < follow.n_top_cands; j++) {
        peg_study_move_string(sb, game, &follow.top_cands[j].move);
        fprintf(out, "fval %d %.6f %.3f %s\n", position_id,
                follow.top_cands[j].win_pct, follow.top_cands[j].mean_spread,
                string_builder_peek(sb));
      }
    }
    peg_result_destroy(&follow);
  } else {
    fprintf(out, "follow %d single\n", position_id);
  }
  for (int j = 0; j < n_follow; j++) {
    free(follow_strs[j]);
  }
  fflush(out);
  string_builder_destroy(sb);
  free(log->events);
  free(log);
  return error_stack_is_empty(error_stack);
}

const Move *autoplay_solver_solve(AutoplaySolverCtx *ctx,
                                  const AutoplaySolverSettings *settings,
                                  Game *game, TranspositionTable *shared_tt,
                                  int num_threads, uint64_t seed,
                                  ThreadControl *run_thread_control,
                                  bool record, ErrorStack *error_stack) {
  ctx->analysis = (SolverAnalysis){0};
  if (num_threads < 1) {
    num_threads = 1;
  }
  if (autoplay_solver_stopped(run_thread_control)) {
    return NULL;
  }
  autoplay_solver_note_num_threads(num_threads);
  if (bag_get_letters(game_get_bag(game)) == 0) {
    return autoplay_solver_solve_endgame(ctx, settings, game, shared_tt,
                                         num_threads, seed, run_thread_control,
                                         record, error_stack);
  }
  return autoplay_solver_solve_peg(ctx, settings, game, shared_tt, num_threads,
                                   run_thread_control, record, error_stack);
}

const SolverAnalysis *
autoplay_solver_get_analysis(const AutoplaySolverCtx *ctx) {
  return &ctx->analysis;
}
