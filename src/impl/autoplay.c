
#include "autoplay.h"

#include "../compat/cpthread.h"
#include "../compat/cpthread_defs.h"
#include "../compat/ctime.h"
#include "../compat/memory_info.h"
#include "../def/autoplay_defs.h"
#include "../def/equity_defs.h"
#include "../def/game_defs.h"
#include "../def/game_history_defs.h"
#include "../def/letter_distribution_defs.h"
#include "../def/pat_defs.h"
#include "../def/players_data_defs.h"
#include "../def/rack_defs.h"
#include "../def/thread_control_defs.h"
#include "../ent/autoplay_results.h"
#include "../ent/autoplay_solver_settings.h"
#include "../ent/bag.h"
#include "../ent/board.h"
#include "../ent/checkpoint.h"
#include "../ent/cross_set_cache.h"
#include "../ent/data_filepaths.h"
#include "../ent/endgame_results.h"
#include "../ent/equity.h"
#include "../ent/force_table.h"
#include "../ent/static_leaves.h"
#include "endgame.h"
#include "../ent/vmodel.h"
#include "../ent/vmodel_features.h"
#include "../ent/vmodel_hier.h"
#include "../ent/vmodel_picks.h"
#include "../ent/game.h"
#include "../ent/empty_board.h"
#include "../ent/empty_board_strata.h"
#include "../ent/opening_pass.h"
#include "../ent/pass_cycle.h"
#include "../ent/outcome_priors.h"
#include "../ent/play_index.h"
#include "../ent/rare_pool.h"
#include "../ent/t6_baseline.h"
#include "../ent/trajectory_recorder.h"
#include "../ent/late_play_index.h"
#include "../ent/position_pool.h"
#include "../ent/leave_deficit.h"
#include "../ent/game_timer.h"
#include "../ent/inference_args.h"
#include "../ent/inference_results.h"
#include "../ent/klv.h"
#include "../ent/klv_csv.h"
#include "../ent/letter_distribution.h"
#include "../ent/move.h"
#include "../ent/pat.h"
#include "../ent/pat_features.h"
#include "../ent/pat_file.h"
#include "../ent/player.h"
#include "../ent/players_data.h"
#include "../ent/rack.h"
#include "../ent/sim_results.h"
#include "../ent/thread_control.h"
#include "../ent/transposition_table.h"
#include "../ent/validated_move.h"
#include "../ent/xoshiro.h"
#include "../str/game_string.h"
#include "../str/inference_string.h"
#include "../str/move_string.h"
#include "../str/sim_string.h"
#include "../util/io_util.h"
#include "../util/string_util.h"
#include "autoplay_solvers.h"
#include "cgp.h"
#include "gameplay.h"
#include "move_gen.h"
#include "move_gen_base.h"
#include "pat_gen.h"
#include "play_chooser.h"
#include "rack_draw.h"
#include "rack_list.h"
#include "simmer.h"
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Diagnostic counter — incremented once per eb_emit_leaf call that gets
// past the early-return guards. Paired with force-table credit counters in
// the progress line to investigate the multi-credit regression (cf.
// noble-popping-kitten plan).
static _Atomic uint64_t g_eb_leaves_emitted = 0;
// MAGPIE_EB_NATURAL: games abandoned by a play before the target, by the 0-based
// turn of that play (index 0..5), and games that reached the target.
static _Atomic uint64_t g_eb_nat_abandoned[6] = {0};
static _Atomic uint64_t g_eb_nat_reached = 0;
static _Atomic uint64_t g_eb_nat_racks_ok = 0;       // k racks injected (or natural kept)
static _Atomic uint64_t g_eb_nat_racks_skipped = 0;  // k racks whose swap failed (no rows)
static _Atomic uint64_t g_eb_nat_cred_full = 0;      // credits refused: position set half full
// Per-position credit set size (N8). Half-full = refuse further credits for that
// position (under-credits -> the run samples longer; counted above).
#define EB_NAT_CRED_SLOTS 16384
// Per-leaf cost decomposition counters (noble-popping-kitten plan, T5
// vs T6 ms/leaf gap). All reset per progress tick alongside leaves.
//   post_turns: HastyBot turns played past the TARGET turn, summed across
//               leaves. Divide by leaves → avg POST length.
//   movegen_calls: eb_enumerate_actions calls that reached generate_moves
//                  (i.e. role != REC_PRE/POST and board empty).
//   game_copies: game_duplicate + game_copy invocations inside play_eb_dfs.
//   target_fanout_total / _count: sum and count of TARGET-role populated
//                                  slot counts → avg fanout per TARGET
//                                  enumeration.
//   force_decrements: force_table_decrement_target calls from eb_emit_leaf.
static _Atomic uint64_t g_eb_post_turns_total = 0;

// Hierarchical per-bag win% models (ent/vmodel_hier.h; B repo hier_export_vmh.py).
// MAGPIE_VMODEL_BAGS also loads every v_model_bag<NN>.vmh in its dir; the bag
// picker uses the hierarchical model for a bag when one is loaded (bucketed .vmt
// otherwise). MAGPIE_VMODEL_HIER=0 ignores them (A/B). Read-only after load.
#define VMH_MAX_BAG 94   // == VMODEL_MAX_BAG (defined further down this file)
static VModelHier *g_vmh_by_bag[VMH_MAX_BAG];
// bag-93 turn models (T1..T6) from .vmh entries in MAGPIE_VMODEL_PATHS; used by
// vmodel_pick_top_move instead of the .vmt for that turn
static VModelHier *g_vmh_turn[7];
static int g_vmh_use = 1;
static _Atomic uint64_t g_vmh_scored = 0;     // moves scored by a .vmh model
static _Thread_local VmhTurnCache *tl_vmh_tc = NULL;

// ---- PICK STRATEGY 2 (2026-11-03, iteration-2 self-play; B repo
// docs/pass_tie_strategy.md). MAGPIE_PICK_STRATEGY2=1 turns it on in the bag picker
// (vmodel_endgame_pick_move); off by default, so fills / chains are unchanged.
//   1 pass filter, bags 10-91: no pass when a bingo (a play using all 7 tiles) is
//     playable; otherwise a pass needs rack value >= cutoff[type][bag]
//     (MAGPIE_PASS_RACK_TABLE: rack,value,type 7|8|n; MAGPIE_PASS_CUTOFFS:
//     bag,cut7,cut8,cutn, 999 = never). If no other move is legal the pass stays.
//   2 tie rule: among the moves within MAGPIE_TIE_DELTA (default 0.001 = 0.1 win%
//     point) of the best win%, the bag's spread model picks (spread .vmh, loaded from
//     the same MAGPIE_VMODEL_BAGS dir: target_spread models go to g_vmh_spread_by_bag).
//   A certain winning pass-out still wins outright; the standoff guards are unchanged.
static VModelHier *g_vmh_spread_by_bag[VMH_MAX_BAG];
static _Thread_local VmhTurnCache *tl_vmh_tc_spr = NULL;
static int g_s2_on = 0;
static float g_s2_delta = 0.001f;
// paired-test switches (2026-11-03): MAGPIE_PICK_STRATEGY2_PLAYER=0|1 applies strategy 2
// to that player only (unset: both); MAGPIE_TIE_MIN_BAG (default 8) = lowest bag the tie
// rule runs at; MAGPIE_TIE_OFF=1 / MAGPIE_PASS_FILTER_OFF=1 turn either part off
static int g_s2_player = -1;
static int g_s2_tie_min_bag = 8;
static int g_s2_tie_on = 1;
static int g_s2_filter_on = 1;
// 2026-11-05 (bags 8-9): the pass filter's lowest bag per player (default 10 both;
// MAGPIE_PASS_FILTER_MIN_BAG sets both, _P0 / _P1 override one -- paired tests of filter
// variants), and the bingo rule's exception: at bags <= MAGPIE_PASS_BINGO_AHEAD_MAX_BAG
// (default 9) a pass with a playable bingo stays allowed when the mover leads by
// >= MAGPIE_PASS_BINGO_AHEAD (default 50) -- equal wins, better spread (bingo_vs_pass);
// the rack-value cutoff and the tie rule still apply.
static int g_s2_filter_min[2] = {10, 10};
static int g_s2_bingo_ahead = 50;
static int g_s2_bingo_ahead_max_bag = 9;
// 2026-11-11 close-game pass block: at bags <= MAGPIE_PASS_CLOSE_MAX_BAG (default 0 =
// off; iteration 2 sets 8) no pass when the lead before the move is in
// [MAGPIE_PASS_CLOSE_LO, MAGPIE_PASS_CLOSE_HI) (defaults -25, 25). Measured on bag 8's
// iteration-2 fill (exact labels): the passes the model prefers at lead -25..0 lose
// 19.9 pt of wins vs its play, at 0..25 11.0 pt, and neither the bingo rule nor the
// rack cutoffs catch them. A certain winning pass-out and an only-move pass stay.
static int g_s2_close_max_bag = 0;
static int g_s2_close_lo = -25;
static int g_s2_close_hi = 25;
static _Atomic uint64_t g_s2_pass_no_close = 0;   // pass removed: close game at a low bag
static float g_s2_cut[3][VMH_MAX_BAG];          // [type 0=7,1=8,2=n][bag]
#define S2_HASH_BITS 22
#define S2_HASH_SIZE (1u << S2_HASH_BITS)
typedef struct { uint64_t k; float v; int8_t t; } S2RackEntry;   // k = 0: empty slot
static S2RackEntry *g_s2_racks = NULL;
static _Atomic uint64_t g_s2_pass_no_bingo = 0;   // pass removed: a bingo was playable
static _Atomic uint64_t g_s2_pass_no_value = 0;   // pass removed: rack value < cutoff
static _Atomic uint64_t g_s2_pass_kept_only = 0;  // pass kept: no other legal move
static _Atomic uint64_t g_s2_rack_missing = 0;    // rack not in the table (pass removed)
static _Atomic uint64_t g_s2_tie_sets = 0;        // picks with >= 2 moves within delta
static _Atomic uint64_t g_s2_tie_changed = 0;     // ... where the spread model changed it
// Spread rules (2026-11-30, bots/winpct iteration-3 notes 6b; measured by paired playouts on
// 3,827 self-play positions; the Woogles bot's vbot_server.py SPREAD_LO/HI/PASS_SPREAD_LO):
//   MAGPIE_SPREAD_RULE_LO=0.01 / MAGPIE_SPREAD_RULE_HI=0.99: when the picked move's win% is below
//     LO or above HI, the bag's spread model picks among ALL strategy-2 candidates;
//   MAGPIE_SPREAD_PASS_LO=0.10: when the picked move is a pass below this win%, likewise.
// Unset = off (defaults -1 / 2 / -1). Need MAGPIE_PICK_STRATEGY2=1 (its candidate list).
static float g_sr_lo = -1.0f, g_sr_hi = 2.0f, g_sr_pass_lo = -1.0f;
static bool g_sr_on = false;
static _Atomic uint64_t g_sr_changed = 0;         // picks the spread rules changed
static _Atomic uint64_t g_s2_picks = 0;

// 7 sorted tile indices (blank 0, A..Z 1..26) packed 5 bits each; never 0
static uint64_t s2_rack_key(const uint8_t *idx, int len) {
  uint64_t k = 0;
  for (int i = 0; i < len; i++) k = (k << 5) | (uint64_t)(idx[i] + 1);
  return k;
}
static uint32_t s2_hash(uint64_t k) {
  k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33;
  return (uint32_t)(k & (S2_HASH_SIZE - 1));
}
static const S2RackEntry *s2_rack_lookup(const uint8_t *idx, int len) {
  if (!g_s2_racks) return NULL;
  const uint64_t k = s2_rack_key(idx, len);
  for (uint32_t h = s2_hash(k);; h = (h + 1) & (S2_HASH_SIZE - 1)) {
    if (g_s2_racks[h].k == k) return &g_s2_racks[h];
    if (g_s2_racks[h].k == 0) return NULL;
  }
}
static void s2_load(void) {
  const char *e = getenv("MAGPIE_PICK_STRATEGY2");
  g_s2_on = (e && e[0] == '1') ? 1 : 0;
  const char *srl = getenv("MAGPIE_SPREAD_RULE_LO");
  const char *srh = getenv("MAGPIE_SPREAD_RULE_HI");
  const char *srp = getenv("MAGPIE_SPREAD_PASS_LO");
  if (srl && srl[0]) g_sr_lo = (float)atof(srl);
  if (srh && srh[0]) g_sr_hi = (float)atof(srh);
  if (srp && srp[0]) g_sr_pass_lo = (float)atof(srp);
  g_sr_on = g_sr_lo >= 0.0f || g_sr_hi <= 1.0f || g_sr_pass_lo >= 0.0f;
  if (g_sr_on && !g_s2_on)
    log_fatal("MAGPIE_SPREAD_RULE_* / MAGPIE_SPREAD_PASS_LO need MAGPIE_PICK_STRATEGY2=1");
  if (g_sr_on)
    fprintf(stderr, "spread rules: win%% < %.3f or > %.3f -> spread pick; pass at win%% < %.3f "
            "-> spread pick\n", g_sr_lo, g_sr_hi, g_sr_pass_lo);
  if (!g_s2_on) return;
  e = getenv("MAGPIE_TIE_DELTA");
  if (e && e[0]) g_s2_delta = (float)atof(e);
  e = getenv("MAGPIE_PICK_STRATEGY2_PLAYER");
  if (e && e[0]) g_s2_player = atoi(e);
  e = getenv("MAGPIE_TIE_MIN_BAG");
  if (e && e[0]) g_s2_tie_min_bag = atoi(e);
  e = getenv("MAGPIE_TIE_OFF");
  g_s2_tie_on = !(e && e[0] == '1');
  e = getenv("MAGPIE_PASS_FILTER_OFF");
  g_s2_filter_on = !(e && e[0] == '1');
  e = getenv("MAGPIE_PASS_FILTER_MIN_BAG");
  if (e && e[0]) g_s2_filter_min[0] = g_s2_filter_min[1] = atoi(e);
  e = getenv("MAGPIE_PASS_FILTER_MIN_BAG_P0");
  if (e && e[0]) g_s2_filter_min[0] = atoi(e);
  e = getenv("MAGPIE_PASS_FILTER_MIN_BAG_P1");
  if (e && e[0]) g_s2_filter_min[1] = atoi(e);
  e = getenv("MAGPIE_PASS_BINGO_AHEAD");
  if (e && e[0]) g_s2_bingo_ahead = atoi(e);
  e = getenv("MAGPIE_PASS_BINGO_AHEAD_MAX_BAG");
  if (e && e[0]) g_s2_bingo_ahead_max_bag = atoi(e);
  e = getenv("MAGPIE_PASS_CLOSE_MAX_BAG");
  if (e && e[0]) g_s2_close_max_bag = atoi(e);
  e = getenv("MAGPIE_PASS_CLOSE_LO");
  if (e && e[0]) g_s2_close_lo = atoi(e);
  e = getenv("MAGPIE_PASS_CLOSE_HI");
  if (e && e[0]) g_s2_close_hi = atoi(e);
  fprintf(stderr, "strategy2: pass filter from bag %d (p1) / %d (p2); bingo rule exception "
          "at bags <= %d when ahead >= %d; close-game block at bags <= %d for lead in "
          "[%d, %d)\n", g_s2_filter_min[0], g_s2_filter_min[1],
          g_s2_bingo_ahead_max_bag, g_s2_bingo_ahead, g_s2_close_max_bag, g_s2_close_lo,
          g_s2_close_hi);
  fprintf(stderr, "strategy2: player %s, tie rule %s (bags >= %d), pass filter %s\n",
          g_s2_player < 0 ? "both" : g_s2_player == 0 ? "0 (p1)" : "1 (p2)",
          g_s2_tie_on ? "on" : "OFF", g_s2_tie_min_bag, g_s2_filter_on ? "on" : "OFF");
  for (int t = 0; t < 3; t++)
    for (int b = 0; b < VMH_MAX_BAG; b++) g_s2_cut[t][b] = 999.0f;
  const char *cp = getenv("MAGPIE_PASS_CUTOFFS");
  const char *rp = getenv("MAGPIE_PASS_RACK_TABLE");
  if (!cp || !cp[0] || !rp || !rp[0])
    log_fatal("strategy2: MAGPIE_PICK_STRATEGY2=1 needs MAGPIE_PASS_CUTOFFS and "
              "MAGPIE_PASS_RACK_TABLE");
  FILE *f = fopen(cp, "r");
  if (!f) log_fatal("strategy2: cannot open %s", cp);
  char line[256];
  int nc = 0;
  while (fgets(line, sizeof(line), f)) {
    int b;
    float c7, c8, cn;
    if (line[0] == '#' || sscanf(line, "%d,%f,%f,%f", &b, &c7, &c8, &cn) != 4) continue;
    if (b < 0 || b >= VMH_MAX_BAG) continue;
    g_s2_cut[0][b] = c7; g_s2_cut[1][b] = c8; g_s2_cut[2][b] = cn;
    nc++;
  }
  fclose(f);
  g_s2_racks = calloc_or_die(S2_HASH_SIZE, sizeof(S2RackEntry));
  f = fopen(rp, "r");
  if (!f) log_fatal("strategy2: cannot open %s", rp);
  int nr = 0;
  while (fgets(line, sizeof(line), f)) {
    if (line[0] == '#') continue;
    char *c1 = strchr(line, ',');
    if (!c1 || c1 - line != 7) continue;
    char *c2 = strchr(c1 + 1, ',');
    if (!c2) continue;
    uint8_t idx[7];
    int ok = 1;
    for (int i = 0; i < 7; i++) {
      const char ch = line[i];
      if (ch == '?') idx[i] = 0;
      else if (ch >= 'A' && ch <= 'Z') idx[i] = (uint8_t)(ch - 'A' + 1);
      else ok = 0;
    }
    if (!ok) continue;
    const uint64_t k = s2_rack_key(idx, 7);
    uint32_t h = s2_hash(k);
    while (g_s2_racks[h].k != 0 && g_s2_racks[h].k != k) h = (h + 1) & (S2_HASH_SIZE - 1);
    g_s2_racks[h].k = k;
    g_s2_racks[h].v = (float)atof(c1 + 1);
    g_s2_racks[h].t = (int8_t)(c2[1] == '7' ? 0 : c2[1] == '8' ? 1 : 2);
    nr++;
  }
  fclose(f);
  if ((uint32_t)nr > S2_HASH_SIZE * 0.8) log_fatal("strategy2: rack table too large");
  fprintf(stderr, "strategy2: ON -- tie delta %.4f, %d cutoff bags (%s), %d racks (%s)\n",
          g_s2_delta, nc, cp, nr, rp);
}

// static leave value for vmh_turn_begin, from the same table and canonical form
// the training features used (static.get(canonicalize_leave(leave), 0.0))
static float vmh_static_cb(const uint8_t *idx, int len, void *ctx) {
  uint8_t canon[16];
  static_leaves_canonicalize(idx, len, canon);
  return static_leaves_lookup((const StaticLeaves *)ctx, canon, len);
}
static _Atomic uint64_t g_eb_dfs_movegen_calls = 0;
static _Atomic uint64_t g_eb_dfs_game_copies = 0;
static _Atomic uint64_t g_eb_target_fanout_total = 0;
static _Atomic uint64_t g_eb_target_fanout_count = 0;
static _Atomic uint64_t g_eb_force_decrement_calls = 0;
// Blank-exchange tracing (investigating why K1 strata never record a
// thrown blank). Three stages along the fanout path at the TARGET turn:
//   exch_gen:   exchange moves emitted by generate_moves
//   exch_genbk: of those, ones whose thrown tiles include a blank
//   exch_slot:  exchange slots that survived dedup into the fanout
//   exch_slotbk: of those, ones with a blank in the thrown tiles
// If genbk>0 but slotbk==0 the loss is in eb_enumerate_actions dedup;
// if genbk==0 the loss is in generate_moves for this code path.
static _Atomic uint64_t g_eb_exch_gen = 0;
static _Atomic uint64_t g_eb_exch_genbk = 0;
static _Atomic uint64_t g_eb_exch_slot = 0;
static _Atomic uint64_t g_eb_exch_slotbk = 0;
// Exchange slots dropped by the force-table gate (MAGPIE_EB_EXCH_GATE).
static _Atomic uint64_t g_eb_exch_gated = 0;
// Multi-credit pipeline cell-count diagnostics. Each is incremented at a
// distinct stage so we can see whether cells are lost between annotate
// (slot population), dfs (per-fork-iter propagation into snap arrays),
// and emit (credit-loop call site). If all three match per progress
// tick, the multi-credit path is internally consistent.
static _Atomic uint64_t g_eb_annotate_cells_added = 0;
static _Atomic uint64_t g_eb_dfs_cells_propagated = 0;
static _Atomic uint64_t g_eb_emit_cells_credited = 0;
// Per-kind STRATUM-added counter inside eb_annotate's collect scan.
// Index = leave_length [0..5]; tracks how many length-N STRATUM cells
// were added to slots by eb_annotate.
static _Atomic uint64_t g_eb_annot_stratum_by_len[6] = {0};
// Per-leave-length count of STRATUM slots SEEN in collect scan, regardless
// of whether they pass predicates. If this is 0 for L>=3, the STRATUM cells
// aren't even being iterated (bucket lookup issue or cap-eviction).
static _Atomic uint64_t g_eb_stratum_seen_by_len[6] = {0};
// Diagnose length-3+ filtering: count cells reaching the type check
// at length>=3 (in collect scan), vs those that pass it.
static _Atomic uint64_t g_eb_l3plus_type_check_hit = 0;
static _Atomic uint64_t g_eb_l3plus_type_check_passed = 0;
// Per-leaf-length-3+ enumeration count: how many length-3+ leaves get
// to eb_annotate's outer loop at all?
static _Atomic uint64_t g_eb_l3plus_outer_loop = 0;
// Per-priority gate matched count at length>=3
static _Atomic uint64_t g_eb_l3p_gate_match_by_prio[4] = {0};
static _Atomic uint64_t g_eb_l3p_gate_iter_by_prio[4] = {0};
// Pass/exchange scan window on the non-feature fan-out path; see the notes at
// PP_FANOUT_MAX. Defined here because the end-of-run summary prints it.
#define PP_FEAT_MAX 8192
// Feature fan-out move-list coverage, by blanks on the mover's rack (0,1,2+).
// pos: positions fanned; nm: moves generated; over: positions whose list was
// longer than PP_FEAT_MAX; trunc: positions where some moves were NOT scanned.
// trunc must read 0 -- a nonzero value means rare-leave cells can come up
// short while every position was visited, which the fill script's
// positions-scanned check cannot see.
// Turn-cache verification (MAGPIE_VMODEL_CACHE_VERIFY=1): moves checked, moves
// whose cached win% differs from vmodel_predict by >1e-6, moves whose 4-decimal
// win% differs, playout picks made, and picks that came out different.
static _Atomic uint64_t g_vmtc_v_moves = 0;
static _Atomic uint64_t g_vmtc_v_pdiff = 0;
static _Atomic uint64_t g_vmtc_v_round = 0;
static _Atomic uint64_t g_vmtc_v_picks = 0;
static _Atomic uint64_t g_vmtc_v_pick = 0;
// No-sort verification: picks checked, and picks where the single-pass
// tie-break disagreed with the first best-win% move of a qsorted copy.
static _Atomic uint64_t g_vmtc_v_sortchecks = 0;
static _Atomic uint64_t g_vmtc_v_sortpick = 0;
// Fast-leave verification: moves whose leave (rack minus played tiles, built
// from the sorted rack) differs from get_leave_for_move + rack-index extraction.
static _Atomic uint64_t g_vmtc_v_leave = 0;
// Force-cell matcher diff index (MAGPIE_PP_MATCH_VERIFY=1): calls checked,
// calls whose matched cell SET differs from the full shape scan (uncapped on
// both sides; a cell drained by another thread between the two passes also
// counts), and calls that matched more than the caller's cap -- the only case
// where the two paths' different iteration order can change what is returned.
static _Atomic uint64_t g_ppm_v_calls = 0;
static _Atomic uint64_t g_ppm_v_differ = 0;
static _Atomic uint64_t g_ppm_v_overcap = 0;
// Under the same verify: matched cells by kind (stratum, tile, pair, bag_tile,
// leave), and how many of those fell past the caller's cap and were dropped.
static _Atomic uint64_t g_ppm_v_kind_all[5];
static _Atomic uint64_t g_ppm_v_kind_drop[5];
// qsort comparator: descending in compare_moves order (the order
// move_list_sort_moves produces), used only by the no-sort verification.
static int vmodel_cmp_moves_desc(const void *a, const void *b) {
  const Move *ma = *(Move *const *)a;
  const Move *mb = *(Move *const *)b;
  if (compare_moves(ma, mb, false)) return -1;
  if (compare_moves(mb, ma, false)) return 1;
  return 0;
}
static _Atomic uint64_t g_pp_feat_pos[3] = {0};
static _Atomic uint64_t g_pp_feat_nm[3] = {0};
static _Atomic uint64_t g_pp_feat_over[3] = {0};
static _Atomic uint64_t g_pp_feat_trunc[3] = {0};
// Benchmark instrumentation: accumulates total sim iterations across all
// turns in all games. Read/reset via autoplay_get_total_sim_iterations().
static _Atomic uint64_t autoplay_total_sim_iterations;

// ---- index_build sign sampling -------------------------------------------
// The catalog emits 12 columns; eleven come from one generate_moves() plus
// pp_match_force_cells(). The twelfth, `sign`, costs a COMPLETE PLAYOUT of the
// position (pp_playout_outcome below), and the catalog force table demands
// CATPOS = EPV_TOP*428*2 = 42,800 credits per stratum cell. Measured on bag 15
// (24.1M positions): 152,807,315,592 vmodel_predict() calls, ~14.4 playout
// plies per position, 2h01m -- 78% of the whole fill, for one bit per row.
//
// The only consumer of `sign` is size_targets_natural.py's p_hat, which feeds
// ci_npos = z^2*max(p(1-p),0.09)/eps^2. That is clamped to [1124, 3122]; p only
// moves it for p in (0.113, 0.887), a +/-0.01 error shifts the target ~1.3%,
// and the file's own docstring calls the sizing error second-order. It needs
// ~10^2-10^3 rows per cell, not 42,800.
//
// So: cap the PLAYOUT per cell, never the emission. Rows past the cap are
// emitted with sign = PP_SIGN_UNSAMPLED and still credit the force table --
// crediting is sign-blind under natural-ratio semantics (force_table.c:506
// "each credit here is one position -> one deficit decrement, regardless of
// outcome"), so cell_ords, nat_supply_pos and STOP_ON_EXHAUST are untouched.
// Only the StratumTally W/L diagnostic loses those rows.
//
// MAGPIE_PP_SIGN_CAP=0 restores the old behaviour (playout every row).
#define PP_SIGN_UNSAMPLED (-1)
static _Atomic int *g_pp_sign_count = NULL;  // per force-target ordinal
static int g_pp_sign_count_n = 0;
static int g_pp_sign_cap = 0;
static _Atomic long g_pp_sign_played = 0;
static _Atomic long g_pp_sign_skipped = 0;

// Allocate once, before workers start. Returns false if the cap is disabled.
//
// MAGPIE_PP_SIGN_CAP:
//    >0  cap  -- play out the first N rows per cell, then emit sign=-1
//     0  off  -- play out every row (the original ~2h/rung behaviour)
//    <0  NONE -- never play out; every row emits sign=-1
//
// <0 is what production wants once size_targets_natural takes --bucket-winpct:
// `p` then comes from the wl aggregate, nothing reads `sign`, and the playout
// has no consumer at all. It needs its own value because 0 already meant
// unlimited, and because a per-cell counter cannot express "none" -- counters
// start at 0, so the first row of every cell would always be played out.
//
// A small positive cap remains useful as a cheap calibration probe: it measures
// how far the wl p drifts from the population actually being collected, for a
// fraction of the full cost. The cap alone plateaus at ~1.8x (measured 47.3%
// skipped at cap=200 vs 46.6% at cap=1000 -- coverage is so skewed that common
// cells saturate at any cap while most cells never reach it), which is why the
// wl substitution rather than the cap is the real fix.
static bool pp_sign_cap_init(const ForceTable *ft) {
  const char *env = getenv("MAGPIE_PP_SIGN_CAP");
  g_pp_sign_cap = env ? atoi(env) : 1000;
  if (g_pp_sign_cap < 0) {
    g_pp_sign_count_n = 0;   // no per-cell state needed for "never"
    return true;
  }
  if (g_pp_sign_cap == 0 || ft == NULL) {
    g_pp_sign_cap = 0;
    return false;
  }
  g_pp_sign_count_n = force_table_num_targets(ft);
  if (g_pp_sign_count_n <= 0) {
    g_pp_sign_cap = 0;
    return false;
  }
  g_pp_sign_count =
      (_Atomic int *)calloc((size_t)g_pp_sign_count_n, sizeof(_Atomic int));
  if (g_pp_sign_count == NULL) {
    g_pp_sign_cap = 0;
    return false;
  }
  return true;
}

// True if EVERY cell this move matches has already banked `cap` signs, so the
// playout would add nothing any consumer reads. One cell still under quota is
// enough to justify the playout, since the row credits all of them.
static bool pp_sign_all_capped(const ForceTable *ft, ForceTarget **ftgts,
                               int nft) {
  // nft==0 is reachable only under MAGPIE_PP_NONPLAY_FANOUT, which catalogs a
  // pass/exchange that matches no deficient cell. `sign` exists solely to give
  // size_targets_natural a per-bucket p_hat, so with no cell to size there is
  // nothing to sample for -- skip the playout rather than pay for a bit no
  // consumer reads. (Before that flag the caller's `nft == 0 -> continue`
  // meant this could never be hit, which is what `return nft > 0` guarded.)
  if (nft == 0) return true;
  if (g_pp_sign_cap < 0) return true;   // "never play out" -- always skip
  if (g_pp_sign_cap == 0 || g_pp_sign_count == NULL) return false;
  for (int i = 0; i < nft; i++) {
    const int ord = force_table_target_index(ft, ftgts[i]);
    if (ord < 0 || ord >= g_pp_sign_count_n) return false;  // unknown -> sample
    if (atomic_load_explicit(&g_pp_sign_count[ord], memory_order_relaxed) <
        g_pp_sign_cap) {
      return false;
    }
  }
  return nft > 0;
}

static void pp_sign_bump(const ForceTable *ft, ForceTarget **ftgts, int nft) {
  if (g_pp_sign_cap <= 0 || g_pp_sign_count == NULL) return;
  for (int i = 0; i < nft; i++) {
    const int ord = force_table_target_index(ft, ftgts[i]);
    if (ord >= 0 && ord < g_pp_sign_count_n) {
      atomic_fetch_add_explicit(&g_pp_sign_count[ord], 1, memory_order_relaxed);
    }
  }
}
uint64_t autoplay_get_total_sim_iterations(void) {
  return atomic_load_explicit(&autoplay_total_sim_iterations,
                              memory_order_relaxed);
}

void autoplay_reset_total_sim_iterations(void) {
  atomic_store_explicit(&autoplay_total_sim_iterations, 0,
                        memory_order_relaxed);
}

// Benchmark mode: when true, get_top_simming_move still runs the sim (so
// iteration counts and per-turn timing are measured) but the turn's played
// move is the top-equity move instead of the sim's chosen move. This makes
// the game trajectory independent of sim throughput, so different RIT/BAI
// variants run through the same sequence of positions.
static _Atomic bool autoplay_bench_static_move_enabled;

int autoplay_overtime_penalty_points(double overtime_seconds,
                                     int points_per_period,
                                     double period_seconds) {
  if (overtime_seconds <= 0.0 || points_per_period <= 0 ||
      period_seconds <= 0.0) {
    return 0;
  }
  const double periods = ceil(overtime_seconds / period_seconds);
  const int max_penalty_points = (int)EQUITY_MAX_DOUBLE;
  if (periods >= (double)max_penalty_points / (double)points_per_period) {
    return max_penalty_points;
  }
  return (int)periods * points_per_period;
}

void autoplay_set_bench_static_move(bool enabled) {
  atomic_store_explicit(&autoplay_bench_static_move_enabled, enabled,
                        memory_order_relaxed);
}

bool autoplay_get_bench_static_move(void) {
  return atomic_load_explicit(&autoplay_bench_static_move_enabled,
                              memory_order_relaxed);
}

typedef struct LeavegenSharedData {
  int num_gens;
  int gens_completed;
  uint64_t gen_start_games;
  int *min_rack_targets;
  AutoplayResults *gen_autoplay_results;
  const LetterDistribution *ld;
  const char *data_paths;
  KLV *klv;
  RackList *rack_list;
  Checkpoint *postgen_checkpoint;
  AutoplayResults *primary_autoplay_results;
  AutoplayResults **autoplay_results_list;
  // See AutoplayArgs.leavegen_write_files.
  bool write_files;
  // The first generation-file write that failed, if any. Recorded rather
  // than fatal -- postgen runs on a worker thread with no error stack to
  // push to -- and pushed onto the caller's stack when autoplay returns.
  char *postgen_error;
} LeavegenSharedData;

// Bag-keyed V-model registry size: index by bag (== unseen count, physical bag
// + RACK_SIZE). Endgame chain uses 8..91; slot 93 is the opener. 94 covers all.
#define VMODEL_MAX_BAG 94
_Static_assert(VMH_MAX_BAG == VMODEL_MAX_BAG, "g_vmh_by_bag size");

// Shared state for AUTOPLAY_TYPE_PAT_GEN: the live weights object
// (owned by players_data and shared by both players), one regression
// accumulator per worker thread (lock-free; consolidated single-threaded
// at the generation-boundary checkpoint), and the per-generation game
// budget. There are no forced draws and no early bag truncation: games run
// to completion and observations self-gate on the bag.
// One training observation waiting for its label: the features of the board
// left by the move that opened it, and the opponent's net gain so far over
// the plies played since. Scores of the opponent's moves count positively
// and the observing player's own moves negatively, so a board that hands
// the opponent a big play but pays it back next turn is not scored as a
// mistake.
typedef struct PATPendingObservation {
  bool valid;
  int plies_seen;
  double label;
  double features[PAT_NUM_FEATURES];
} PATPendingObservation;

typedef struct PATGenSharedData {
  // Plies of net result the label spans (1 is the opponent's reply score
  // alone).
  int label_plies;
  int num_gens;
  int gens_completed;
  uint64_t *games_per_gen;
  PATWeights *pat;
  const char *data_paths;
  const char *output_name;
  PATRegression *regressions;
  // Observations from every PAT_GEN_HELDOUT_EVERY-th game pair, kept out
  // of the fit and used to score installed candidates (see
  // pat_regression_installed_mse).
  PATRegression *heldout_regressions;
  int num_threads;
  Checkpoint *postgen_checkpoint;
} PATGenSharedData;

typedef struct AutoplaySharedData {
  int num_threads;
  int print_interval;
  Timer timer;
  uint64_t max_iter_count;
  uint64_t seed;
  XoshiroPRNG *prng;
  uint64_t iter_count;
  cpthread_mutex_t iter_mutex;
  uint64_t iter_count_completed;
  cpthread_mutex_t iter_completed_mutex;
  ThreadControl *thread_control;
  LeavegenSharedData *leavegen_shared_data;
  ForceTable *force_table;
  bool stop_on_force_exhaust;
  OpeningPassTable *opening_pass_table;
  bool stop_on_opening_pass_complete;
  PassCycleTable *pass_cycle_table;
  // T6 rack-source pools — loaded for the 5-way 20% mix at the recording
  // turn (see per_turn_self_play_spec.md). Each game's T6 picks one of
  // {pass, exch, bingo, rare, play} uniformly; the on-turn player's rack
  // is returned to the bag and a rack is drawn from the chosen pool so
  // the recording fan-out (pass + exchanges + best-play + force-target
  // plays) covers that source's decision space.
  //
  // Env vars (each independent; missing pool → no inject for its 1/5):
  //   MAGPIE_EB_PASS_POOL=path.csv  — pass-favorable racks
  //                                   (format: rack,weight,is_pass)
  //   MAGPIE_EB_EXCH_POOL=path.csv  — exchange-favorable racks (same fmt)
  //   MAGPIE_EB_BINGO_POOL=path.csv — bingo-favorable racks (same fmt)
  //   MAGPIE_EB_PLAY_POOL=path.csv  — non-bingo play-favorable racks
  //                                   (same fmt) — replaces the natural
  //                                   "probability" fall-through with
  //                                   uniform play-class coverage.
  //   MAGPIE_EB_RARE_POOL=path.csv  — rare-cell-supporting racks
  //                                   (format: rack,length,type,kind,
  //                                   subleave,diff — multi-row per rack;
  //                                   built by build_rare_pool_with_cells.py;
  //                                   deficit-aware sampler at runtime)
  PassCycleTable *pass_pool;
  PassCycleTable *exch_pool;
  PassCycleTable *bingo_pool;
  PassCycleTable *play_pool;
  RarePool *rare_rack_cells;
  // T6 cell-driven (rack, play) index. When set via MAGPIE_PLAY_INDEX_DIR
  // the deficit-aware rack sampler in play_index.c replaces the 5-pool
  // category sampler at the recording turn. The 5 pool fields above are
  // ignored when play_index is loaded.
  PlayIndex *play_index;
  // Phase 3: outcome-aware sampler. When MAGPIE_OUTCOME_PRIORS_PATH is
  // set, play_index_sample_rack_outcome_aware blends per-bucket P(W/L)
  // priors with deficit coverage. lambda controls the blend weight
  // (0 = pure deficit, default 1.0).
  OutcomePriors *outcome_priors;
  double outcome_priors_lambda;

  // Phase 0 capture: when MAGPIE_PRE_T6_CAPTURE=path is set, write one
  // CSV row per game at T6 entry: P1's rack + bag tiles. Used to build
  // the pre_t6_pool.csv distribution for skip-pre-T6 game setup.
  FILE *pre_t6_capture_file;
  cpthread_mutex_t pre_t6_capture_mutex;

  // Phase 2: when MAGPIE_T6_BASELINE_TASK_FILE and
  // MAGPIE_T6_BASELINE_OUT_FILE are both set, the worker loop
  // switches to baseline-mode: pulls (target_rack, opp_rack,
  // action_repr, n_games) tasks from the task file, runs each as a
  // T6-from-scratch batch, writes aggregated outcomes to out file.
  T6BaselineState *t6_baseline;
  // 0 = P1 receives the T6 inject (recording), 1 = P2. Set by
  // MAGPIE_EB_RARE_TARGET=p1|p2. Default p2 (T6 is P2's turn in the
  // canonical EB cycle).
  int rare_target_player;
  // T6 source-mix probability for the rare-pool slot. Adaptive ramp:
  //   rare_frac = MIN + (MAX - MIN) * completion^2
  // where completion = 1 - current_deficit / initial_deficit.
  // Quadratic ramp keeps rare_frac near MIN early (let natural pools
  // crush common cells) and bumps to MAX as the slow tail dominates.
  //
  // Defaults MIN=0.20, MAX=0.60: starts at 20/20/20/20/20 (uniform 5-way),
  // ramps to 60/10/10/10/10 at full completion.
  // Override via MAGPIE_EB_RARE_FRAC_MIN / MAGPIE_EB_RARE_FRAC_MAX, or
  // MAGPIE_EB_RARE_FRAC (legacy: sets both MIN and MAX to the same value
  // for static fraction).
  double rare_frac_min;
  double rare_frac_max;
  // Cached at startup from force_table_total_remaining; the denominator
  // for the completion ratio. Stays constant once set.
  int64_t initial_total_deficit;
  // Phase 4: late-stage targeted scheduler. When true, EB target-turn
  // injection skips category sampling and calls
  // play_index_pick_starved_rack instead. Set via MAGPIE_EB_LATE_STAGE=1
  // (force-on at startup) or flipped by the auto-switch trigger when
  // broad efficiency drops below eb_auto_late_threshold. Atomic so
  // worker reads stay safe across the one-shot transition.
  _Atomic bool eb_late_stage;
  // Auto-switch threshold: when (credits_landed_per_window / window_size)
  // < threshold, flip eb_late_stage on. 0.0 disables auto-switch (C
  // default). Set via MAGPIE_EB_AUTO_LATE_THRESHOLD — the launcher
  // script `launch_eb_run.sh` owns the policy (default 1.0 = trip when
  // broad falls to about late-stage's own per-game credit rate).
  double eb_auto_late_threshold;
  EmptyBoardRecorder *empty_board_recorder;
  EmptyBoardStrataRecorder *empty_board_strata_recorder;
  // Slice 2: K-way fork branching at empty-board cycle-alive turns. Activated
  // by MAGPIE_EMPTY_BOARD_BRANCH=1. When set, play_autoplay_game_or_game_pair
  // dispatches a single-runner DFS that explores forks at branchable turns.
  bool eb_branch_active;
  // Single-target-turn recording: which turn (1..6) is the recording
  // target. All other turns are pass-cycle plumbing or post-target natural
  // play. Set by MAGPIE_EB_TARGET_TURN; default 6.
  int eb_target_turn;
  // V-model inference hooks — one slot per game turn (1..6). Each .vmt
  // file declares its own training turn (m->turn); the loader places it
  // in the matching slot. game_runner_play_move dispatches based on the
  // current game turn: if `vmodels[turn]` is non-NULL AND board is
  // empty, the V model replaces HastyBot's pick. Other turns / non-
  // empty boards use the existing decision path unchanged. Env vars:
  //   MAGPIE_VMODEL_PATHS       — colon-separated .vmt file list; each
  //                               loads into its training-turn slot
  //   MAGPIE_VMODEL_PATH        — backward-compat single file (placed
  //                               in slot matching its training turn)
  //   MAGPIE_VMODEL_LEAVES_6    — CSW24_gen_6.csv  (static_leave L1..L6)
  //   MAGPIE_VMODEL_LEAVES_7    — CSW24_7tile_gen_6.csv  (L7 racks)
  //   MAGPIE_VMODEL_TURN        — (deprecated) which game-turn to apply
  //                               the model at; ignored when more than
  //                               one .vmt is loaded
  VModel *vmodels[7];   // indexed by game turn (1..6); slot 0 unused
  StaticLeaves *vmodel_static_leaves;
  int vmodel_any_loaded;
  // Endgame chain: per-bag (== unseen-count) models, indexed by BAG (8..91).
  // MAGPIE_VMODEL_BAGS=<dir> loads every v_model_bag<NN>.vmt in the dir; each
  // declares its bag (m->bag) and goes into the matching slot. The endgame
  // pre-endgame playout picks moves with the model for the current unseen
  // count (see pp_playout_outcome), replacing HastyBot below the bag it's
  // filling — the T2-T6-style chain, one rung at a time.
  VModel *vmodels_by_bag[VMODEL_MAX_BAG];
  int vmodel_bags_any_loaded;
  // Precomputed rack -> chosen move lookup tables, one slot per game
  // turn. Each .picks file declares its training turn; the loader
  // places it in the matching slot. When set, `try_vmodel_picks_pick`
  // short-circuits ahead of the inference-based `vmodel_pick_top_move`,
  // collapsing the per-call cost to ~200 ns (binary search) instead of
  // tens of µs of movegen + scoring. Env var:
  //   MAGPIE_VMODEL_PICKS_PATHS — colon-separated .picks files
  VModelPicks *vmodel_picks[7];
  int vmodel_picks_any_loaded;
  const LetterDistribution *ld;
  // Trajectory recorder: when MAGPIE_TRAJECTORY_RECORDER=<dir> is set,
  // every game turn (before the move plays) writes a row to
  // <dir>/positions/bag_<NN>.csv. Used by the 91-8 V-model pipeline.
  TrajectoryRecorder *trajectory_recorder;
  // MAGPIE_SELFPLAY_VMODEL=1 (2026-10-27, iteration 2): regular self-play games are
  // played by the bag 8-91 models (MAGPIE_VMODEL_BAGS) once tiles are down -- the
  // fill playouts' picker -- instead of HastyBot. The empty board already uses the
  // turn models (MAGPIE_VMODEL_PATHS); no model below 8 unseen -> HastyBot endgame.
  int selfplay_vmodel;
  // MAGPIE_SELFPLAY_VMODEL_PLAYER=0|1 (2026-12-01): with MAGPIE_SELFPLAY_VMODEL=1, only that
  // seat is played by the models (turn models on the empty board, bag models after); the other
  // seat stays HastyBot for the whole game. -1 (default) = both seats. For paired
  // model-vs-HastyBot strength tests (autoplay -gp true): same tiles, seats swapped.
  int selfplay_vmodel_player;
  // MAGPIE_TRAJECTORY_MIN_BAG=N (2026-10-27): record only rows at bag >= N and END
  // the game as soon as the bag drops below N. Its rows are committed with
  // eventual_outcome -1 / final_spread 0: these runs only feed position pools
  // (the fill relabels every position), so the rest of the game is not played.
  int traj_min_bag;
  // Position-pool mode (91-8 rack injection): when MAGPIE_POSITION_POOL=<file>
  // is set, the worker loop loads mid-game CGPs from the pool instead of
  // starting fresh games, plays the on-turn move + POST, and records via the
  // trajectory recorder (same positions/bag_<NN>.csv format → combines with
  // natural). position_pool_next is the shared work-stealing cursor.
  PositionPool *position_pool;
  // Shared work-stealing cursor; counts PAST the pool size when recycling
  // (pass = idx/n, i = idx%n), so it is long to avoid int overflow.
  _Atomic long position_pool_next;
  // Per-(bag,leave,diff-bin) deficit table gating the position-pool fan-out
  // for the L0-L4 per-leave track (NULL = no gating). Env MAGPIE_PP_LEAVE_*.
  LeaveDeficit *leave_deficit;
  // Targeted rack pool (MAGPIE_PP_RACK_POOL): when set, the fan-out injects an
  // on-turn rack sampled from this list (e.g. vowel-heavy + consonant-heavy
  // racks) via swap_player_rack, instead of a random re-roll — so the rare
  // typed strata (6_vowel, 5_vowel, 6_cons…) get covered efficiently rather
  // than waiting for random draws to produce them.
  PositionPool *rack_pool;
  // Opener-conditioned pool (MAGPIE_OPENER_POOL): for the opening bags, replay
  // a specific opener move on an empty board (sets the starting rack,
  // movegen-matches score+leave, plays it; sign '+' passes the opponent) to
  // synthesize a (bag, diff) board the natural pool never produces (blank-burn
  // openers, rare scores). Then the same inject + fan-out runs at the result.
  // Mutually exclusive with position_pool; reuses position_pool_next as cursor.
  OpenerPool *opener_pool;
  // The endgame transposition table every worker's endgame and PEG leaf solves
  // share, or NULL when no player solves.
  TranspositionTable *solver_tt;
  // The threads each endgame or PEG solve gets; see
  // autoplay_solver_num_threads.
  int solver_num_threads;
  PATGenSharedData *pat_gen_shared_data;
} AutoplaySharedData;

// Per-turn role for single-target-turn EB recording. Each turn (1..6) gets
// classified relative to the target turn; the role drives both the fan-out
// branch set in eb_enumerate_actions and the natural-play forcing in
// game_runner_get_move.
typedef enum {
  EB_ROLE_TARGET,       // The recording turn — full subset fan-out + 5-way inject.
  EB_ROLE_OPP_FIRST,    // Earliest opp turn before target — 50/50 pool-sampled
                        // rack, 2 branches always (pass + best-exch).
  EB_ROLE_OPP_CLOSEST,  // Opp turn at target-1 (and not also OPP_FIRST) —
                        // inherited rack, 2 branches always.
  EB_ROLE_OPP_MID,      // Opp turn between OPP_FIRST and OPP_CLOSEST — inherited
                        // rack, 2 branches if is_pass, 1 branch (force-exch) else.
  EB_ROLE_REC_PRE,      // Recording-player turn before target — bag-random rack,
                        // force pass unconditionally (rack discarded at target).
  EB_ROLE_POST,         // Turn after target — natural HastyBot play, no fork,
                        // no recording.
} EbTurnRole;

// Classify a turn relative to the target. Player parity: T_odd = P1, T_even = P2.
// Recording player at Tn = P1 if n is odd else P2. First opp turn (the earliest
// turn whose player is the opponent) is T2 for odd-target (P1 records) and T1
// for even-target (P2 records).
static EbTurnRole eb_classify_turn(int target_turn, int turn) {
  if (turn == target_turn) return EB_ROLE_TARGET;
  if (turn > target_turn) return EB_ROLE_POST;
  const bool same_player = ((turn ^ target_turn) & 1) == 0;
  if (same_player) return EB_ROLE_REC_PRE;
  const int first_opp = (target_turn % 2 == 1) ? 2 : 1;
  if (turn == first_opp) return EB_ROLE_OPP_FIRST;
  if (turn == target_turn - 1) return EB_ROLE_OPP_CLOSEST;
  return EB_ROLE_OPP_MID;
}

typedef struct AutoplayIterOutput {
  uint64_t seed;
  uint64_t iter_count;
} AutoplayIterOutput;

typedef struct AutoplayIterCompletedOutput {
  uint64_t iter_count_completed;
  double time_elapsed;
  bool print_info;
} AutoplayIterCompletedOutput;

// Returns true if the iter_count is already greater than or equal to
// stop_iter_count and does nothing else.
// Returns false if the iter_count is less than the stop_iter_count
// and increments the iter_count and sets the next seed.
bool autoplay_get_next_iter_output(AutoplaySharedData *shared_data,
                                   AutoplayIterOutput *iter_output) {
  bool at_stop_count = false;
  cpthread_mutex_lock(&shared_data->iter_mutex);
  if (shared_data->iter_count >= shared_data->max_iter_count) {
    at_stop_count = true;
  } else if (shared_data->stop_on_force_exhaust &&
             force_table_is_exhausted(shared_data->force_table)) {
    at_stop_count = true;
    // One-shot announcement (runs under iter_mutex, so a plain static
    // is safe). Gives downstream tooling — chain_train.sh — an
    // unambiguous "deficit hit 0" signal instead of parsing per-tick
    // deficit numbers that miss the final partial window.
    static bool exhaust_announced = false;
    if (!exhaust_announced) {
      exhaust_announced = true;
      fprintf(stderr, "force_table: deficit reached 0 — force table "
                      "EXHAUSTED, stopping autoplay (clean completion)\n");
    }
  } else if (shared_data->stop_on_opening_pass_complete &&
             opening_pass_table_is_complete(shared_data->opening_pass_table)) {
    at_stop_count = true;
  } else {
    iter_output->seed = prng_next(shared_data->prng);
    iter_output->iter_count = shared_data->iter_count++;
  }
  cpthread_mutex_unlock(&shared_data->iter_mutex);
  return at_stop_count;
}

// This function should be called when a thread has completed computation
// for an iteration given by autoplay_get_next_iter_output.
// It increments the count completed and records the elapsed time.
void autoplay_complete_iter(
    AutoplaySharedData *shared_data,
    AutoplayIterCompletedOutput *iter_completed_output) {
  cpthread_mutex_lock(&shared_data->iter_completed_mutex);
  // Update internal fields
  shared_data->iter_count_completed++;
  // Set output
  iter_completed_output->iter_count_completed =
      shared_data->iter_count_completed;
  iter_completed_output->time_elapsed =
      ctimer_elapsed_seconds(&shared_data->timer);
  iter_completed_output->print_info =
      shared_data->print_interval > 0 &&
      shared_data->iter_count_completed % shared_data->print_interval == 0;
  cpthread_mutex_unlock(&shared_data->iter_completed_mutex);
}

// Copies the thread control PRNG to the other PRNG and performs a PRNG
// jump on the thread control PRNG.
void autoplay_shared_data_copy_to_dst_and_jump(AutoplaySharedData *shared_data,
                                               XoshiroPRNG *dst) {
  prng_copy(dst, shared_data->prng);
  prng_jump(shared_data->prng);
}

// Writes the generation's KLV, leaves CSV and report into the data directory.
// A failed write is recorded in postgen_error (the first one only) and ends
// this generation's writes; it does not end the process.
static void leavegen_write_generation_files(AutoplaySharedData *shared_data) {
  LeavegenSharedData *lg_shared_data = shared_data->leavegen_shared_data;
  char *label = get_formatted_string("_gen_%d", lg_shared_data->gens_completed);
  char *gen_labeled_klv_name =
      insert_before_dot(lg_shared_data->klv->name, label);
  ErrorStack *error_stack = error_stack_create();
  const char *failure = NULL;

  char *gen_labeled_klv_filename = data_filepaths_get_writable_filename(
      lg_shared_data->data_paths, gen_labeled_klv_name, DATA_FILEPATH_TYPE_KLV,
      error_stack);
  char *leaves_filename = data_filepaths_get_writable_filename(
      lg_shared_data->data_paths, gen_labeled_klv_name,
      DATA_FILEPATH_TYPE_LEAVES, error_stack);
  if (!error_stack_is_empty(error_stack)) {
    failure = "leavegen could not find a writable location for its results";
  }

  if (!failure) {
    klv_write(lg_shared_data->klv, lg_shared_data->data_paths,
              gen_labeled_klv_name, error_stack);
    if (!error_stack_is_empty(error_stack)) {
      failure = "leavegen failed to write the generation's klv";
    }
  }

  if (!failure) {
    klv_write_to_csv(lg_shared_data->klv, lg_shared_data->ld,
                     lg_shared_data->data_paths, gen_labeled_klv_name, NULL,
                     error_stack);
    if (!error_stack_is_empty(error_stack)) {
      failure = "leavegen failed to write the generation's klv to CSV";
    }
  }

  if (!failure) {
    // Print info about the current state.
    StringBuilder *leave_gen_sb = string_builder_create();

    string_builder_add_string(
        leave_gen_sb, "************************\n"
                      "Cumulative Autoplay Data\n************************\n\n");

    string_builder_add_formatted_string(
        leave_gen_sb, "Seconds: %f\n",
        ctimer_elapsed_seconds(&shared_data->timer));
    char *cumul_game_data_str = autoplay_results_to_string(
        lg_shared_data->primary_autoplay_results, true, false);
    string_builder_add_string(leave_gen_sb, cumul_game_data_str);
    free(cumul_game_data_str);

    string_builder_add_string(
        leave_gen_sb,
        "\n**************************\n"
        "Generational Autoplay Data\n**************************\n\n");

    char *gen_game_data_str = autoplay_results_to_string(
        lg_shared_data->gen_autoplay_results, true, false);
    string_builder_add_string(leave_gen_sb, gen_game_data_str);
    free(gen_game_data_str);

    string_builder_add_formatted_string(
        leave_gen_sb,
        "\nTarget Minimum "
        "Leave "
        "Count: %d\nLeaves Under "
        "Target Minimum Leave Count: %d\n\n",
        rack_list_get_target_rack_count(lg_shared_data->rack_list),
        rack_list_get_racks_below_target_count(lg_shared_data->rack_list));

    char *report_name_prefix =
        cut_off_after_last_char(gen_labeled_klv_filename, '.');
    char *report_name =
        get_formatted_string("%s_report.txt", report_name_prefix);

    write_string_to_file(report_name, "wb", string_builder_peek(leave_gen_sb),
                         error_stack);
    if (!error_stack_is_empty(error_stack)) {
      failure = "leavegen failed to write the generation's report";
    }
    string_builder_destroy(leave_gen_sb);
    free(report_name);
    free(report_name_prefix);
  }

  if (failure) {
    error_stack_print_and_reset(error_stack);
    if (!lg_shared_data->postgen_error) {
      lg_shared_data->postgen_error = get_formatted_string(
          "%s (generation %d)", failure, lg_shared_data->gens_completed);
    }
  }

  error_stack_destroy(error_stack);
  free(gen_labeled_klv_filename);
  free(gen_labeled_klv_name);
  free(label);
  free(leaves_filename);
}

void postgen_prebroadcast_func(void *data) {
  AutoplaySharedData *shared_data = (AutoplaySharedData *)data;
  LeavegenSharedData *lg_shared_data = shared_data->leavegen_shared_data;
  rack_list_write_to_klv(lg_shared_data->rack_list, lg_shared_data->ld,
                         lg_shared_data->klv);
  // The direct RackList read that contribute's leave_generation executor
  // needs (birdtest's PLAN.md, "Leave generation on the client"): the
  // results go back in the task's JSON response rather than through a file.
  // Only that run reads it, and on a full rack list it is hundreds of
  // megabytes, so a run that writes its files skips it.
  if (!lg_shared_data->write_files) {
    autoplay_results_set_leave_results_json(
        lg_shared_data->primary_autoplay_results,
        rack_list_get_rack_equity_json(lg_shared_data->rack_list,
                                       lg_shared_data->ld));
  }
  lg_shared_data->gens_completed++;

  // Get total game data.
  autoplay_results_consolidate(lg_shared_data->autoplay_results_list,
                               shared_data->num_threads,
                               lg_shared_data->primary_autoplay_results);

  // Get generational game data
  autoplay_results_reset(lg_shared_data->gen_autoplay_results);
  autoplay_results_consolidate(lg_shared_data->autoplay_results_list,
                               shared_data->num_threads,
                               lg_shared_data->gen_autoplay_results);

  for (int i = 0; i < shared_data->num_threads; i++) {
    autoplay_results_reset(lg_shared_data->autoplay_results_list[i]);
  }

  if (lg_shared_data->write_files) {
    leavegen_write_generation_files(shared_data);
  }

  // Reset data for the next generation.
  if (lg_shared_data->gens_completed < lg_shared_data->num_gens) {
    rack_list_reset(
        lg_shared_data->rack_list,
        lg_shared_data->min_rack_targets[lg_shared_data->gens_completed]);
    lg_shared_data->gen_start_games = shared_data->iter_count;
  }
}

// Whether a game pair's observations go to the validation accumulator:
// a deterministic hash of the pair's number rather than its position in
// the sequence, so no periodic structure in the schedule lines up with
// the split.
static bool pat_gen_pair_is_validation(uint64_t game_number) {
  uint64_t z = game_number + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= z >> 31;
  return (z % PAT_GEN_HELDOUT_EVERY) == 0;
}

// Per-observation ridge strength for the PAT regression, in
// (points per feature unit)^2.
static const double PAT_GEN_RIDGE_LAMBDA = 1.0;

// Runs single-threaded at the PAT generation boundary while every
// worker is parked in checkpoint_wait: consolidates the per-thread
// regressions, refits the weights (rewriting the live PATWeights that
// every subsequent gen_load_position re-reads), snapshots the generation's
// weights and a fit report, and extends the game budget for the next
// generation.
void pat_postgen_prebroadcast_func(void *data) {
  AutoplaySharedData *shared_data = (AutoplaySharedData *)data;
  PATGenSharedData *pat_gen_shared_data = shared_data->pat_gen_shared_data;

  // Heap-allocated: each accumulator is a few hundred KB and this runs on
  // a worker thread's stack, next to the solver's own matrix.
  PATRegression *total_regression_ptr = malloc_or_die(sizeof(PATRegression));
  PATRegression *heldout_regression_ptr = malloc_or_die(sizeof(PATRegression));
  pat_regression_reset(total_regression_ptr);
  pat_regression_reset(heldout_regression_ptr);
  for (int thread_index = 0; thread_index < pat_gen_shared_data->num_threads;
       thread_index++) {
    pat_regression_merge(total_regression_ptr,
                         &pat_gen_shared_data->regressions[thread_index]);
    pat_regression_reset(&pat_gen_shared_data->regressions[thread_index]);
    pat_regression_merge(
        heldout_regression_ptr,
        &pat_gen_shared_data->heldout_regressions[thread_index]);
    pat_regression_reset(
        &pat_gen_shared_data->heldout_regressions[thread_index]);
  }
#define total_regression (*total_regression_ptr)
#define heldout_regression (*heldout_regression_ptr)
  PATWeights *pat = pat_gen_shared_data->pat;
  const double validation_loaded_mse =
      pat_regression_installed_mse(&heldout_regression, pat);
  const double validation_baseline_mse =
      pat_regression_baseline_mse(&heldout_regression);
  const PATSolveResult solve_result = pat_regression_solve_into_weights(
      &total_regression, PAT_GEN_RIDGE_LAMBDA, pat);
  const double validation_fit_mse =
      pat_regression_installed_mse(&heldout_regression, pat);

  pat_gen_shared_data->gens_completed++;

  char *gen_labeled_pat_name =
      get_formatted_string("%s_gen_%d", pat_gen_shared_data->output_name,
                           pat_gen_shared_data->gens_completed);

  ErrorStack *error_stack = error_stack_create();
  pat_write(pat_gen_shared_data->pat, pat_gen_shared_data->data_paths,
            gen_labeled_pat_name, error_stack);
  if (!error_stack_is_empty(error_stack)) {
    error_stack_print_and_reset(error_stack);
    log_fatal("patgen failed to write weights to file");
  }

  StringBuilder *report_sb = string_builder_create();
  string_builder_add_formatted_string(
      report_sb, "PAT generation %d\nSeconds: %f\nObservations: %llu\n",
      pat_gen_shared_data->gens_completed,
      ctimer_elapsed_seconds(&shared_data->timer),
      (unsigned long long)solve_result.num_observations);
  if (solve_result.solved) {
    string_builder_add_formatted_string(
        report_sb,
        "Intercept (mean reply baseline): %f\nFit MSE: %f\nBaseline MSE: "
        "%f\nValidation observations: %llu\nValidation baseline MSE: "
        "%f\nValidation MSE, loaded weights (intercept refit): %f\n"
        "Validation MSE, installed weights (intercept refit): %f\n",
        solve_result.intercept, solve_result.mean_squared_error,
        solve_result.baseline_mean_squared_error,
        (unsigned long long)heldout_regression.num_observations,
        validation_baseline_mse, validation_loaded_mse, validation_fit_mse);
    string_builder_add_string(report_sb,
                              "\nfeature,raw_coefficient,applied_weight\n");
    char feature_name[64];
    for (int feature_index = 0; feature_index < PAT_NUM_FEATURES;
         feature_index++) {
      pat_feature_name(feature_index, feature_name, sizeof(feature_name));
      string_builder_add_formatted_string(
          report_sb, "%s,%f,%d\n", feature_name,
          solve_result.coefficients[feature_index],
          pat_get_weight(pat_gen_shared_data->pat, feature_index));
    }
  } else {
    string_builder_add_string(
        report_sb, "The regression could not be solved; the weights were "
                   "left unchanged.\n");
  }

  char *gen_labeled_pat_filename = data_filepaths_get_writable_filename(
      pat_gen_shared_data->data_paths, gen_labeled_pat_name,
      DATA_FILEPATH_TYPE_PAT, error_stack);
  if (!error_stack_is_empty(error_stack)) {
    error_stack_print_and_reset(error_stack);
    log_fatal("patgen failed to build the report filename");
  }
  char *report_name_prefix =
      cut_off_after_last_char(gen_labeled_pat_filename, '.');
  char *report_name = get_formatted_string("%s_report.txt", report_name_prefix);
  write_string_to_file(report_name, "wb", string_builder_peek(report_sb),
                       error_stack);
  if (!error_stack_is_empty(error_stack)) {
    error_stack_print_and_reset(error_stack);
    log_fatal("patgen failed to write the fit report to file");
  }

  string_builder_destroy(report_sb);
  error_stack_destroy(error_stack);
#undef total_regression
#undef heldout_regression
  free(total_regression_ptr);
  free(heldout_regression_ptr);
  free(report_name);
  free(report_name_prefix);
  free(gen_labeled_pat_filename);
  free(gen_labeled_pat_name);

  // Extend the game budget for the next generation. Every worker is parked
  // in checkpoint_wait, so this is safe without the iter mutex.
  if (pat_gen_shared_data->gens_completed < pat_gen_shared_data->num_gens) {
    shared_data->max_iter_count +=
        pat_gen_shared_data->games_per_gen[pat_gen_shared_data->gens_completed];
  }
}

// Forced-opening POOL (2026-11-27, opening six-pass survival test):
//   MAGPIE_OB_POOL=<csv>  lines rack,weight,move  (header line "rack,..." skipped;
//                          move = magpie text: "pass", "ex ABC", "8H WORD")
// Each game draws one entry with probability weight / sum(weight), from a hash of
// the game seed (deterministic per game), and player 0 starts with that rack and
// plays that move on turn 0. Loaded once per process.
typedef struct ObPoolEntry {
  char rack[16];
  char move[48];
} ObPoolEntry;
static ObPoolEntry *g_ob_pool = NULL;
static double *g_ob_pool_cum = NULL;
static int g_ob_pool_n = 0;
static pthread_once_t g_ob_pool_once = PTHREAD_ONCE_INIT;

static void ob_pool_load(void) {
  const char *path = getenv("MAGPIE_OB_POOL");
  FILE *f = path ? fopen(path, "r") : NULL;
  if (!f) {
    log_fatal("MAGPIE_OB_POOL: cannot open '%s'", path ? path : "(unset)");
  }
  int cap = 1 << 16;
  g_ob_pool = malloc_or_die(sizeof(ObPoolEntry) * cap);
  g_ob_pool_cum = malloc_or_die(sizeof(double) * cap);
  char line[256];
  double cum = 0.0;
  while (fgets(line, sizeof(line), f)) {
    line[strcspn(line, "\r\n")] = '\0';
    if (line[0] == '\0' || strncmp(line, "rack,", 5) == 0) {
      continue;
    }
    char *c1 = strchr(line, ',');
    char *c2 = c1 ? strchr(c1 + 1, ',') : NULL;
    if (!c1 || !c2 || c1 - line >= 16 || strlen(c2 + 1) >= 48 || c2[1] == '\0') {
      log_fatal("MAGPIE_OB_POOL: bad line '%s'", line);
    }
    *c1 = '\0';
    *c2 = '\0';
    const double w = strtod(c1 + 1, NULL);
    if (!(w > 0.0)) {
      continue;
    }
    if (g_ob_pool_n == cap) {
      cap *= 2;
      g_ob_pool = realloc_or_die(g_ob_pool, sizeof(ObPoolEntry) * cap);
      g_ob_pool_cum = realloc_or_die(g_ob_pool_cum, sizeof(double) * cap);
    }
    snprintf(g_ob_pool[g_ob_pool_n].rack, sizeof(g_ob_pool[0].rack), "%s", line);
    snprintf(g_ob_pool[g_ob_pool_n].move, sizeof(g_ob_pool[0].move), "%s", c2 + 1);
    cum += w;
    g_ob_pool_cum[g_ob_pool_n++] = cum;
  }
  fclose(f);
  if (g_ob_pool_n == 0) {
    log_fatal("MAGPIE_OB_POOL: no entries with weight > 0 in '%s'", path);
  }
  log_warn("MAGPIE_OB_POOL: %d entries, total weight %.6g", g_ob_pool_n, cum);
}

static int ob_pool_pick(uint64_t seed) {
  uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= z >> 31;
  const double u = (double)(z >> 11) * (1.0 / 9007199254740992.0) *
                   g_ob_pool_cum[g_ob_pool_n - 1];
  int lo = 0, hi = g_ob_pool_n - 1;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (g_ob_pool_cum[mid] > u) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
}

typedef struct AutoplayWorker {
  int worker_index;
  AutoplayArgs args;
  AutoplayResults *autoplay_results;
  AutoplaySharedData *shared_data;
  XoshiroPRNG *prng;
  int *min_rack_targets;
  SimCtx *sim_ctx;
  SimResults *sim_results;
  InferenceResults *inference_results;
  ErrorStack *error_stack;
  Rack target_played_tiles;
  Rack nontarget_known_rack;
  Rack target_known_rack;
  MoveList *move_lists[2];
  // Used only when a force table is active. Holds the full move list with
  // MOVE_RECORD_ALL so we can filter by leave profile.
  MoveList *force_move_list;
  // Large-capacity move list for empty-board cycle action enumeration. Per-
  // player move_lists are sized to num_plays (often 1), so MOVE_RECORD_ALL
  // there would prune to top-1. This list is sized to fit all moves at any
  // empty-board position (~127 exchanges + ~500 plays).
  MoveList *eb_move_list;
  // EB post-target picks by the bag models once tiles are down (2026-10-22).
  // Sized like the fill's post_ml (250000, MAGPIE_VMODEL_MOVE_CAP): a
  // mid-game position can have far more moves than eb_move_list's 2000, and a
  // truncated list drops exactly the buried moves the model exists to find.
  MoveList *eb_post_move_list;
  // Pre-computed leaves per move in force_move_list, populated once per turn
  // before the target-matching loop. Avoids 46M get_leave_for_move calls/turn
  // in the worst case (B1 optimization).
  Rack *force_leaves;
  uint32_t *force_leave_bitmaps;
  int force_leaves_capacity;
  // Endgame and pre-endgame solving; NULL when no player solves.
  AutoplaySolverCtx *solver_ctx;
  // Whether a solver chose the move this turn, so the positions recorder takes
  // the solver's analysis instead of the move list and sim results, which then
  // describe an earlier turn.
  bool turn_was_solved;
  // Whether a simulation ran this turn, so the positions recorder takes the
  // sim results only then. A simming player's turn with one legal play (a
  // forced pass) runs none, and sim_results still holds the last simulation
  // this worker ran -- another turn's, or another game's.
  bool turn_was_simmed;
  // Whether the positions recorder is active for this run. A static player
  // otherwise only ever ranks the one move it plays; this asks it to keep the
  // whole ranked list instead, the same way a simming player already does.
  bool captures_positions;
  // Forced opening (ported from fork branch opening-bingo, 2026-11-27; placement
  // calibration test, bots/winpct docs/t1_redo_plan.md step 1b). Read once per
  // `autoplay` command at worker creation, so a warm sync process can run many:
  //   MAGPIE_OB_TASKFILE=<path>  line 1 = P1 rack, line 2 = P1 opening move
  //   MAGPIE_OB_P1_RACK / MAGPIE_OB_P1_OPENING  one-shot env fallback
  // When active, player 0 starts every game with that rack (drawn from the full
  // bag) and plays that move on turn 0; the rest of the game is unchanged. Same
  // -seed -> game k has the same seed, so two moves using the same tiles see the
  // same draws (paired comparison).
  char ob_force_rack[16];
  char ob_force_opening[48];
  // Optional task-file line 3 (2026-11-30, spread-rule test): a CGP to start every
  // game from instead of the empty board. Player 0 = the CGP's player on turn, with
  // line 1's rack; player 1's rack is drawn from the remaining tiles with the game's
  // seed (paired across moves); line 2's move is forced on turn 0.
  char ob_start_cgp[1024];
  bool ob_active;
  Move ob_forced_move;
  bool ob_forced_move_ready;
  // MAGPIE_OB_POOL (per-game rack + move from a weighted pool) and
  // MAGPIE_OB_ABORT_ON_PLAY=1 (end the game at its first tile placement).
  bool ob_pool_active;
  bool ob_abort_on_play;
  // MAGPIE_EB_NATURAL=1 (2026-11-29, docs/opening_turns_redesign.md 6a): EB target-turn
  // recording on NATURAL positions. P1's rack from MAGPIE_OB_POOL, P2 a bag draw,
  // every turn before the target by the players' own policy (no pass-cycle forcing,
  // no opponent pass/exchange fork); a play before the target abandons the game.
  bool eb_natural;
  int eb_natural_k;  // MAGPIE_EB_NATURAL_K: mover racks per natural position (1..64)
  // MAGPIE_OB_GAME_OUT=<path>: one line per finished game, appended with a single
  // write() (O_APPEND) so the threads' lines never interleave:
  //   game_number,seed,p0_score,p1_score,p0_result (2 win / 1 tie / 0 loss),turns
  // game_number = iter_count: the same -seed gives game k the same seed in every
  // run, so the rows of two runs pair up by game_number. -1 when unset.
  int ob_game_out_fd;
  // MAGPIE_EB_FINAL_OUT (2026-11-27): one line per emitted EB target row with both
  // players' FINAL racks and scores (the strata rows have the outcome only).
  int eb_final_out_fd;
} AutoplayWorker;

AutoplayWorker *autoplay_worker_create(const AutoplayArgs *args,
                                       const AutoplayResults *target,
                                       int worker_index,
                                       AutoplaySharedData *shared_data) {
  AutoplayWorker *autoplay_worker = malloc_or_die(sizeof(AutoplayWorker));
  autoplay_worker->args = *args;
  autoplay_worker->captures_positions =
      (autoplay_results_get_options(target) &
       autoplay_results_build_option(AUTOPLAY_RECORDER_TYPE_POSITION)) != 0;
  // A static player normally only needs a move list capacity of 1 (0 plies
  // indicates static equity), but position capture wants the whole ranked
  // list up to the job's reporting cap, the same as a simming player's
  // num_plays already provides.
  // Each seat to its own cap: the players may report different numbers.
  const int p1_play_cap =
      autoplay_worker->captures_positions ? args->position_play_caps[0] : 0;
  const int p2_play_cap =
      autoplay_worker->captures_positions ? args->position_play_caps[1] : 0;
  if (autoplay_worker->args.p1_sim_args.num_plays == 0) {
    autoplay_worker->args.p1_sim_args.num_plays = 1;
  }
  if (autoplay_worker->args.p2_sim_args.num_plays == 0) {
    autoplay_worker->args.p2_sim_args.num_plays = 1;
  }
  if (autoplay_worker->args.p1_sim_args.num_plays < p1_play_cap) {
    autoplay_worker->args.p1_sim_args.num_plays = p1_play_cap;
  }
  if (autoplay_worker->args.p2_sim_args.num_plays < p2_play_cap) {
    autoplay_worker->args.p2_sim_args.num_plays = p2_play_cap;
  }
  // A captured position keeps the opponent's most drawn inferred leaves,
  // which inference lists only when asked to keep a list of them; nothing
  // else in autoplay asks.
  if (autoplay_worker->captures_positions) {
    SimArgs *seats[] = {&autoplay_worker->args.p1_sim_args,
                        &autoplay_worker->args.p2_sim_args};
    for (int i = 0; i < 2; i++) {
      if (seats[i]->inference_args.leave_list_capacity <
          AUTOPLAY_CAPTURED_INFERENCE_LEAVES) {
        seats[i]->inference_args.leave_list_capacity =
            AUTOPLAY_CAPTURED_INFERENCE_LEAVES;
      }
    }
  }
  autoplay_worker->worker_index = worker_index;
  autoplay_worker->autoplay_results =
      autoplay_results_create_empty_copy(target);
  autoplay_worker->prng = NULL;
  if (shared_data->leavegen_shared_data) {
    autoplay_worker->prng = prng_create(0);
    autoplay_shared_data_copy_to_dst_and_jump(shared_data,
                                              autoplay_worker->prng);
  }
  autoplay_worker->shared_data = shared_data;
  autoplay_worker->sim_ctx = NULL;
  const AutoplayArgs *ap_args = &autoplay_worker->args;

  autoplay_worker->move_lists[0] =
      move_list_create(ap_args->p1_sim_args.num_plays);
  autoplay_worker->move_lists[1] =
      move_list_create(ap_args->p2_sim_args.num_plays);
  autoplay_worker->force_move_list = NULL;
  autoplay_worker->force_leaves = NULL;
  autoplay_worker->force_leave_bitmaps = NULL;
  autoplay_worker->force_leaves_capacity = 0;
  if (shared_data->force_table) {
    int cap = 32768;
    const char *cap_env = getenv("MAGPIE_FORCE_MOVE_SCAN_CAP");
    if (cap_env != NULL) {
      int v = atoi(cap_env);
      if (v >= 100 && v <= 1000000) cap = v;
    }
    autoplay_worker->force_move_list = move_list_create(cap);
    autoplay_worker->force_leaves_capacity = cap;
    autoplay_worker->force_leaves =
        malloc_or_die(sizeof(Rack) * (size_t)cap);
    autoplay_worker->force_leave_bitmaps =
        malloc_or_die(sizeof(uint32_t) * (size_t)cap);
  }
  autoplay_worker->eb_move_list = NULL;
  if (shared_data->eb_branch_active || shared_data->vmodel_any_loaded) {
    // Sized to match force_leaves_capacity when force-table is active so the
    // T6 force-target append can consider plays past the top-2000 by equity
    // (rare-leave plays often sit much deeper in the equity-sorted list).
    int eb_cap =
        autoplay_worker->force_leaves_capacity > 0 ? autoplay_worker->force_leaves_capacity : 2000;
    autoplay_worker->eb_move_list = move_list_create(eb_cap);
  }
  autoplay_worker->eb_post_move_list = NULL;
  // Same recorder condition as game_runner->eb_active.
  // Also for MAGPIE_SELFPLAY_VMODEL: regular games' model picks use this list.
  if ((shared_data->empty_board_recorder != NULL ||
       shared_data->empty_board_strata_recorder != NULL ||
       shared_data->selfplay_vmodel) &&
      shared_data->vmodel_bags_any_loaded) {
    int post_cap = 250000;
    const char *e = getenv("MAGPIE_VMODEL_MOVE_CAP");
    if (e != NULL) {
      int v = atoi(e);
      if (v >= 1000 && v <= 1000000) post_cap = v;
    }
    autoplay_worker->eb_post_move_list = move_list_create(post_cap);
  }

  autoplay_worker->sim_results = NULL;
  autoplay_worker->inference_results = NULL;
  autoplay_worker->error_stack = NULL;
  autoplay_worker->solver_ctx = NULL;
  autoplay_worker->turn_was_solved = false;
  autoplay_worker->turn_was_simmed = false;

  // Forced opening (see the struct). Worker creation runs in the main thread
  // before the threads start, so getenv / reading the task file is safe here.
  autoplay_worker->ob_active = false;
  autoplay_worker->ob_force_rack[0] = '\0';
  autoplay_worker->ob_force_opening[0] = '\0';
  autoplay_worker->ob_start_cgp[0] = '\0';
  autoplay_worker->ob_forced_move_ready = false;
  const char *ob_taskfile = getenv("MAGPIE_OB_TASKFILE");
  if (ob_taskfile && ob_taskfile[0] != '\0') {
    FILE *tf = fopen(ob_taskfile, "r");
    if (!tf) {
      log_fatal("forced opening: cannot open MAGPIE_OB_TASKFILE '%s'",
                ob_taskfile);
    }
    if (fgets(autoplay_worker->ob_force_rack,
              sizeof(autoplay_worker->ob_force_rack), tf) &&
        fgets(autoplay_worker->ob_force_opening,
              sizeof(autoplay_worker->ob_force_opening), tf)) {
      autoplay_worker->ob_force_rack[strcspn(autoplay_worker->ob_force_rack,
                                             "\r\n")] = '\0';
      autoplay_worker->ob_force_opening[strcspn(
          autoplay_worker->ob_force_opening, "\r\n")] = '\0';
      autoplay_worker->ob_active = autoplay_worker->ob_force_rack[0] != '\0' &&
                                   autoplay_worker->ob_force_opening[0] != '\0';
      if (fgets(autoplay_worker->ob_start_cgp,
                sizeof(autoplay_worker->ob_start_cgp), tf)) {
        autoplay_worker->ob_start_cgp[strcspn(autoplay_worker->ob_start_cgp,
                                              "\r\n")] = '\0';
      }
    }
    fclose(tf);
    if (!autoplay_worker->ob_active) {
      log_fatal("forced opening: task file '%s' needs line 1 = rack, line 2 = "
                "opening move",
                ob_taskfile);
    }
  } else {
    const char *er = getenv("MAGPIE_OB_P1_RACK");
    const char *eo = getenv("MAGPIE_OB_P1_OPENING");
    if (er && er[0] != '\0' && eo && eo[0] != '\0') {
      snprintf(autoplay_worker->ob_force_rack,
               sizeof(autoplay_worker->ob_force_rack), "%s", er);
      snprintf(autoplay_worker->ob_force_opening,
               sizeof(autoplay_worker->ob_force_opening), "%s", eo);
      autoplay_worker->ob_active = true;
    }
  }
  autoplay_worker->ob_game_out_fd = -1;
  const char *ob_game_out = getenv("MAGPIE_OB_GAME_OUT");
  if (ob_game_out && ob_game_out[0] != '\0') {
    autoplay_worker->ob_game_out_fd =
        open(ob_game_out, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (autoplay_worker->ob_game_out_fd < 0) {
      log_fatal("forced opening: cannot open MAGPIE_OB_GAME_OUT '%s'",
                ob_game_out);
    }
  }
  autoplay_worker->eb_final_out_fd = -1;
  const char *eb_final_out = getenv("MAGPIE_EB_FINAL_OUT");
  if (eb_final_out && eb_final_out[0] != '\0') {
    autoplay_worker->eb_final_out_fd =
        open(eb_final_out, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (autoplay_worker->eb_final_out_fd < 0) {
      log_fatal("cannot open MAGPIE_EB_FINAL_OUT '%s'", eb_final_out);
    }
  }
  const char *ob_pool = getenv("MAGPIE_OB_POOL");
  autoplay_worker->ob_pool_active = ob_pool && ob_pool[0] != '\0';
  if (autoplay_worker->ob_pool_active) {
    if (autoplay_worker->ob_active) {
      log_fatal("MAGPIE_OB_POOL cannot be combined with MAGPIE_OB_TASKFILE / _P1_RACK");
    }
    pthread_once(&g_ob_pool_once, ob_pool_load);
  }
  const char *ob_abort = getenv("MAGPIE_OB_ABORT_ON_PLAY");
  autoplay_worker->ob_abort_on_play = ob_abort && strcmp(ob_abort, "1") == 0;
  const char *eb_nat = getenv("MAGPIE_EB_NATURAL");
  autoplay_worker->eb_natural = eb_nat && strcmp(eb_nat, "1") == 0;
  if (autoplay_worker->eb_natural) {
    // MAGPIE_OB_POOL is OPTIONAL: with it P1's rack + T1 move come from the pool
    // (speed-up, valid only if the pool = the T1 policy's own scoreless choices);
    // without it P1 gets a natural deal and the T1 model picks (exact).
    const char *pcr = getenv("MAGPIE_PASS_CYCLE_RACKS");
    if (pcr && pcr[0] != '\0') {
      log_fatal("MAGPIE_EB_NATURAL=1 cannot be combined with MAGPIE_PASS_CYCLE_RACKS");
    }
    if (autoplay_worker->ob_abort_on_play) {
      log_fatal("MAGPIE_EB_NATURAL=1 has its own abort rule (a play BEFORE the target); "
                "unset MAGPIE_OB_ABORT_ON_PLAY");
    }
    if (autoplay_worker->eb_final_out_fd < 0) {
      log_fatal("MAGPIE_EB_NATURAL=1 needs MAGPIE_EB_FINAL_OUT (position id, rack k, "
                "category, opponent racks per row)");
    }
  }
  autoplay_worker->eb_natural_k = 1;
  const char *eb_nat_k = getenv("MAGPIE_EB_NATURAL_K");
  if (eb_nat_k && eb_nat_k[0] != '\0') {
    autoplay_worker->eb_natural_k = atoi(eb_nat_k);
    if (autoplay_worker->eb_natural_k < 1 || autoplay_worker->eb_natural_k > 64) {
      log_fatal("MAGPIE_EB_NATURAL_K must be 1..64, got '%s'", eb_nat_k);
    }
  }

  const bool any_player_sims =
      ap_args->p1_sim_args.num_plies > 0 || ap_args->p2_sim_args.num_plies > 0;
  const bool any_player_uses_play_chooser =
      ap_args->use_play_chooser[0] || ap_args->use_play_chooser[1];
  // PlayChooser needs an error stack. The remaining objects are specific to
  // the legacy autoplay simmer.
  if (any_player_uses_play_chooser) {
    autoplay_worker->error_stack = error_stack_create();
  }
  if (shared_data->solver_tt) {
    autoplay_worker->solver_ctx = autoplay_solver_ctx_create();
    if (autoplay_worker->error_stack == NULL) {
      autoplay_worker->error_stack = error_stack_create();
    }
  }
  if (any_player_sims) {
    autoplay_worker->sim_results = sim_results_create(ap_args->cutoff);
    autoplay_worker->inference_results = inference_results_create(NULL);
    if (autoplay_worker->error_stack == NULL) {
      autoplay_worker->error_stack = error_stack_create();
    }
    rack_set_dist_size_and_reset(&autoplay_worker->target_played_tiles,
                                 ld_get_size(ap_args->game_args->ld));
    rack_set_dist_size_and_reset(&autoplay_worker->nontarget_known_rack,
                                 ld_get_size(ap_args->game_args->ld));
    rack_set_dist_size_and_reset(&autoplay_worker->target_known_rack,
                                 ld_get_size(ap_args->game_args->ld));
  }

  return autoplay_worker;
}

void autoplay_worker_destroy(AutoplayWorker *autoplay_worker) {
  if (!autoplay_worker) {
    return;
  }
  if (autoplay_worker->ob_game_out_fd >= 0) {
    close(autoplay_worker->ob_game_out_fd);
  }
  if (autoplay_worker->eb_final_out_fd >= 0) {
    close(autoplay_worker->eb_final_out_fd);
  }
  autoplay_results_destroy(autoplay_worker->autoplay_results);
  prng_destroy(autoplay_worker->prng);
  sim_ctx_destroy(autoplay_worker->sim_ctx);
  sim_results_destroy(autoplay_worker->sim_results);
  inference_results_destroy(autoplay_worker->inference_results);
  autoplay_solver_ctx_destroy(autoplay_worker->solver_ctx);
  error_stack_destroy(autoplay_worker->error_stack);
  move_list_destroy(autoplay_worker->move_lists[0]);
  move_list_destroy(autoplay_worker->move_lists[1]);
  move_list_destroy(autoplay_worker->force_move_list);
  move_list_destroy(autoplay_worker->eb_move_list);
  move_list_destroy(autoplay_worker->eb_post_move_list);
  free(autoplay_worker->force_leaves);
  free(autoplay_worker->force_leave_bitmaps);
  free(autoplay_worker);
}

// forced_racks is optional (num_forced_racks 0 for an unrestricted run) and
// is passed straight through to rack_list_create; see its documentation for
// what it does. Pushes to error_stack and returns NULL if a forced rack is
// malformed or duplicated.
LeavegenSharedData *leavegen_shared_data_create(
    AutoplayResults *primary_autoplay_results,
    AutoplayResults **autoplay_results_list, const LetterDistribution *ld,
    const char *data_paths, KLV *klv, int number_of_threads, int num_gens,
    int *min_rack_targets, const char *const *forced_racks,
    int num_forced_racks, ErrorStack *error_stack) {
  LeavegenSharedData *shared_data = malloc_or_die(sizeof(LeavegenSharedData));

  shared_data->num_gens = num_gens;
  shared_data->gens_completed = 0;
  shared_data->write_files = true;
  shared_data->postgen_error = NULL;
  shared_data->gen_start_games = 0;
  shared_data->klv = klv;
  shared_data->gen_autoplay_results =
      autoplay_results_create_empty_copy(primary_autoplay_results);
  shared_data->primary_autoplay_results = primary_autoplay_results;
  shared_data->autoplay_results_list = autoplay_results_list;
  shared_data->ld = ld;
  shared_data->data_paths = data_paths;
  shared_data->min_rack_targets = min_rack_targets;
  shared_data->rack_list = rack_list_create(
      ld, min_rack_targets[0], forced_racks, num_forced_racks, error_stack);
  if (!error_stack_is_empty(error_stack)) {
    autoplay_results_destroy(shared_data->gen_autoplay_results);
    free(shared_data);
    return NULL;
  }
  shared_data->postgen_checkpoint =
      checkpoint_create(number_of_threads, postgen_prebroadcast_func);
  return shared_data;
}

// Use NULL for the KLV when not running in leave gen mode. forced_racks and
// num_forced_racks are only meaningful when klv is non-NULL (see
// leavegen_shared_data_create); pushes to error_stack and returns NULL on
// the same conditions that function does.
AutoplaySharedData *
autoplay_shared_data_create(const AutoplayArgs *args, int num_autoplay_threads,
                            const uint64_t first_gen_num_games,
                            AutoplayResults *primary_autoplay_results,
                            AutoplayResults **autoplay_results_list, KLV *klv,
                            int num_gens, int *min_rack_targets,
                            const char *const *forced_racks,
                            int num_forced_racks, ErrorStack *error_stack) {
  AutoplaySharedData *shared_data = malloc_or_die(sizeof(AutoplaySharedData));
  shared_data->num_threads = num_autoplay_threads;
  shared_data->print_interval = args->print_interval;
  ctimer_start(&shared_data->timer);
  shared_data->max_iter_count = first_gen_num_games;
  shared_data->seed = args->seed;
  shared_data->prng = prng_create(args->seed);
  shared_data->iter_count = 0;
  cpthread_mutex_init(&shared_data->iter_mutex);
  shared_data->iter_count_completed = 0;
  cpthread_mutex_init(&shared_data->iter_completed_mutex);
  shared_data->thread_control = args->thread_control;
  shared_data->leavegen_shared_data = NULL;
  shared_data->solver_tt = NULL;
  shared_data->solver_num_threads = 1;
  if (args->type == AUTOPLAY_TYPE_DEFAULT &&
      (autoplay_solver_settings_solves(&args->solver_settings[0]) ||
       autoplay_solver_settings_solves(&args->solver_settings[1]))) {
    shared_data->solver_tt =
        transposition_table_create(args->solver_tt_fraction_of_mem);
  }
  shared_data->pat_gen_shared_data = NULL;
  if (klv) {
    shared_data->leavegen_shared_data = leavegen_shared_data_create(
        primary_autoplay_results, autoplay_results_list, args->game_args->ld,
        args->data_paths, klv, num_autoplay_threads, num_gens, min_rack_targets,
        forced_racks, num_forced_racks, error_stack);
    if (!error_stack_is_empty(error_stack)) {
      prng_destroy(shared_data->prng);
      transposition_table_destroy(shared_data->solver_tt);
      free(shared_data);
      return NULL;
    }
    shared_data->leavegen_shared_data->write_files = args->leavegen_write_files;
  }
  shared_data->force_table = NULL;
  shared_data->ld = args->game_args->ld;
  const char *ft_path = args->force_table_path;
  if (!ft_path || ft_path[0] == '\0') {
    // Fallback for testing before CLI flag is wired: env var.
    ft_path = getenv("MAGPIE_FORCE_TABLE");
  }
  if (ft_path && ft_path[0] != '\0') {
    shared_data->force_table =
        force_table_create(ft_path, args->game_args->ld);
  }
  // Optional resume: replay W/L state from a prior run's
  // force_remaining.csv dump. Cross-session iteration without losing
  // drain progress.
  const char *resume_path = getenv("MAGPIE_FORCE_TABLE_RESUME");
  if (resume_path && resume_path[0] != '\0' &&
      shared_data->force_table != NULL) {
    force_table_resume_from_dump(shared_data->force_table, resume_path,
                                  args->game_args->ld);
  }
  // Sign sampling for the index_build catalog. Sized off the force table, so it
  // must happen after force_table_create and before any worker starts.
  if (shared_data->force_table != NULL) {
    const char *ib = getenv("MAGPIE_PP_INDEX_BUILD");
    if (ib && ib[0] == '1') {
      if (pp_sign_cap_init(shared_data->force_table)) {
        log_warn("pp_index: sign cap %d playouts/cell over %d targets "
                 "(MAGPIE_PP_SIGN_CAP=0 to disable)",
                 g_pp_sign_cap, g_pp_sign_count_n);
      } else {
        log_warn("pp_index: sign cap DISABLED -- every catalog row plays a "
                 "full game (the 2h/rung path)");
      }
    }
  }
  shared_data->stop_on_force_exhaust =
      shared_data->force_table != NULL &&
      getenv("MAGPIE_FORCE_STOP_ON_EXHAUST") != NULL;
  // Snapshot initial total deficit for the rare_frac adaptive ramp's
  // completion-ratio denominator. Done once at startup; stays constant.
  if (shared_data->force_table != NULL) {
    shared_data->initial_total_deficit =
        force_table_total_remaining(shared_data->force_table);
  }

  shared_data->opening_pass_table = NULL;
  const char *op_path = getenv("MAGPIE_OPENING_PASS_TABLE");
  if (op_path && op_path[0] != '\0') {
    shared_data->opening_pass_table =
        opening_pass_table_create(op_path, args->game_args->ld);
    const char *resume_path = getenv("MAGPIE_OPENING_PASS_RESUME");
    if (shared_data->opening_pass_table && resume_path &&
        resume_path[0] != '\0') {
      opening_pass_table_resume(shared_data->opening_pass_table, resume_path);
    }
  }
  shared_data->stop_on_opening_pass_complete =
      shared_data->opening_pass_table != NULL &&
      getenv("MAGPIE_OPENING_PASS_STOP_ON_COMPLETE") != NULL;

  shared_data->pass_cycle_table = NULL;
  const char *pc_racks = getenv("MAGPIE_PASS_CYCLE_RACKS");
  const char *pc_out = getenv("MAGPIE_PASS_CYCLE_OUT");
  if (pc_racks && pc_racks[0] != '\0' && pc_out && pc_out[0] != '\0') {
    shared_data->pass_cycle_table =
        pass_cycle_table_create(pc_racks, pc_out);
  }

  shared_data->pass_pool = NULL;
  shared_data->exch_pool = NULL;
  shared_data->bingo_pool = NULL;
  shared_data->play_pool = NULL;
  shared_data->play_index = NULL;
  shared_data->rare_rack_cells = NULL;
  // Parse target turn first; rare_target_player is derived from its parity.
  shared_data->eb_target_turn = 6;
  const char *eb_target = getenv("MAGPIE_EB_TARGET_TURN");
  if (eb_target && eb_target[0] != '\0') {
    const int t = atoi(eb_target);
    if (t >= 1 && t <= 6) {
      shared_data->eb_target_turn = t;
    } else {
      fprintf(stderr,
              "empty_board: invalid MAGPIE_EB_TARGET_TURN=%s (must be 1..6); "
              "using default 6\n", eb_target);
    }
  }
  // Recording player parity: T_odd = P1 (index 0), T_even = P2 (index 1).
  shared_data->rare_target_player =
      (shared_data->eb_target_turn % 2 == 1) ? 0 : 1;
  fprintf(stderr, "empty_board: target turn = T%d (recording player = P%d)\n",
          shared_data->eb_target_turn,
          shared_data->rare_target_player + 1);
  shared_data->rare_frac_min = 0.20;
  shared_data->rare_frac_max = 0.60;
  // Legacy single-value override: both MIN and MAX set to the same value.
  const char *rare_frac_env = getenv("MAGPIE_EB_RARE_FRAC");
  if (rare_frac_env && rare_frac_env[0] != '\0') {
    double f = atof(rare_frac_env);
    if (f >= 0.0 && f <= 1.0) {
      shared_data->rare_frac_min = f;
      shared_data->rare_frac_max = f;
    } else {
      fprintf(stderr,
              "empty_board: invalid MAGPIE_EB_RARE_FRAC=%s (must be in "
              "[0.0, 1.0]); ignored\n", rare_frac_env);
    }
  }
  // Per-bound overrides take precedence over the legacy single value.
  const char *rfmin = getenv("MAGPIE_EB_RARE_FRAC_MIN");
  if (rfmin && rfmin[0] != '\0') {
    double f = atof(rfmin);
    if (f >= 0.0 && f <= 1.0) shared_data->rare_frac_min = f;
  }
  const char *rfmax = getenv("MAGPIE_EB_RARE_FRAC_MAX");
  if (rfmax && rfmax[0] != '\0') {
    double f = atof(rfmax);
    if (f >= 0.0 && f <= 1.0) shared_data->rare_frac_max = f;
  }
  if (shared_data->rare_frac_max < shared_data->rare_frac_min) {
    shared_data->rare_frac_max = shared_data->rare_frac_min;
  }
  fprintf(stderr,
          "empty_board: rare-pool injection ramp = [%.2f .. %.2f] "
          "(quadratic in completion fraction)\n",
          shared_data->rare_frac_min, shared_data->rare_frac_max);
  shared_data->initial_total_deficit = 0;
  // Snapshot initial deficit AFTER the force_table is loaded; deferred
  // a few lines below where shared_data->force_table is set.
  const char *pp = getenv("MAGPIE_EB_PASS_POOL");
  if (pp && pp[0] != '\0') {
    shared_data->pass_pool = pass_cycle_table_create(pp, "/dev/null");
  }
  const char *ep = getenv("MAGPIE_EB_EXCH_POOL");
  if (ep && ep[0] != '\0') {
    shared_data->exch_pool = pass_cycle_table_create(ep, "/dev/null");
  }
  const char *bp = getenv("MAGPIE_EB_BINGO_POOL");
  if (bp && bp[0] != '\0') {
    shared_data->bingo_pool = pass_cycle_table_create(bp, "/dev/null");
  }
  const char *plp = getenv("MAGPIE_EB_PLAY_POOL");
  if (plp && plp[0] != '\0') {
    shared_data->play_pool = pass_cycle_table_create(plp, "/dev/null");
  }
  const char *rare_pool = getenv("MAGPIE_EB_RARE_POOL");
  if (rare_pool && rare_pool[0] != '\0' && shared_data->force_table) {
    shared_data->rare_rack_cells = rare_pool_create(
        rare_pool, shared_data->force_table, shared_data->ld);
  }
  // Optional bag-tile rare pool — merged into the same in-memory pool
  // so the deficit-aware sampler treats leave-cell and bag-cell racks
  // uniformly. If the leave-cell pool wasn't provided, this can stand
  // alone (rare_pool_create handles the first file).
  const char *bag_rare_pool = getenv("MAGPIE_EB_BAG_RARE_POOL");
  if (bag_rare_pool && bag_rare_pool[0] != '\0' && shared_data->force_table) {
    if (shared_data->rare_rack_cells) {
      rare_pool_load_more(shared_data->rare_rack_cells, bag_rare_pool,
                           shared_data->force_table, shared_data->ld);
    } else {
      shared_data->rare_rack_cells = rare_pool_create(
          bag_rare_pool, shared_data->force_table, shared_data->ld);
    }
  }
  // Cell-driven (rack, play) index. When set, supersedes the 5-pool
  // sampler at the recording turn (rack picked via deficit-aware
  // top-K cell scan; existing fanout consumes the chosen rack as
  // before).
  const char *play_index_dir = getenv("MAGPIE_PLAY_INDEX_DIR");
  if (play_index_dir && play_index_dir[0] != '\0' && shared_data->force_table) {
    shared_data->play_index = play_index_create(
        play_index_dir, shared_data->force_table, shared_data->ld);
  }

  // Phase 3: outcome-aware sampler priors. Loaded only when both the
  // priors path is set AND play_index is loaded (priors only have effect
  // through the play_index outcome-aware sampler).
  shared_data->outcome_priors = NULL;
  shared_data->outcome_priors_lambda = 1.0;
  const char *priors_path = getenv("MAGPIE_OUTCOME_PRIORS_PATH");
  if (priors_path && priors_path[0] != '\0' && shared_data->play_index) {
    shared_data->outcome_priors = outcome_priors_load(priors_path);
  }
  const char *priors_lambda_env = getenv("MAGPIE_EB_PRIOR_LAMBDA");
  if (priors_lambda_env && priors_lambda_env[0] != '\0') {
    shared_data->outcome_priors_lambda = atof(priors_lambda_env);
  }
  if (shared_data->outcome_priors) {
    fprintf(stderr,
            "outcome_priors: %d buckets loaded, lambda=%.3f\n",
            outcome_priors_num_buckets(shared_data->outcome_priors),
            shared_data->outcome_priors_lambda);
  }

  // Phase 4: late-stage targeted scheduler flag. Requires play_index.
  atomic_store_explicit(&shared_data->eb_late_stage, false,
                        memory_order_relaxed);
  // Threshold policy lives in the launcher (launch_eb_run.sh sets
  // MAGPIE_EB_AUTO_LATE_THRESHOLD). C default = 0 (disabled). When run
  // bare without the launcher, no auto-switch unless the env var is set.
  shared_data->eb_auto_late_threshold = 0.0;
  const char *late_stage_env = getenv("MAGPIE_EB_LATE_STAGE");
  if (late_stage_env && late_stage_env[0] == '1') {
    if (shared_data->play_index) {
      atomic_store_explicit(&shared_data->eb_late_stage, true,
                            memory_order_relaxed);
      fprintf(stderr, "eb_late_stage: ON (cell-driven targeted picker)\n");
    } else {
      fprintf(stderr,
              "eb_late_stage: requested but play_index not loaded; ignoring\n");
    }
  }
  const char *auto_thr_env = getenv("MAGPIE_EB_AUTO_LATE_THRESHOLD");
  if (auto_thr_env && auto_thr_env[0] != '\0') {
    shared_data->eb_auto_late_threshold = atof(auto_thr_env);
  }
  if (shared_data->play_index &&
      !atomic_load_explicit(&shared_data->eb_late_stage,
                            memory_order_relaxed) &&
      shared_data->eb_auto_late_threshold > 0.0) {
    fprintf(stderr,
            "eb_auto_late_switch: armed (threshold=%.4f credits/game)\n",
            shared_data->eb_auto_late_threshold);
  }

  // Phase 2 baseline: task-driven T6-from-scratch mode.
  shared_data->t6_baseline = NULL;
  const char *t6_task = getenv("MAGPIE_T6_BASELINE_TASK_FILE");
  const char *t6_out = getenv("MAGPIE_T6_BASELINE_OUT_FILE");
  const char *t6_pool = getenv("MAGPIE_T6_BASELINE_POOL_FILE");
  if (t6_task && t6_task[0] && t6_out && t6_out[0] &&
      t6_pool && t6_pool[0]) {
    shared_data->t6_baseline =
        t6_baseline_state_create(t6_task, t6_out, t6_pool);
    if (shared_data->t6_baseline) {
      fprintf(stderr,
              "t6_baseline: tasks=%s out=%s pool=%s\n",
              t6_task, t6_out, t6_pool);
    }
  }

  // Phase 0 capture: pre-T6 P1 rack + bag snapshot file.
  shared_data->pre_t6_capture_file = NULL;
  cpthread_mutex_init(&shared_data->pre_t6_capture_mutex);
  const char *pre_t6_capture = getenv("MAGPIE_PRE_T6_CAPTURE");
  if (pre_t6_capture && pre_t6_capture[0] != '\0') {
    shared_data->pre_t6_capture_file = fopen(pre_t6_capture, "w");
    if (shared_data->pre_t6_capture_file) {
      fprintf(shared_data->pre_t6_capture_file, "p1_rack,bag\n");
      fflush(shared_data->pre_t6_capture_file);
      fprintf(stderr,
              "pre_t6_capture: writing per-game P1-rack+bag to %s\n",
              pre_t6_capture);
    } else {
      fprintf(stderr,
              "pre_t6_capture: cannot open %s for write\n", pre_t6_capture);
    }
  }
  if (shared_data->pass_pool || shared_data->exch_pool ||
      shared_data->bingo_pool || shared_data->play_pool ||
      shared_data->rare_rack_cells) {
    fprintf(stderr,
            "empty_board: T%d source mix ENABLED (recording=P%d) — pools: "
            "pass=%s exch=%s bingo=%s play=%s rare=%s\n",
            shared_data->eb_target_turn,
            shared_data->rare_target_player + 1,
            shared_data->pass_pool ? "yes" : "no",
            shared_data->exch_pool ? "yes" : "no",
            shared_data->bingo_pool ? "yes" : "no",
            shared_data->play_pool ? "yes" : "no",
            shared_data->rare_rack_cells ? "yes" : "no");
    // Loud warning if any pool is missing — rack-class distribution at
    // TARGET will be skewed toward natural (pass-cycle pool) for the
    // missing 1/5 share(s).
    int missing = !shared_data->pass_pool + !shared_data->exch_pool +
                  !shared_data->bingo_pool + !shared_data->play_pool +
                  !shared_data->rare_rack_cells;
    if (missing > 0) {
      fprintf(stderr,
              "WARNING: %d of 5 pools NOT loaded — TARGET-turn rack "
              "distribution will be skewed (%d/5 = %.0f%% natural fallback). "
              "Load all 5 of MAGPIE_EB_{PASS,EXCH,BINGO,PLAY,RARE}_POOL "
              "for uniform 20/20/20/20/20 5-way mix.\n",
              missing, missing, missing * 20.0);
    }
  } else {
    fprintf(stderr,
            "WARNING: NO pools loaded — TARGET-turn racks will be 100%% "
            "natural (pass-cycle pool sample). Set "
            "MAGPIE_EB_{PASS,EXCH,BINGO,PLAY,RARE}_POOL for the 5-way mix.\n");
  }

  // V-model inference: load any number of .vmt files. Each declares its
  // own training turn (m->turn) and goes into the matching slot.
  for (int i = 0; i < 7; i++) {
    shared_data->vmodels[i] = NULL;
    shared_data->vmodel_picks[i] = NULL;
  }
  shared_data->vmodel_static_leaves = NULL;
  shared_data->vmodel_any_loaded = 0;
  shared_data->vmodel_picks_any_loaded = 0;
  {
    // Build a working list of paths from MAGPIE_VMODEL_PATHS (colon-
    // separated) plus the back-compat singleton MAGPIE_VMODEL_PATH.
    const char *paths_env = getenv("MAGPIE_VMODEL_PATHS");
    const char *single_env = getenv("MAGPIE_VMODEL_PATH");
    char *combined = NULL;
    size_t cap = 0;
    if (paths_env && paths_env[0] != '\0') {
      cap = strlen(paths_env) + 1;
      combined = malloc(cap);
      snprintf(combined, cap, "%s", paths_env);
    }
    if (single_env && single_env[0] != '\0') {
      size_t add = strlen(single_env) + 2;
      char *grown = realloc(combined, cap + add);
      if (!grown) log_fatal("vmodel: alloc fail");
      combined = grown;
      if (cap == 0) {
        snprintf(combined, add, "%s", single_env);
        cap = strlen(single_env) + 1;
      } else {
        cap--;  // drop terminator
        snprintf(combined + cap, add, ":%s", single_env);
        cap += add - 1;
      }
    }
    if (combined && combined[0] != '\0') {
      const char *l6 = getenv("MAGPIE_VMODEL_LEAVES_6");
      const char *l7 = getenv("MAGPIE_VMODEL_LEAVES_7");
      shared_data->vmodel_static_leaves = static_leaves_create(l6, l7);
      if (!shared_data->vmodel_static_leaves) {
        log_fatal("vmodel: static_leaves_create failed "
                  "(leaves_6=%s leaves_7=%s)",
                  l6 ? l6 : "(null)", l7 ? l7 : "(null)");
      }
      {
        const char *e = getenv("MAGPIE_VMODEL_HIER");
        g_vmh_use = (e && e[0] == '0') ? 0 : 1;
      }
      // A warm sync process runs several `autoplay` commands; the turn models
      // are process globals, so free the previous command's before loading
      // (the duplicate check below then still catches two files for one turn).
      for (int t = 0; t < 7; t++) {
        if (g_vmh_turn[t]) {
          vmodel_hier_destroy(g_vmh_turn[t]);
          g_vmh_turn[t] = NULL;
        }
      }
      char *saveptr = NULL;
      for (char *p = strtok_r(combined, ":", &saveptr); p;
           p = strtok_r(NULL, ":", &saveptr)) {
        if (p[0] == '\0') continue;
        const size_t pl = strlen(p);
        if (pl >= 4 && strcmp(p + pl - 4, ".vmh") == 0) {
          if (!g_vmh_use) continue;
          VModelHier *hm = vmodel_hier_create(p);
          if (!hm) log_fatal("vmodel: failed to load %s", p);
          if (hm->turn < 1 || hm->turn > 6)
            log_fatal("vmodel: %s has turn %d (export with --turn 1..6)", p, hm->turn);
          if (g_vmh_turn[hm->turn])
            log_fatal("vmodel: duplicate .vmh for turn %d (%s)", hm->turn, p);
          g_vmh_turn[hm->turn] = hm;
          shared_data->vmodel_any_loaded = 1;
          fprintf(stderr, "vmodel: loaded %s for T%d (hierarchical)\n", p, hm->turn);
          continue;
        }
        VModel *m = vmodel_create(p);
        if (!m) log_fatal("vmodel: failed to load %s", p);
        if (m->turn < 1 || m->turn > 6) {
          log_fatal("vmodel: model %s has unsupported turn %d (must be 1..6)",
                    p, m->turn);
        }
        if (shared_data->vmodels[m->turn]) {
          log_fatal("vmodel: duplicate model for turn %d (existing + %s)",
                    m->turn, p);
        }
        shared_data->vmodels[m->turn] = m;
        shared_data->vmodel_any_loaded = 1;
        fprintf(stderr, "vmodel: loaded %s for T%d\n", p, m->turn);
      }
    }
    free(combined);
  }

  // Bag-keyed V-model registry (endgame chain). MAGPIE_VMODEL_BAGS=<dir> loads
  // every *.vmt in the dir into vmodels_by_bag[m->bag]. The pre-endgame playout
  // (pp_playout_outcome) then picks moves with the model for the CURRENT unseen
  // count, replacing HastyBot below the bag being filled.
  for (int i = 0; i < VMODEL_MAX_BAG; i++) shared_data->vmodels_by_bag[i] = NULL;
  shared_data->vmodel_bags_any_loaded = 0;
  {
    const char *bags_dir = getenv("MAGPIE_VMODEL_BAGS");
    if (bags_dir && bags_dir[0] != '\0') {
      if (!shared_data->vmodel_static_leaves) {
        const char *l6 = getenv("MAGPIE_VMODEL_LEAVES_6");
        const char *l7 = getenv("MAGPIE_VMODEL_LEAVES_7");
        shared_data->vmodel_static_leaves = static_leaves_create(l6, l7);
        if (!shared_data->vmodel_static_leaves) {
          log_fatal("vmodel: static_leaves_create failed for MAGPIE_VMODEL_BAGS "
                    "(leaves_6=%s leaves_7=%s)", l6 ? l6 : "(null)",
                    l7 ? l7 : "(null)");
        }
      }
      DIR *d = opendir(bags_dir);
      if (!d) log_fatal("vmodel: cannot open MAGPIE_VMODEL_BAGS dir %s", bags_dir);
      struct dirent *de;
      int loaded = 0;
      {
        const char *e = getenv("MAGPIE_VMODEL_HIER");
        g_vmh_use = (e && e[0] == '0') ? 0 : 1;
      }
      // Warm sync process: free the previous `autoplay` command's bag models
      // (process globals) before loading, as for the turn models above.
      for (int b = 0; b < VMH_MAX_BAG; b++) {
        if (g_vmh_by_bag[b]) {
          vmodel_hier_destroy(g_vmh_by_bag[b]);
          g_vmh_by_bag[b] = NULL;
        }
        if (g_vmh_spread_by_bag[b]) {
          vmodel_hier_destroy(g_vmh_spread_by_bag[b]);
          g_vmh_spread_by_bag[b] = NULL;
        }
      }
      int loaded_vmh = 0;
      while ((de = readdir(d)) != NULL) {
        const char *nm = de->d_name;
        size_t nl = strlen(nm);
        if (g_vmh_use && nl >= 5 && strcmp(nm + nl - 4, ".vmh") == 0) {
          char hpath[4096];
          snprintf(hpath, sizeof(hpath), "%s/%s", bags_dir, nm);
          VModelHier *hm = vmodel_hier_create(hpath);
          if (!hm) log_fatal("vmodel: failed to load %s", hpath);
          if (hm->bag < 0 || hm->bag >= VMODEL_MAX_BAG)
            log_fatal("vmodel: %s has bag %d out of range", hpath, hm->bag);
          if (hm->target_spread) {   // strategy 2's tie-breaker, not a picker model
            if (g_vmh_spread_by_bag[hm->bag])
              log_fatal("vmodel: duplicate spread .vmh for bag %d (%s)", hm->bag, hpath);
            g_vmh_spread_by_bag[hm->bag] = hm;
            continue;
          }
          if (g_vmh_by_bag[hm->bag])
            log_fatal("vmodel: duplicate .vmh for bag %d (%s)", hm->bag, hpath);
          g_vmh_by_bag[hm->bag] = hm;
          shared_data->vmodel_bags_any_loaded = 1;
          loaded_vmh++;
          continue;
        }
        if (nl < 5 || strcmp(nm + nl - 4, ".vmt") != 0) continue;
        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", bags_dir, nm);
        VModel *m = vmodel_create(path);
        if (!m) log_fatal("vmodel: failed to load %s", path);
        if (m->bag < 0 || m->bag >= VMODEL_MAX_BAG) {
          log_fatal("vmodel: model %s has bag %d out of range [0,%d)", path,
                    m->bag, VMODEL_MAX_BAG);
        }
        if (shared_data->vmodels_by_bag[m->bag]) {
          log_fatal("vmodel: duplicate model for bag %d (existing + %s)",
                    m->bag, path);
        }
        shared_data->vmodels_by_bag[m->bag] = m;
        shared_data->vmodel_bags_any_loaded = 1;
        loaded++;
      }
      closedir(d);
      // Banner: which bags are loaded (mis-config visibility).
      char banner[512];
      int bi = snprintf(banner, sizeof(banner), "vmodel: MAGPIE_VMODEL_BAGS "
                        "loaded %d model(s), bags:", loaded);
      for (int b = 0; b < VMODEL_MAX_BAG && bi < (int)sizeof(banner) - 8; b++) {
        if (shared_data->vmodels_by_bag[b]) {
          bi += snprintf(banner + bi, sizeof(banner) - bi, " %d", b);
        }
      }
      fprintf(stderr, "%s\n", banner);
      if (loaded_vmh) {
        bi = snprintf(banner, sizeof(banner), "vmodel: hierarchical .vmh loaded %d, "
                      "bags (used instead of .vmt):", loaded_vmh);
        for (int b = 0; b < VMODEL_MAX_BAG && bi < (int)sizeof(banner) - 8; b++)
          if (g_vmh_by_bag[b]) bi += snprintf(banner + bi, sizeof(banner) - bi, " %d", b);
        fprintf(stderr, "%s\n", banner);
      }
      int n_spr = 0;
      for (int b = 0; b < VMH_MAX_BAG; b++) n_spr += g_vmh_spread_by_bag[b] != NULL;
      if (n_spr) fprintf(stderr, "vmodel: spread .vmh loaded for %d bag(s)\n", n_spr);
    }
  }
  s2_load();
  if (g_s2_on) {
    int missing = 0;
    for (int b = 0; b < VMH_MAX_BAG; b++)
      if (g_vmh_by_bag[b] && !g_vmh_spread_by_bag[b]) {
        fprintf(stderr, "strategy2: bag %d has a win model but no spread model\n", b);
        missing++;
      }
    if (missing) log_fatal("strategy2: %d bag(s) without a spread model", missing);
  }

  // V-model picks (precomputed rack→move lookup tables). Same env-var
  // shape as MAGPIE_VMODEL_PATHS: colon-separated .picks files. Each
  // file declares its training turn in its header; loader places it
  // in the matching slot.
  {
    const char *picks_env = getenv("MAGPIE_VMODEL_PICKS_PATHS");
    if (picks_env && picks_env[0] != '\0') {
      char *combined = strdup(picks_env);
      char *saveptr = NULL;
      for (char *p = strtok_r(combined, ":", &saveptr); p;
           p = strtok_r(NULL, ":", &saveptr)) {
        if (p[0] == '\0') continue;
        VModelPicks *pk = vmodel_picks_create(p);
        if (!pk) log_fatal("vmodel_picks: failed to load %s", p);
        int t = pk->model_turn;
        if (t < 1 || t > 6) log_fatal(
            "vmodel_picks: model_turn %d out of range in %s", t, p);
        if (shared_data->vmodel_picks[t]) {
          log_fatal("vmodel_picks: duplicate file for T%d (existing + %s)",
                    t, p);
        }
        shared_data->vmodel_picks[t] = pk;
        shared_data->vmodel_picks_any_loaded = 1;
        fprintf(stderr,
                "vmodel_picks: loaded %s for T%d (%d entries)\n",
                p, t, pk->n_entries);
      }
      free(combined);
    }
  }

  shared_data->empty_board_recorder = NULL;
  const char *eb_out = getenv("MAGPIE_EMPTY_BOARD_OUT");
  if (eb_out && eb_out[0] != '\0') {
    shared_data->empty_board_recorder = empty_board_recorder_create(eb_out);
  }
  shared_data->trajectory_recorder = NULL;
  const char *traj_dir = getenv("MAGPIE_TRAJECTORY_RECORDER");
  if (traj_dir && traj_dir[0] != '\0') {
    shared_data->trajectory_recorder = trajectory_recorder_create(traj_dir);
  }
  {
    const char *e = getenv("MAGPIE_SELFPLAY_VMODEL");
    shared_data->selfplay_vmodel = (e && e[0] == '1') ? 1 : 0;
    e = getenv("MAGPIE_SELFPLAY_VMODEL_PLAYER");
    shared_data->selfplay_vmodel_player = (e && e[0]) ? atoi(e) : -1;
    if (shared_data->selfplay_vmodel_player > 1) shared_data->selfplay_vmodel_player = -1;
    e = getenv("MAGPIE_TRAJECTORY_MIN_BAG");
    shared_data->traj_min_bag = (e && e[0]) ? atoi(e) : 0;
    if (shared_data->selfplay_vmodel || shared_data->traj_min_bag > 0) {
      fprintf(stderr, "selfplay: models play regular games %s%s; record bag >= %d%s\n",
              shared_data->selfplay_vmodel ? "ON (MAGPIE_SELFPLAY_VMODEL=1)" : "off",
              !shared_data->selfplay_vmodel ? "" :
              shared_data->selfplay_vmodel_player < 0 ? " for both seats" :
              shared_data->selfplay_vmodel_player == 0 ? " for seat 0 only (seat 1 = HastyBot)" :
                                                         " for seat 1 only (seat 0 = HastyBot)",
              shared_data->traj_min_bag,
              shared_data->traj_min_bag > 0 ? ", game ends below it (outcome -1)" : "");
    }
  }
  shared_data->position_pool = NULL;
  atomic_store(&shared_data->position_pool_next, 0);
  const char *pos_pool_path = getenv("MAGPIE_POSITION_POOL");
  if (pos_pool_path && pos_pool_path[0] != '\0') {
    shared_data->position_pool = position_pool_create(pos_pool_path);
  }
  shared_data->rack_pool = NULL;
  const char *rack_pool_path = getenv("MAGPIE_PP_RACK_POOL");
  if (rack_pool_path && rack_pool_path[0] != '\0') {
    shared_data->rack_pool = position_pool_create(rack_pool_path);
  }
  shared_data->opener_pool = NULL;
  const char *opener_pool_path = getenv("MAGPIE_OPENER_POOL");
  if (opener_pool_path && opener_pool_path[0] != '\0') {
    shared_data->opener_pool = opener_pool_create(opener_pool_path);
  }
  shared_data->leave_deficit = NULL;
  const char *leave_tgt = getenv("MAGPIE_PP_LEAVE_TARGET");
  if (leave_tgt && leave_tgt[0] != '\0') {
    const char *binw = getenv("MAGPIE_PP_LEAVE_BINW");
    const char *maxlen = getenv("MAGPIE_PP_LEAVE_MAXLEN");
    shared_data->leave_deficit = leave_deficit_create(
        atoi(leave_tgt), binw ? atoi(binw) : 20, maxlen ? atoi(maxlen) : 4);
  }
  shared_data->empty_board_strata_recorder = NULL;
  const char *eb_strata = getenv("MAGPIE_EMPTY_BOARD_STRATA");
  if (eb_strata && eb_strata[0] != '\0') {
    shared_data->empty_board_strata_recorder =
        empty_board_strata_create(eb_strata);
  }
  shared_data->eb_branch_active = false;
  const char *eb_branch = getenv("MAGPIE_EMPTY_BOARD_BRANCH");
  if (eb_branch && eb_branch[0] != '\0' && eb_branch[0] != '0') {
    shared_data->eb_branch_active = true;
    fprintf(stderr,
            "empty_board: K-way fork branching ENABLED (turns 3-5 if "
            "is_pass rack)\n");
  }
  // Force-table activation is implicit: when EB is on (eb_branch_active),
  // per-emit credit fires at the TARGET turn. When EB is off, legacy
  // game-end credit fires via pending_force_target. No separate env var.
  return shared_data;
}

void leavegen_shared_data_destroy(LeavegenSharedData *lg_shared_data) {
  if (!lg_shared_data) {
    return;
  }
  rack_list_destroy(lg_shared_data->rack_list);
  checkpoint_destroy(lg_shared_data->postgen_checkpoint);
  autoplay_results_destroy(lg_shared_data->gen_autoplay_results);
  free(lg_shared_data->postgen_error);
  free(lg_shared_data);
}

PATGenSharedData *pat_gen_shared_data_create(
    PATWeights *pat, const char *data_paths, const char *output_name,
    int num_threads, int num_gens, uint64_t *games_per_gen, int label_plies) {
  PATGenSharedData *pat_gen_shared_data =
      malloc_or_die(sizeof(PATGenSharedData));
  pat_gen_shared_data->label_plies = label_plies;
  pat_gen_shared_data->num_gens = num_gens;
  pat_gen_shared_data->gens_completed = 0;
  pat_gen_shared_data->games_per_gen = games_per_gen;
  pat_gen_shared_data->pat = pat;
  pat_gen_shared_data->data_paths = data_paths;
  pat_gen_shared_data->output_name = output_name;
  pat_gen_shared_data->num_threads = num_threads;
  pat_gen_shared_data->regressions =
      malloc_or_die(sizeof(PATRegression) * (size_t)num_threads);
  pat_gen_shared_data->heldout_regressions =
      malloc_or_die(sizeof(PATRegression) * (size_t)num_threads);
  for (int thread_index = 0; thread_index < num_threads; thread_index++) {
    pat_regression_reset(&pat_gen_shared_data->regressions[thread_index]);
    pat_regression_reset(
        &pat_gen_shared_data->heldout_regressions[thread_index]);
  }
  pat_gen_shared_data->postgen_checkpoint =
      checkpoint_create(num_threads, pat_postgen_prebroadcast_func);
  return pat_gen_shared_data;
}

void pat_gen_shared_data_destroy(PATGenSharedData *pat_gen_shared_data) {
  if (!pat_gen_shared_data) {
    return;
  }
  checkpoint_destroy(pat_gen_shared_data->postgen_checkpoint);
  free(pat_gen_shared_data->regressions);
  free(pat_gen_shared_data->heldout_regressions);
  free(pat_gen_shared_data);
}

void autoplay_shared_data_destroy(AutoplaySharedData *shared_data) {
  if (!shared_data) {
    return;
  }
  prng_destroy(shared_data->prng);
  leavegen_shared_data_destroy(shared_data->leavegen_shared_data);
  if (g_pp_feat_pos[0] + g_pp_feat_pos[1] + g_pp_feat_pos[2] > 0) {
    for (int b = 0; b < 3; b++) {
      const uint64_t np = g_pp_feat_pos[b];
      fprintf(stderr,
              "feature_fanout: blanks=%d%s positions=%llu mean_moves=%.0f "
              "over_%d=%llu truncated=%llu\n",
              b, b == 2 ? "+" : "", (unsigned long long)np,
              np ? (double)g_pp_feat_nm[b] / (double)np : 0.0, PP_FEAT_MAX,
              (unsigned long long)g_pp_feat_over[b],
              (unsigned long long)g_pp_feat_trunc[b]);
    }
  }
  if (atomic_load(&g_ppm_v_calls)) {
    fprintf(stderr,
            "MATCH-INDEX VERIFY: calls %llu, matched set differs %llu, "
            "over cap %llu\n",
            (unsigned long long)atomic_load(&g_ppm_v_calls),
            (unsigned long long)atomic_load(&g_ppm_v_differ),
            (unsigned long long)atomic_load(&g_ppm_v_overcap));
    static const char *kn[5] = {"stratum", "tile", "pair", "bag_tile", "leave"};
    for (int k = 0; k < 5; k++) {
      const uint64_t a = atomic_load(&g_ppm_v_kind_all[k]);
      const uint64_t d = atomic_load(&g_ppm_v_kind_drop[k]);
      if (a)
        fprintf(stderr, "MATCH-INDEX VERIFY: %-8s matched %llu, dropped past "
                "cap %llu (%.3f%%)\n", kn[k], (unsigned long long)a,
                (unsigned long long)d, 100.0 * (double)d / (double)a);
    }
  }
  if (shared_data->force_table) {
    fprintf(stderr, "force_table: remaining deficit = %lld across %d targets\n",
            (long long)force_table_total_remaining(shared_data->force_table),
            force_table_num_targets(shared_data->force_table));
    // Dump updated deficits (can be passed back as the next run's input).
    const char *dump_path = getenv("MAGPIE_FORCE_TABLE_DUMP");
    if (dump_path && dump_path[0] != '\0') {
      force_table_dump_remaining(shared_data->force_table, dump_path,
                                 shared_data->ld);
    }
  }
  force_table_destroy(shared_data->force_table);
  if (shared_data->opening_pass_table) {
    fprintf(stderr,
            "opening_pass: %d racks; remaining target games = %lld\n",
            opening_pass_table_num_racks(shared_data->opening_pass_table),
            (long long)opening_pass_table_remaining(
                shared_data->opening_pass_table));
    const char *out_path = getenv("MAGPIE_OPENING_PASS_OUT");
    if (out_path && out_path[0] != '\0') {
      opening_pass_table_dump(shared_data->opening_pass_table, out_path);
    }
  }
  opening_pass_table_destroy(shared_data->opening_pass_table);
  pass_cycle_table_destroy(shared_data->pass_cycle_table);
  pass_cycle_table_destroy(shared_data->pass_pool);
  pass_cycle_table_destroy(shared_data->exch_pool);
  pass_cycle_table_destroy(shared_data->bingo_pool);
  pass_cycle_table_destroy(shared_data->play_pool);
  rare_pool_destroy(shared_data->rare_rack_cells);
  play_index_destroy(shared_data->play_index);
  outcome_priors_destroy(shared_data->outcome_priors);
  if (shared_data->pre_t6_capture_file) {
    fclose(shared_data->pre_t6_capture_file);
  }
  if (shared_data->t6_baseline) {
    t6_baseline_state_destroy(shared_data->t6_baseline);
  }
  empty_board_recorder_destroy(shared_data->empty_board_recorder);
  empty_board_strata_destroy(shared_data->empty_board_strata_recorder);
  trajectory_recorder_destroy(shared_data->trajectory_recorder);
  position_pool_destroy(shared_data->position_pool);
  position_pool_destroy(shared_data->rack_pool);
  opener_pool_destroy(shared_data->opener_pool);
  leave_deficit_destroy(shared_data->leave_deficit);
  void vmodel_log_stats(void);  // defined later in this TU
  if (shared_data->vmodel_any_loaded ||
      shared_data->vmodel_picks_any_loaded ||
      shared_data->vmodel_bags_any_loaded) {
    vmodel_log_stats();
  }
  for (int i = 0; i < 7; i++) vmodel_destroy(shared_data->vmodels[i]);
  for (int i = 0; i < VMODEL_MAX_BAG; i++)
    vmodel_destroy(shared_data->vmodels_by_bag[i]);
  for (int i = 0; i < 7; i++) vmodel_picks_destroy(shared_data->vmodel_picks[i]);
  static_leaves_destroy(shared_data->vmodel_static_leaves);
  transposition_table_destroy(shared_data->solver_tt);
  pat_gen_shared_data_destroy(shared_data->pat_gen_shared_data);
  free(shared_data);
}

typedef struct GameRunner {
  bool force_draw;
  // True once any forced move has been picked in this game. While false and
  // force_table is active, wordstats recording for this game's turns is
  // suppressed (pre-force turns are "tainted" per the gen 2 spec).
  bool force_triggered;
  int turn_number;
  int pair_game_number; // 0 for non-paired games, 1 or 2 for game pairs
  uint64_t game_number;
  uint64_t seed;
  Game *game;
  // The classic cross sets of game (see cross_set_cache.h). Its lexica do not
  // change while the runner lives, so it needs no salt.
  CrossSetCache *cross_set_cache;
  // Used for inference args in autoplay with
  // inference
  Game *game_one_move_behind;
  Move previous_move;
  Move play_chooser_move;
  // PAT training (AUTOPLAY_TYPE_PAT_GEN): observations
  // opened by recent moves of this game, each still accumulating its label.
  // One opens per move and one closes every label_plies plies later, so at
  // most that many are ever in flight. Observations still unlabeled when
  // the game ends are dropped: their plies do not exist.
  PATPendingObservation pat_obs[PAT_MAX_LABEL_PLIES];
  PlayChooser *play_choosers[2];
  GameTimer game_timer;
  AutoplayGameTiming timing;
  AutoplaySharedData *shared_data;
  // Set by try_forced_move when a force fires. The deficit decrement is
  // deferred to game-end (autoplay_add_game) so that stratum-kind targets
  // can be credited only when the game's outcome bumps min(wins, losses).
  ForceTarget *pending_force_target;
  int pending_force_diff; // forcing player's score - opponent's at force turn
  int pending_force_player_index; // 0 or 1
  // Opening-pass mode state. opening_pass_rack_idx >= 0 indicates this
  // game has a forced opening rack from the opening_pass_table.
  // opening_pass_branch: 0 = pass branch (force pass on opening turn),
  //                     1 = play branch (normal play, used as counterfactual).
  // opening_pass_player_index: which player has the forced rack (always
  // the starter, so the first move belongs to them).
  int opening_pass_rack_idx;
  int opening_pass_branch;
  int opening_pass_player_index;
  // Pass-cycle mode: both players' racks are forced; branch 0 = bot always
  // passes every turn, branch 1 = bot plays normally.
  bool pass_cycle_active;
  int pass_cycle_branch;
  int pass_cycle_bot_player;  // = starting_player_index (P1's seat for outcome)
  const char *pass_cycle_bot_rack_str;
  const char *pass_cycle_opp_rack_str;
  // Per-turn (rack, move) trace for downstream counterfactual reconstruction.
  // Each entry encodes "<rack>:<move>" where move is "P" or "X<tiles>".
  char pass_cycle_history[6][24];
  int pass_cycle_n_moves;
  // Set true once we know this game cannot be a recorded 6-pass-cycle game
  // (e.g. a tile was placed). Causes game_runner_is_game_over to short-circuit.
  bool pass_cycle_abandoned;
  // MAGPIE_OB_POOL per-game forced opening (see ob_pool_load).
  bool ob_game_active;
  char ob_game_rack[16];
  char ob_game_move[48];
  int ob_first_play_turn;   // turn_number of the first tile placement, -1 = none
  bool ob_abandoned;        // MAGPIE_OB_ABORT_ON_PLAY: ended at the first play

  // Empty-board / pass-cycle value sub-model recorder state (slice 1).
  // One snapshot per cycle-alive empty-board turn the player on turn faced;
  // emitted at game-end with eventual_outcome filled in.
  struct {
    int player_on_turn;       // 0 or 1
    int turn_on_empty_board;  // 1..6
    char rack[RACK_SIZE + 2];
    char opp_history[96];
    int action_kind;          // 0=pass, 1=exch, 2=play
    char action_repr[16];     // exch: tiles given back; play: tiles placed
    int action_size;
    char leave[RACK_SIZE + 2];  // post-action rack (canonical sorted, blanks
                                // last). Pass: leave == rack. Exch/play: rack
                                // minus action tiles, recovered via
                                // get_leave_for_move so the play case (where
                                // action_repr can't easily encode boardplay
                                // tiles like blank-as-letter) is reliable.
    int natural_slot;         // slot HastyBot/force-pass would have chosen
                              // at this fork (-1 if not a fork point)
    int move_score;           // points scored on this turn (0 for pass/exch)
  } eb_snaps[6];
  int eb_n_snaps;
  // Per-player action history accumulated this cycle (pipe-joined). Used as
  // opp_action_history when capturing the OTHER player's snapshot.
  char eb_actions_p0[96];
  int eb_actions_p0_off;
  char eb_actions_p1[96];
  int eb_actions_p1_off;
  // Slice 1: piggybacks on pass_cycle binary mode. True iff recorder is set
  // AND this game has pass_cycle_active.
  bool eb_active;

  // Slice 2 K-way fork DFS state.
  // eb_forced_move: when non-NULL, game_runner_play_move uses this exact move
  //                 instead of the normal selection logic. The DFS sets it
  //                 right before each branch's play_move call.
  // eb_action_buf:  pre-allocated Move slots for enumerate_eb_actions.
  // (Per-recursion-level game checkpoints are allocated dynamically via
  // game_duplicate inside play_eb_dfs — a shared buffer would be overwritten
  // by inner forks.)
  Move *eb_forced_move;
  // P1 rack source / forcing tag.
  //   eb_p1_rack_source: pinned to 0 in the new mode (P1 is always sampled
  //                      from the pool). Kept in the schema for downstream
  //                      analyses that group by rack source.
  //   eb_p1_force_kind:  0 = T1 force-pass (P1 rack is is_pass=1),
  //                      1 = T1 force-exchange (P1 rack is is_pass=0).
  //                      Drives pool rejection sampling AND the T1 force.
  // P2 rack source / forcing tag (new in the T2-balanced mode).
  //   eb_p2_rack_source: 0 = pool (rejection-sampled to match force_kind),
  //                      1 = bag (uniform draw — play-prone P2 racks for
  //                              the "best play is +4, exchange better?"
  //                              counterfactual).
  //   eb_p2_force_kind:  0 = T2 force-pass,
  //                      1 = T2 force-exchange.
  int eb_p1_rack_source;
  int eb_p1_force_kind;
  int eb_p2_rack_source;
  int eb_p2_force_kind;
  // play_index rack_id of the rack picked at TARGET injection (or -1
  // when not from play_index). Consumed in eb_enumerate_actions to
  // build the targeted-play fanout slots.
  int64_t eb_target_rack_id;
  // MAGPIE_EB_NATURAL (2026-11-29): the natural position at the target is kept and
  // K mover racks are injected into it one after another (eb_nat_k = 0..K-1;
  // eb_nat_injected = the current k's rack is already in place). eb_nat_cat =
  // injection category (-1 natural rack kept, 0 pass, 1 exch, 2 bingo, 3 rare,
  // 4 play). eb_nat_opp_rack = the opponent's rack at the target (canonical).
  int eb_nat_k;
  bool eb_nat_injected;
  int eb_nat_cat;
  char eb_nat_opp_rack[RACK_SIZE + 2];
  // Per-natural-position force credit (N8): (cell, outcome) pairs already credited
  // at this position; open addressing, cleared from eb_nat_cred_used at each new
  // position.
  uintptr_t eb_nat_cred_key[EB_NAT_CRED_SLOTS];
  int eb_nat_cred_used[EB_NAT_CRED_SLOTS];
  int eb_nat_cred_n;
  // play_index play_id of the specific play picked by
  // play_index_pick_starved_rack alongside the rack (or -1 when not in
  // late-stage mode). Consumed in eb_enumerate_actions to force-include
  // this play's sig in the fanout set so the scheduler's intent
  // (drain this specific starved cell) survives the sum-aggregated
  // score_play scoring that would otherwise drop it under bias toward
  // plays covering many small-deficit cells.
  int64_t eb_target_play_id;
  // Natural slot at the most recent enumerate_actions call: which slot
  // index HastyBot or force-pass would have chosen without DFS forcing.
  // -1 = no fork at this turn (or pass-cycle / opp-pass / etc. — non-fork).
  int eb_natural_slot;
  // Tracks "anchor" semantics — the leaf's first divergence from natural,
  // and whether every subsequent fork chose natural.
  //   eb_divergence_turn: -1 = chain has never diverged (pure natural);
  //     1..6 = the turn at which the chain FIRST chose a non-natural slot.
  //   eb_n_divergences: count of non-natural sibling choices in this
  //     branch's ancestry. A leaf is useful for analysis iff this is <=1
  //     (one or zero divergences = pure natural OR anchored-at-T_k); a
  //     leaf with >=2 divergences is in counterfactual-of-counterfactual
  //     territory and should be skipped.
  // Both are saved/restored across sibling iterations by eb_meta_save.
  int eb_divergence_turn;
  int eb_last_divergence_turn;  // turn of the LAST non-natural choice (-1 if none)
  int eb_n_divergences;
  // Slot 0=pass; slots 1..N=enumerated actions in stable order.
  // Capacity covers worst case: pass + 127 distinct exch subsets of a 7-tile
  // rack + 1 best-play + slack. eb_action_present[i] is true iff slot i is
  // populated this enumeration; the DFS skips false slots.
#define EB_MAX_ACTIONS 320
  Move *eb_action_buf[EB_MAX_ACTIONS];
  bool eb_action_present[EB_MAX_ACTIONS];
  int eb_n_action_buf;
  // Force-table targets attached to each enumerated slot (none if natural).
  // Set by eb_append_force_target_slots; consumed in play_eb_dfs which
  // copies the chosen slot's targets into eb_snap_force_targets[turn][].
  // Multi-credit: a single move can match many leave cells (e.g. each
  // distinct tile in the leave + each distinct pair) at the same
  // (stratum, diff). Storing the FULL set of matches lets game-end
  // credit every matched cell, not just one.
  // Cap chosen ample: leave_length up to 7 → 7 distinct tile cells +
  // C(7,2)=21 pair cells + 1 stratum cell + headroom = 32.
  enum { EB_MAX_LEAVE_TARGETS_PER_MOVE = 32 };
  ForceTarget *eb_force_targets_for_slot[EB_MAX_ACTIONS]
                                        [EB_MAX_LEAVE_TARGETS_PER_MOVE];
  uint8_t eb_force_target_count_for_slot[EB_MAX_ACTIONS];
  // Per-snap leave-target list (indexed by snap turn 1..6). Set when
  // DFS descends into a forced slot; eb_emit_leaf reads to credit each
  // matched leave cell. Reset per game in game_runner_start, overwritten
  // per-fork-iter in play_eb_dfs, and forced to 0 on the natural-only
  // (n_actions==0) branch to prevent stale counts from a previous fork
  // iteration leaking into emit at the natural-only turn.
  ForceTarget *eb_snap_force_targets[7][EB_MAX_LEAVE_TARGETS_PER_MOVE];
  uint8_t eb_snap_force_target_count[7];
  // Per-snap BAG_TILE matches. Computed at snap-capture time using the
  // pre-move rack against the active shape bucket's BAG_TILE slots.
  // Up to MAX_PENDING_BAG_TARGETS per snap (one per tile in bag).
  // Credited at game-end in eb_emit_leaf — count-based, no per-cell
  // win/loss tally.
  ForceTarget *eb_snap_bag_targets[7][MAX_PENDING_BAG_TARGETS];
  uint8_t eb_snap_bag_count[7];
  // Per-game staging buffer for the trajectory recorder. NULL when
  // MAGPIE_TRAJECTORY_RECORDER is not set. Reset at game start, committed
  // (or discarded) at game end based on GAME_END_REASON. One per
  // game-runner so a game pair gets two independent buffers.
  TrajectoryGameBuffer *trajectory_buf;
  // The opening move as chosen, for the results' opening-length
  // statistic: tiles played (-1 until a tile placement opens the game)
  // and its static equity in points.
  int opening_tiles;
  double opening_equity;
} GameRunner;

static void game_runner_destroy_play_choosers(GameRunner *game_runner) {
  for (int player_index = 0; player_index < 2; player_index++) {
    play_chooser_destroy(game_runner->play_choosers[player_index]);
    game_runner->play_choosers[player_index] = NULL;
  }
}

GameRunner *game_runner_create(AutoplayWorker *autoplay_worker) {
  const AutoplayArgs *args = &autoplay_worker->args;
  GameRunner *game_runner = malloc_or_die(sizeof(GameRunner));
  game_runner->shared_data = autoplay_worker->shared_data;
  game_runner->game = game_create(args->game_args);
  game_runner->cross_set_cache =
      cross_set_cache_create(CROSS_SET_CACHE_INDEX_BITS);
  game_set_cross_set_cache(game_runner->game, game_runner->cross_set_cache);
  game_runner->game_one_move_behind = NULL;
  if (args->p1_sim_args.use_inference || args->p2_sim_args.use_inference) {
    game_runner->game_one_move_behind = game_create(args->game_args);
  }
  game_runner->pair_game_number =
      0; // Will be set in game_runner_start if using pairs
  game_runner->eb_forced_move = NULL;
  game_runner->eb_p1_rack_source = 0;
  game_runner->eb_p1_force_kind = 0;
  game_runner->eb_p2_rack_source = 0;
  game_runner->eb_p2_force_kind = 0;
  game_runner->eb_target_rack_id = -1;
  game_runner->eb_target_play_id = -1;
  game_runner->eb_nat_k = 0;
  game_runner->eb_nat_injected = false;
  game_runner->eb_nat_cat = -1;
  game_runner->eb_nat_opp_rack[0] = '\0';
  memset(game_runner->eb_nat_cred_key, 0, sizeof(game_runner->eb_nat_cred_key));
  game_runner->eb_nat_cred_n = 0;
  game_runner->eb_natural_slot = -1;
  game_runner->eb_divergence_turn = -1;
  game_runner->eb_last_divergence_turn = -1;
  game_runner->eb_n_divergences = 0;
  game_runner->eb_n_action_buf = 0;
  for (int i = 0; i < EB_MAX_ACTIONS; i++) {
    game_runner->eb_action_buf[i] = NULL;
    game_runner->eb_force_target_count_for_slot[i] = 0;
  }
  for (int i = 0; i < 7; i++) {
    game_runner->eb_snap_force_target_count[i] = 0;
    game_runner->eb_snap_bag_count[i] = 0;
  }
  if (autoplay_worker->shared_data->eb_branch_active) {
    game_runner->eb_n_action_buf = EB_MAX_ACTIONS;
    for (int i = 0; i < EB_MAX_ACTIONS; i++) {
      game_runner->eb_action_buf[i] = move_create();
    }
  }
  game_runner->trajectory_buf =
      autoplay_worker->shared_data->trajectory_recorder
          ? trajectory_game_buffer_create(autoplay_worker->worker_index)
          : NULL;
  game_runner->play_choosers[0] = NULL;
  game_runner->play_choosers[1] = NULL;
  game_timer_reset(&game_runner->game_timer, 0.0);
  game_runner->timing = (AutoplayGameTiming){0};
  return game_runner;
}

void game_runner_destroy(GameRunner *game_runner) {
  if (!game_runner) {
    return;
  }
  game_runner_destroy_play_choosers(game_runner);
  game_destroy(game_runner->game);
  cross_set_cache_destroy(game_runner->cross_set_cache);
  game_destroy(game_runner->game_one_move_behind);
  for (int i = 0; i < game_runner->eb_n_action_buf; i++) {
    free(game_runner->eb_action_buf[i]);
  }
  trajectory_game_buffer_destroy(game_runner->trajectory_buf);
  free(game_runner);
}

static void game_runner_create_play_choosers(AutoplayWorker *autoplay_worker,
                                             GameRunner *game_runner,
                                             uint64_t seed) {
  game_runner_destroy_play_choosers(game_runner);
  const AutoplayArgs *args = &autoplay_worker->args;
  for (int player_index = 0; player_index < 2; player_index++) {
    if (!args->use_play_chooser[player_index]) {
      continue;
    }
    PlayChooserStrategy strategy = args->play_chooser_strategies[player_index];
    strategy.game_timer = &game_runner->game_timer;
    strategy.overtime_period_seconds = args->overtime_period_seconds;
    strategy.seed = seed + (uint64_t)player_index;
    game_runner->play_choosers[player_index] = play_chooser_create(&strategy);
  }
}

void game_runner_start(AutoplayWorker *autoplay_worker, GameRunner *game_runner,
                       const AutoplayIterOutput *iter_output,
                       int starting_player_index, int pair_game_number) {
  Game *game = game_runner->game;
  game_reset(game);
  game_runner->seed = iter_output->seed;
  game_runner->game_number = iter_output->iter_count;
  game_runner->pair_game_number = pair_game_number;
  game_seed(game, iter_output->seed);
  autoplay_worker->args.p1_sim_args.seed = iter_output->seed;
  autoplay_worker->args.p2_sim_args.seed = iter_output->seed;
  game_set_starting_player_index(game, starting_player_index);

  // Opening-pass mode: force the starter's rack to a candidate from the
  // table; opponent draws normally from the remaining bag. Branch derived
  // from pair_game_number (1=pass, 2=play; 0 falls back to pass for
  // unpaired runs, though paired runs are the supported configuration).
  game_runner->opening_pass_rack_idx = -1;
  game_runner->opening_pass_branch = 0;
  game_runner->opening_pass_player_index = starting_player_index;
  bool used_forced_rack = false;
  if (game_runner->shared_data->opening_pass_table) {
    int rack_idx = -1;
    const char *rack_str = opening_pass_table_get_rack(
        game_runner->shared_data->opening_pass_table,
        iter_output->iter_count, &rack_idx);
    if (rack_str) {
      const int n = draw_rack_string_from_bag(game, starting_player_index,
                                              rack_str);
      if (n > 0) {
        draw_to_full_rack(game, 1 - starting_player_index);
        game_runner->opening_pass_rack_idx = rack_idx;
        game_runner->opening_pass_branch =
            (pair_game_number == 2) ? 1 : 0;
        used_forced_rack = true;
      }
    }
  }
  // Pass-cycle mode: force both racks. Bot gets a pass-favorable rack
  // (round-robin by iter_count); opp gets a weighted exchange-prone rack.
  // Both games in a pair use the same racks but different branches.
  game_runner->pass_cycle_active = false;
  game_runner->pass_cycle_branch = 0;
  game_runner->pass_cycle_bot_player = starting_player_index;
  game_runner->pass_cycle_bot_rack_str = NULL;
  game_runner->pass_cycle_opp_rack_str = NULL;
  game_runner->pass_cycle_n_moves = 0;
  game_runner->pass_cycle_abandoned = false;
  game_runner->ob_game_active = false;
  game_runner->ob_first_play_turn = -1;
  game_runner->ob_abandoned = false;
  if (!used_forced_rack && game_runner->shared_data->pass_cycle_table) {
    PassCycleTable *pct = game_runner->shared_data->pass_cycle_table;
    const int p1 = starting_player_index;
    const int p2 = 1 - starting_player_index;
    // P1: always pool-sampled. Rejection-sample to match eb_p1_force_kind
    // so each (is_pass=1, is_pass=0) class is equally represented despite
    // the pool's natural skew.
    const int p1_target_is_pass =
        (game_runner->eb_p1_force_kind == 0) ? 1 : 0;
    const char *p1_rack = NULL;
    pass_cycle_sample_p1_target_is_pass(
        pct, iter_output->iter_count, p1_target_is_pass, &p1_rack);
    if (p1_rack != NULL) {
      const int n1 = draw_rack_string_from_bag(game, p1, p1_rack);
      if (n1 > 0) {
        // Override force_kind from the actual sampled rack's is_pass —
        // rejection sampling can fall back to an unfiltered sample.
        const int is_pass = pass_cycle_lookup_is_pass(pct, p1_rack);
        game_runner->eb_p1_force_kind = (is_pass == 1) ? 0 : 1;

        // P2 rack: pool (rejection-sampled by eb_p2_force_kind) or
        // bag-random per eb_p2_rack_source. Rare-rack injection happens
        // at T6 (the recording turn), not here — see
        // inject_rare_rack_at_recording_turn.
        bool p2_drawn = false;
        // Target T1 (2026-10-22): P2 has made no choice yet at T1, so its rack
        // is a plain bag draw, not a pass-cycle pool sample (the pool is
        // conditioned on having passed/exchanged, half of it pass-favorable).
        // Recorded as p2_rack_source 1. T2+ keep the pool rack: there the
        // opponent has already passed or exchanged.
        if (game_runner->shared_data->eb_target_turn == 1) {
          game_runner->eb_p2_rack_source = 1;
        }
        if (game_runner->eb_p2_rack_source == 0) {
          const int p2_target_is_pass =
              (game_runner->eb_p2_force_kind == 0) ? 1 : 0;
          const char *p2_rack = NULL;
          // Perturb the seed so P1 and P2 sample independently.
          pass_cycle_sample_p1_target_is_pass(
              pct, iter_output->iter_count ^ 0xa5a5a5a5a5a5a5a5ULL,
              p2_target_is_pass, &p2_rack);
          if (p2_rack != NULL) {
            const int n2 = draw_rack_string_from_bag(game, p2, p2_rack);
            if (n2 > 0) {
              game_runner->pass_cycle_opp_rack_str = p2_rack;
              p2_drawn = true;
            }
          }
        }
        if (!p2_drawn) {
          // Bag-random P2 (or pool sample failed → fall back to bag).
          draw_to_full_rack(game, p2);
        }
        game_runner->pass_cycle_active = true;
        game_runner->pass_cycle_branch = (pair_game_number == 2) ? 1 : 0;
        game_runner->pass_cycle_bot_player = p1;
        game_runner->pass_cycle_bot_rack_str = p1_rack;
        used_forced_rack = true;
      }
    }
  }
  // Forced opening: player 0 starts with the forced rack, drawn from the full
  // bag (nothing drawn yet), then player 1 draws normally from the same seeded
  // bag -- identical for every forced move that uses the same tiles.
  if (!used_forced_rack && autoplay_worker->ob_active &&
      autoplay_worker->ob_start_cgp[0] != '\0') {
    // Start position from task-file line 3: board, scores and scoreless-turn count
    // from the CGP; player 0 (on turn) holds line 1's rack (the CGP's racks field
    // must be "<rack>/"); player 1 draws from the remaining tiles after reseeding
    // the bag with this game's seed, so game k is the same for every forced move.
    ErrorStack *es = error_stack_create();
    game_load_cgp(game, autoplay_worker->ob_start_cgp, es);
    if (!error_stack_is_empty(es)) {
      log_fatal("forced start: cannot load CGP '%s'", autoplay_worker->ob_start_cgp);
    }
    error_stack_destroy(es);
    if (game_get_player_on_turn_index(game) != 0) {
      log_fatal("forced start: CGP player on turn must be player 0");
    }
    Rack *r0 = player_get_rack(game_get_player(game, 0));
    if (rack_get_total_letters(r0) == 0) {
      log_fatal("forced start: CGP racks field must carry the mover's rack '%s'",
                autoplay_worker->ob_force_rack);
    }
    game_seed(game, game_runner->seed);
    draw_to_full_rack(game, 1);
    used_forced_rack = true;
  }
  if (!used_forced_rack && autoplay_worker->ob_active) {
    game_set_starting_player_index(game, 0);
    const int drawn =
        draw_rack_string_from_bag(game, 0, autoplay_worker->ob_force_rack);
    if (drawn < 0) {
      log_fatal("forced opening: cannot draw rack '%s' (code %d)",
                autoplay_worker->ob_force_rack, drawn);
    }
    draw_to_full_rack(game, 1);
    used_forced_rack = true;
  }
  // Forced-opening POOL: this game's rack + move, picked from the seed.
  if (!used_forced_rack && autoplay_worker->ob_pool_active) {
    const ObPoolEntry *pe = &g_ob_pool[ob_pool_pick(game_runner->seed)];
    snprintf(game_runner->ob_game_rack, sizeof(game_runner->ob_game_rack), "%s",
             pe->rack);
    snprintf(game_runner->ob_game_move, sizeof(game_runner->ob_game_move), "%s",
             pe->move);
    game_set_starting_player_index(game, 0);
    const int drawn = draw_rack_string_from_bag(game, 0, game_runner->ob_game_rack);
    if (drawn < 0) {
      log_fatal("MAGPIE_OB_POOL: cannot draw rack '%s' (code %d)",
                game_runner->ob_game_rack, drawn);
    }
    draw_to_full_rack(game, 1);
    used_forced_rack = true;
    game_runner->ob_game_active = true;
  }
  if (!used_forced_rack) {
    draw_starting_racks(game);
  }

  // Empty-board recorder state (slice 1): active iff recorder configured AND
  // cycle entry happened via pass_cycle.
  game_runner->eb_n_snaps = 0;
  game_runner->eb_actions_p0[0] = '\0';
  game_runner->eb_actions_p0_off = 0;
  game_runner->eb_actions_p1[0] = '\0';
  game_runner->eb_actions_p1_off = 0;
  game_runner->eb_active =
      (game_runner->shared_data->empty_board_recorder != NULL ||
       game_runner->shared_data->empty_board_strata_recorder != NULL) &&
      (game_runner->pass_cycle_active ||
       (autoplay_worker->eb_natural &&
        (game_runner->ob_game_active || !autoplay_worker->ob_pool_active)));
  game_runner->eb_forced_move = NULL;
  // Per-game reset (2026-11-29 audit: eb_target_rack_id was only ever set, never
  // reset, so a later game / branch could use another rack's targeted-play filter).
  game_runner->eb_target_rack_id = -1;
  game_runner->eb_target_play_id = -1;
  game_runner->eb_nat_k = 0;
  game_runner->eb_nat_injected = false;
  game_runner->eb_nat_cat = -1;
  game_runner->eb_nat_opp_rack[0] = '\0';

  // (upstream 2026-11: timed play and play choosers; the starting racks were
  // drawn above, forced or plain)
  game_timer_reset_for_players(&game_runner->game_timer,
                               autoplay_worker->args.time_control_seconds[0],
                               autoplay_worker->args.time_control_seconds[1]);
  game_runner->timing = (AutoplayGameTiming){0};
  game_runner_create_play_choosers(autoplay_worker, game_runner,
                                   iter_output->seed);
  if (game_runner->game_one_move_behind) {
    Game *game_one_move_behind = game_runner->game_one_move_behind;
    game_reset(game_one_move_behind);
    game_seed(game_one_move_behind, iter_output->seed);
    game_set_starting_player_index(game_one_move_behind, starting_player_index);
    draw_starting_racks(game_one_move_behind);
  }

  game_runner->turn_number = 0;
  game_runner->opening_tiles = -1;
  game_runner->opening_equity = 0.0;
  game_runner->force_draw = false;
  game_runner->pending_force_target = NULL;
  game_runner->pending_force_diff = 0;
  game_runner->pending_force_player_index = 0;
  // Reset the trajectory buffer for the new game. Buffer commits or
  // discards at game end based on game_end_reason.
  if (game_runner->trajectory_buf) {
    trajectory_game_buffer_reset(game_runner->trajectory_buf);
  }
  for (int i = 0; i < 7; i++) {
    game_runner->eb_snap_bag_count[i] = 0;
    game_runner->eb_snap_force_target_count[i] = 0;
  }
  // If every target is satisfied, treat the game as already-forced so all
  // its turns get recorded normally (unbiased hasty self-play).
  game_runner->force_triggered =
      game_runner->shared_data->force_table != NULL &&
      force_table_is_exhausted(game_runner->shared_data->force_table);
  for (int obs_index = 0; obs_index < PAT_MAX_LABEL_PLIES; obs_index++) {
    game_runner->pat_obs[obs_index].valid = false;
  }
  if (game_runner->shared_data->leavegen_shared_data &&
      // We only force draws if we've played enough games for this
      // generation. This also applies when leavegen's rack list is
      // restricted to a set of forced racks (see rack_list_create): clients
      // fulfilling requests can just pass 0 if they want forcing
      // from the start.
      (iter_output->iter_count -
       game_runner->shared_data->leavegen_shared_data->gen_start_games) >=
          (uint64_t)autoplay_worker->args.games_before_force_draw_start) {
    game_runner->force_draw = true;
  }
}

bool game_runner_is_game_over(GameRunner *game_runner) {
  // pass_cycle_abandoned is a fast-fail for games that can't satisfy the
  // 6-pass-cycle output recorder. But the EB strata recorder needs the
  // full game to play out so K=2 (play) branches get a meaningful
  // eventual_outcome — otherwise plays terminate the moment a tile lands
  // and trivially win 100% of the time.
  const bool eb_strata_active =
      game_runner->shared_data->empty_board_strata_recorder != NULL;
  return game_over(game_runner->game) ||
         (game_runner->shared_data->leavegen_shared_data &&
          bag_get_letters(game_get_bag(game_runner->game)) < (RACK_SIZE)) ||
         (game_runner->pass_cycle_abandoned && !eb_strata_active) ||
         game_runner->ob_abandoned;
}

const Move *game_runner_get_top_simming_move(AutoplayWorker *autoplay_worker,
                                             GameRunner *game_runner) {
  Game *game = game_runner->game;
  const int player_on_turn_index = game_get_player_on_turn_index(game);
  MoveList *move_list = autoplay_worker->move_lists[player_on_turn_index];
  SimArgs *sim_args = (player_on_turn_index == 0)
                          ? &autoplay_worker->args.p1_sim_args
                          : &autoplay_worker->args.p2_sim_args;
  sim_args->move_list = move_list;
  sim_args->game = game_runner->game;

  const bool player_uses_inference = sim_args->use_inference;
  sim_args->use_inference =
      player_uses_inference && game_runner->turn_number > 0 &&
      move_get_type(&game_runner->previous_move) != GAME_EVENT_PASS;
  if (sim_args->use_inference) {
    InferenceArgs *infer_args = &sim_args->inference_args;
    // Set target played tiles
    rack_reset(&autoplay_worker->target_played_tiles);
    const int move_tiles_length =
        move_get_tiles_length(&game_runner->previous_move);
    if (move_get_type(&game_runner->previous_move) ==
        GAME_EVENT_TILE_PLACEMENT_MOVE) {
      for (int i = 0; i < move_tiles_length; i++) {
        if (move_get_tile(&game_runner->previous_move, i) !=
            PLAYED_THROUGH_MARKER) {
          if (get_is_blanked(move_get_tile(&game_runner->previous_move, i))) {
            rack_add_letter(&autoplay_worker->target_played_tiles,
                            BLANK_MACHINE_LETTER);
          } else {
            rack_add_letter(&autoplay_worker->target_played_tiles,
                            move_get_tile(&game_runner->previous_move, i));
          }
        }
      }
    }
    // Set nontarget known rack
    rack_copy(&autoplay_worker->nontarget_known_rack,
              player_get_rack(game_get_player(game, player_on_turn_index)));
    // The target known rack was set to empty when the autoplay worker was
    // created. It does not need to be modified after initial creation as it
    // will always be empty because autoplay does not support challenged phonies
    // (yet).
    infer_args_fill(
        infer_args, infer_args->leave_list_capacity, infer_args->equity_margin,
        infer_args->game_history, game_runner->game_one_move_behind,
        infer_args->num_threads, infer_args->parent_worker_thread_index,
        infer_args->print_interval, infer_args->thread_control,
        infer_args->use_game_history,
        infer_args->use_inference_cutoff_optimization,
        // We can use 1 - player_on_turn_index for the target index because
        // autoplay does not support challenged phonies (yet).
        1 - player_on_turn_index, move_get_score(&game_runner->previous_move),
        move_get_type(&game_runner->previous_move) == GAME_EVENT_EXCHANGE
            ? move_get_tiles_played(&game_runner->previous_move)
            : 0,
        &autoplay_worker->target_played_tiles,
        &autoplay_worker->target_known_rack,
        &autoplay_worker->nontarget_known_rack);
    if (move_get_type(&game_runner->previous_move) ==
        GAME_EVENT_TILE_PLACEMENT_MOVE) {
      infer_args->target_move = &game_runner->previous_move;
    }
  }

  ErrorStack *error_stack = autoplay_worker->error_stack;
  const Move *move =
      get_top_simming_move(game, move_list, sim_args, &autoplay_worker->sim_ctx,
                           autoplay_worker->sim_results,
                           &autoplay_worker->turn_was_simmed, error_stack);
  if (autoplay_worker->turn_was_simmed) {
    atomic_fetch_add_explicit(
        &autoplay_total_sim_iterations,
        sim_results_get_iteration_count(autoplay_worker->sim_results),
        memory_order_relaxed);
  }
  // In benchmark mode the sim still runs (above) but we play the top-equity
  // static move to pin the game trajectory so different variants compare
  // like-for-like positions.
  if (autoplay_get_bench_static_move() && move_list_get_count(move_list) > 0) {
    move = move_list_get_move(move_list, 0);
  }
  if (!error_stack_is_empty(error_stack)) {
    error_stack_print_and_reset(error_stack);
    log_fatal("autoplay worker %d failed to get top simming move for player %d "
              "on turn %d of game number %llu with seed %llu",
              autoplay_worker->worker_index, player_on_turn_index,
              game_runner->turn_number + 1,
              (unsigned long long)game_runner->game_number + 1,
              (unsigned long long)game_runner->seed);
  }
  sim_args->use_inference = player_uses_inference;
  return move;
}

// If a force target at the current bag count matches any candidate move,
// pick the highest-equity match and return it. Marks the runner's
// force_triggered flag on success. Returns NULL if no forcing applied.
static const Move *try_forced_move(AutoplayWorker *autoplay_worker,
                                   GameRunner *game_runner) {
  ForceTable *ft = game_runner->shared_data->force_table;
  if (!ft || game_runner->force_triggered || !autoplay_worker->force_move_list) {
    return NULL;
  }
  Game *game = game_runner->game;
  // force_targets.csv uses the "unseen" bag count convention:
  // physical bag + opponent's rack = bag_get_letters + RACK_SIZE.
  // So bag=93 = opening turn (86 physical + 7 opp rack).
  const int bag_count = bag_get_letters(game_get_bag(game)) + (RACK_SIZE);
  int target_count = 0;
  ForceTarget **targets = force_table_lookup(ft, bag_count, &target_count);
  if (target_count == 0) {
    return NULL;
  }
  bool any_active = false;
  for (int i = 0; i < target_count; i++) {
    if (targets[i]->deficit > 0) {
      any_active = true;
      break;
    }
  }
  if (!any_active) {
    return NULL;
  }

  MoveList *ml = autoplay_worker->force_move_list;
  const LetterDistribution *ld = game_get_ld(game);
  const uint16_t ld_size = ld_get_size(ld);

  // Diff once per turn — the player_on_turn's score minus opp's.
  const int p_idx = game_get_player_on_turn_index(game);
  const int my_score =
      equity_to_int(player_get_score(game_get_player(game, p_idx)));
  const int opp_score =
      equity_to_int(player_get_score(game_get_player(game, 1 - p_idx)));
  const int cur_diff = my_score - opp_score;

  // B4 fast path: try the natural best-equity move against active targets first.
  // Avoids MOVE_RECORD_ALL enumeration on most turns since natural-best
  // commonly matches at least one PAIR/TILE/STRATUM target. Falls back to full
  // enum below if no match. (Tried MOVE_RECORD_WITHIN_X_EQUITY_OF_BEST with a
  // wider margin — no measurable speedup over single-best, simpler code wins.)
  {
    const MoveGenArgs best_args = {
        .game = game,
        .move_list = ml,
        .move_record_type = MOVE_RECORD_BEST,
        .move_sort_type = MOVE_SORT_EQUITY,
        .override_kwg = NULL,
        .eq_margin_movegen = 0,
        .target_equity = EQUITY_MAX_VALUE,
        .tiles_played_bv = NULL,
        .initial_tiles_bv = 0};
    generate_moves(&best_args);
    if (move_list_get_count(ml) > 0) {
      Move *best_move = move_list_get_move(ml, 0);
      Rack best_leave;
      rack_set_dist_size(&best_leave, ld_size);
      get_leave_for_move(best_move, game, &best_leave);
      const int best_score = equity_to_int(move_get_score(best_move));
      const int best_leave_len = (int)best_leave.number_of_letters;
      const bool best_is_exch = (best_score == 0);
      // Use the shape bucket for natural-best. Slot iteration plus parallel
      // required-tile-bitmap pre-filter for fast rejection.
      int best_bucket_count = 0;
      ForceTargetSlot *best_slots = NULL;
      uint32_t *best_bitmaps = NULL;
      uint32_t best_leave_bitmap = 0;
      if (best_leave_len >= 0 && best_leave_len < 8) {
        best_slots = force_table_lookup_slots_by_shape(
            ft, bag_count, best_leave_len, best_is_exch ? 1 : 0,
            &best_bucket_count);
        best_bitmaps = force_table_lookup_bitmaps_by_shape(
            ft, bag_count, best_leave_len, best_is_exch ? 1 : 0);
        // Compute leave's tile bitmap once for the bucket scan's pre-filter.
        for (uint16_t i = 0; i < best_leave.dist_size && i < 32; i++) {
          if (best_leave.array[i] > 0) {
            best_leave_bitmap |= ((uint32_t)1) << i;
          }
        }
      }
      if (best_bucket_count > 0 && best_bitmaps != NULL) {
        bool best_type_known = false;
        LeaveType best_type = LEAVE_TYPE_ALL;
        for (int priority = FORCE_TARGET_PAIR;
             priority >= FORCE_TARGET_STRATUM; priority--) {
          for (int t = 0; t < best_bucket_count; t++) {
            // Pre-filter: target's required tiles must all be present in leave.
            // Compact 4-byte AND-equal check rejects most slots without ever
            // touching the slot struct or its cache lines.
            const uint32_t req = best_bitmaps[t];
            if ((best_leave_bitmap & req) != req) continue;
            ForceTargetSlot *slot = &best_slots[t];
            if (slot->deficit <= 0 || (int)slot->kind != priority) {
              continue;
            }
            if (cur_diff < slot->diff_min || cur_diff > slot->diff_max) {
              continue;
            }
            // Same-tile pair (e.g. "??") still needs the count >= 2 check.
            if (slot->subleave_count == 2 &&
                slot->subleave_mls[0] == slot->subleave_mls[1] &&
                best_leave.array[slot->subleave_mls[0]] < 2) {
              continue;
            }
            if (slot->leave_type != LEAVE_TYPE_ALL) {  // typed cell (L5/L6 only)
              if (!best_type_known) {
                best_type = force_classify_leave(&best_leave, ld);
                best_type_known = true;
              }
              if (best_type != (LeaveType)slot->leave_type) {
                continue;
              }
            }
            ForceTarget *target = slot->cold;
            game_runner->force_triggered = true;
            game_runner->pending_force_target = target;
            game_runner->pending_force_player_index = p_idx;
            game_runner->pending_force_diff = cur_diff;
            return best_move;
          }
        }
      }
    }
  }

  // Fallback: full MOVE_RECORD_ALL enumeration when natural-best didn't match.
  const MoveGenArgs all_args = {
      .game = game,
      .move_list = ml,
      .move_record_type = MOVE_RECORD_ALL,
      .move_sort_type = MOVE_SORT_EQUITY,
      .override_kwg = NULL,
      .eq_margin_movegen = 0,
      .target_equity = EQUITY_MAX_VALUE,
      .tiles_played_bv = NULL,
      .initial_tiles_bv = 0};
  generate_moves(&all_args);
  const int n_moves = move_list_get_count(ml);
  if (n_moves == 0) {
    return NULL;
  }

  // B1: pre-compute leaves for every move once. Also compute each leave's
  // tile bitmap for the per-target bitmap pre-filter.
  Rack *leaves = autoplay_worker->force_leaves;
  uint32_t *leave_bitmaps = autoplay_worker->force_leave_bitmaps;
  for (int m = 0; m < n_moves; m++) {
    rack_set_dist_size(&leaves[m], ld_size);
    Move *move = move_list_get_move(ml, m);
    get_leave_for_move(move, game, &leaves[m]);
    uint32_t bm = 0;
    for (uint16_t i = 0; i < leaves[m].dist_size && i < 32; i++) {
      if (leaves[m].array[i] > 0) {
        bm |= ((uint32_t)1) << i;
      }
    }
    leave_bitmaps[m] = bm;
  }

  // A2 + slot-based fallback + bitmap pre-filter. For each move, scan the
  // shape bucket using the parallel required-tile-bitmap array first to
  // reject targets whose required tiles aren't in the leave (4-byte AND-equal,
  // few cycles per slot).
  (void)targets; // bag-level array no longer used in inner loop
  for (int priority = FORCE_TARGET_PAIR; priority >= FORCE_TARGET_STRATUM;
       priority--) {
    for (int m = 0; m < n_moves; m++) {
      Move *move = move_list_get_move(ml, m);
      const int score = equity_to_int(move_get_score(move));
      const bool is_exch = (score == 0);
      const int leave_len = (int)leaves[m].number_of_letters;
      if (leave_len < 0 || leave_len >= 8) {
        continue;
      }
      int bucket_count = 0;
      ForceTargetSlot *slots = force_table_lookup_slots_by_shape(
          ft, bag_count, leave_len, is_exch ? 1 : 0, &bucket_count);
      uint32_t *bitmaps = force_table_lookup_bitmaps_by_shape(
          ft, bag_count, leave_len, is_exch ? 1 : 0);
      if (bucket_count == 0 || bitmaps == NULL) {
        continue;
      }
      const uint32_t leave_bm = leave_bitmaps[m];
      LeaveType move_type = LEAVE_TYPE_ALL;
      bool move_type_known = false;
      for (int t = 0; t < bucket_count; t++) {
        const uint32_t req = bitmaps[t];
        if ((leave_bm & req) != req) continue;
        ForceTargetSlot *slot = &slots[t];
        if (slot->deficit <= 0 || (int)slot->kind != priority) {
          continue;
        }
        // Aggregator stores diff = pre_action_diff + move_score (post-action,
        // from the perspective of the player on turn). Match against same.
        // For exchanges/passes score==0 so eff_diff == cur_diff.
        const int eff_diff = cur_diff + score;
        if (eff_diff < slot->diff_min || eff_diff > slot->diff_max) {
          continue;
        }
        if (slot->subleave_count == 2 &&
            slot->subleave_mls[0] == slot->subleave_mls[1] &&
            leaves[m].array[slot->subleave_mls[0]] < 2) {
          continue;
        }
        if (slot->leave_type != LEAVE_TYPE_ALL) {  // typed cell (L5/L6 only)
          if (!move_type_known) {
            move_type = force_classify_leave(&leaves[m], ld);
            move_type_known = true;
          }
          if (move_type != (LeaveType)slot->leave_type) {
            continue;
          }
        }
        ForceTarget *target = slot->cold;
        game_runner->force_triggered = true;
        game_runner->pending_force_target = target;
        game_runner->pending_force_player_index = p_idx;
        game_runner->pending_force_diff = cur_diff;
        return move;
      }
    }
  }
  return NULL;
}

static const Move *game_runner_choose_best_move(AutoplayWorker *autoplay_worker,
                                                GameRunner *game_runner) {
  autoplay_worker->turn_was_solved = false;
  autoplay_worker->turn_was_simmed = false;
  const int player_on_turn_index =
      game_get_player_on_turn_index(game_runner->game);
  PlayChooser *play_chooser = game_runner->play_choosers[player_on_turn_index];
  if (play_chooser != NULL) {
    game_timer_start_turn(&game_runner->game_timer, player_on_turn_index);
    play_chooser_choose_move(play_chooser, game_runner->game,
                             &game_runner->play_chooser_move,
                             autoplay_worker->error_stack);
    game_timer_end_turn(&game_runner->game_timer);
    if (!error_stack_is_empty(autoplay_worker->error_stack)) {
      error_stack_print_and_reset(autoplay_worker->error_stack);
      log_fatal("autoplay PlayChooser failed for player %d on turn %d of "
                "game number %llu with seed %llu",
                player_on_turn_index + 1, game_runner->turn_number + 1,
                (unsigned long long)game_runner->game_number + 1,
                (unsigned long long)game_runner->seed);
    }
    if (autoplay_get_bench_static_move()) {
      return get_top_equity_move(
          game_runner->game, autoplay_worker->move_lists[player_on_turn_index]);
    }
    return &game_runner->play_chooser_move;
  }
  // The end of the game, for a player that solves it: the endgame once the bag
  // is empty, the pre-endgame while it is small.
  const AutoplaySolverSettings *solver_settings =
      &autoplay_worker->args.solver_settings[player_on_turn_index];
  if (autoplay_worker->solver_ctx &&
      autoplay_solver_applies(solver_settings, game_runner->game)) {
    ErrorStack *error_stack = autoplay_worker->error_stack;
    const Move *solved = autoplay_solver_solve(
        autoplay_worker->solver_ctx, solver_settings, game_runner->game,
        autoplay_worker->shared_data->solver_tt,
        autoplay_worker->shared_data->solver_num_threads,
        autoplay_solver_seed(game_runner->seed, game_runner->turn_number,
                             player_on_turn_index),
        autoplay_worker->shared_data->thread_control,
        autoplay_worker->captures_positions, error_stack);
    if (!solved && error_stack_is_empty(error_stack)) {
      // The run was stopped -- by the user, or a contribute task's time limit
      // -- before or during the solve, which chose nothing. The run is being
      // abandoned (a task's results are discarded), so the game plays out on
      // static plays, as a stopped simulation's turn does: every later solve
      // and simulation returns at once. Or the player's movegen budget for
      // the move ran out before the solve chose anything, and its best move
      // so far is the static one.
      return get_top_move_for_player_on_turn(
          game_runner->game, autoplay_worker->move_lists[player_on_turn_index],
          autoplay_worker->captures_positions);
    }
    if (!error_stack_is_empty(error_stack)) {
      error_stack_print_and_reset(error_stack);
      log_fatal("autoplay worker %d failed to solve for player %d on turn %d "
                "of game number %llu with seed %llu",
                autoplay_worker->worker_index, player_on_turn_index + 1,
                game_runner->turn_number + 1,
                (unsigned long long)game_runner->game_number + 1,
                (unsigned long long)game_runner->seed);
    }
    autoplay_worker->turn_was_solved = true;
    return solved;
  }
  const SimArgs *sim_args = (player_on_turn_index == 0)
                                ? &autoplay_worker->args.p1_sim_args
                                : &autoplay_worker->args.p2_sim_args;
  if (sim_args->num_plies == 0) {
    return get_top_move_for_player_on_turn(
        game_runner->game, autoplay_worker->move_lists[player_on_turn_index],
        autoplay_worker->captures_positions);
  }
  return game_runner_get_top_simming_move(autoplay_worker, game_runner);
}

// Extract tile indices (python-canonical 0='?'..26='Z') from a Rack into
// `out_buf`, returning the count written. Assumes magpie's English ML
// encoding matches the python canonical (blank=0, A=1..Z=26).
static int vmodel_extract_rack_indices(const Rack *rack, uint8_t *out_buf,
                                       int max_len) {
  int n = 0;
  const uint16_t dist_size = rack_get_dist_size(rack);
  for (uint16_t ml = 0; ml < dist_size && n < max_len; ml++) {
    const int c = rack_get_letter(rack, ml);
    for (int k = 0; k < c && n < max_len; k++) {
      // Blanks-in-play retain BLANK_MASK bit; canonical encoding wants
      // index 0 for blanks and 1..26 for letters. ML 0 is the unplayed
      // blank; played blanks have the mask bit set. For leave/rack here
      // we want the underlying tile identity, not the played-as letter,
      // so unblank.
      const int unblanked = get_unblanked_machine_letter(ml);
      out_buf[n++] = (uint8_t)unblanked;
    }
  }
  return n;
}

// V-model picks (precomputed table) dispatch counters. Per-turn and
// total. Logged at shutdown alongside the inference-path stats.
static _Atomic uint64_t g_vmodel_picks_hits = 0;
static _Atomic uint64_t g_vmodel_picks_misses = 0;

// Try the precomputed rack→move table for the current turn. Returns
// a Move* if hit (caller uses verbatim), NULL on miss / no table /
// non-empty board. Same turn + bag=93 board-empty gate as
// vmodel_pick_top_move so the two share the same applicability.
static const Move *try_vmodel_picks_pick(AutoplayWorker *autoplay_worker,
                                          GameRunner *game_runner) {
  AutoplaySharedData *shared = game_runner->shared_data;
  if (!shared->vmodel_picks_any_loaded) return NULL;
  const int game_turn = game_runner->turn_number + 1;
  if (game_turn < 1 || game_turn > 6) return NULL;
  const VModelPicks *picks = shared->vmodel_picks[game_turn];
  if (!picks) return NULL;
  Game *game = game_runner->game;
  if (board_get_tiles_played(game_get_board(game)) != 0) return NULL;

  const int player_on_turn_index = game_get_player_on_turn_index(game);
  Rack *player_rack =
      player_get_rack(game_get_player(game, player_on_turn_index));
  uint8_t key[VMODEL_PICKS_RACK_KEY_LEN];
  vmodel_picks_key_for_rack(player_rack, key);
  const Move *m = vmodel_picks_lookup(picks, key);
  if (m == NULL) {
    atomic_fetch_add_explicit(&g_vmodel_picks_misses, 1,
                              memory_order_relaxed);
    return NULL;
  }
  atomic_fetch_add_explicit(&g_vmodel_picks_hits, 1,
                            memory_order_relaxed);
  // Copy into spare so the caller has a stable Move* even after the
  // picks table is destroyed (defensive — table lives for process
  // lifetime, but matches the existing eb_forced_move pattern).
  MoveList *ml = autoplay_worker->eb_move_list
                     ? autoplay_worker->eb_move_list
                     : autoplay_worker->move_lists[player_on_turn_index];
  Move *spare = move_list_get_spare_move(ml);
  move_copy(spare, m);
  return spare;
}

// Diagnostic counters incremented every time vmodel fires. Atomic so
// concurrent workers don't lose updates. Printed at shutdown via
// vmodel_log_stats().
static _Atomic uint64_t g_vmodel_invocations  = 0;  // function entered (turn matched)
static _Atomic uint64_t g_vmodel_total_calls  = 0;  // best_move successfully picked
static _Atomic uint64_t g_vmodel_no_pick      = 0;  // turn matched but no scoreable move
static _Atomic uint64_t g_vmodel_disagreements = 0; // best_move != equity-top
static _Atomic uint64_t g_vmodel_eg_called    = 0;  // endgame pick: model found for unseen
static _Atomic uint64_t g_vmodel_eg_picked    = 0;  // endgame pick: returned a model move
// How often the endgame picker CHOSE the pass. Before 2026-07-28 the picker
// could not pass at all (movegen emits none and, unlike the opener picker, it
// never added one), so every bags-9+ fill playout embedded a never-pass policy.
// This counter sizes that hole: pass-picks / eg-picks says whether the existing
// labels need re-collecting.
static _Atomic uint64_t g_vmodel_eg_pass_picked = 0;
// Split the pass-picks by how much they actually matter, so the raw rate is not
// mistaken for impact: MARGIN = pass win% minus the best play's, LIVE = the
// pass is not in a decided position (0.02 < p < 0.98). A pass that wins by
// 0.001 in a hopeless position is noise; one that wins by 0.1 while the mover
// is ahead is the real thing.
// Why the endgame picker declined, and how many individual moves it could not
// score. "HastyBot fell back 0.03%" hides two different things: a position with
// NO scoreable move (counted below), and a position that returned a move while
// silently dropping most candidates. Over 100M games even 0.03% is ~150k plies,
// so both need to be counted, not assumed.
static _Atomic uint64_t g_vmodel_eg_null_nomodel  = 0;  // no model for this bag
// Which bag_key the no-model calls land on. If they are bag_key<8 the bag has
// emptied and the position belongs to the EXACT endgame solver, not to a model
// lookup that misses and hands the move to HastyBot.
#define VM_NOMODEL_HIST 24
static _Atomic uint64_t g_vmodel_eg_nomodel_hist[VM_NOMODEL_HIST];
static _Atomic uint64_t g_vmodel_eg_null_nomoves  = 0;  // movegen produced none
static _Atomic uint64_t g_vmodel_eg_null_unscored = 0;  // moves existed, none scoreable
static _Atomic uint64_t g_vmodel_eg_mv_total      = 0;  // candidate moves seen
static _Atomic uint64_t g_vmodel_eg_mv_unscored   = 0;  // of those, returned p<0
static _Atomic uint64_t g_vmodel_eg_list_full     = 0;  // movegen filled the list -> moves dropped
// PRE-ENDGAME pick shape, split by who chose: [0]=HastyBot equity, [1]=V-model.
// Tests whether the model fishes (1-tile plays keeping blanks/S) far more than
// equity does -- a fishing policy leaves 6 tiles on the rack, so the endgame it
// hands the solver is deeper and much more expensive. Only counts plies with
// tiles still in the bag; the 0-in-bag tail is exact-solved, not policy-chosen.
static _Atomic uint64_t g_pp_pick_tiles[2][8];
static _Atomic uint64_t g_pp_pick_blank[2];
static _Atomic uint64_t g_pp_pick_s[2];
static _Atomic uint64_t g_pp_pick_total[2];
// Move TYPE of each pre-endgame pick: [src][0=pass,1=exchange,2=tile-play,3=other].
// The tiles_played=0 bucket should be unreachable through this path (movegen
// emits no passes, and an exchange plays >=1 tile), so if it is non-empty the
// bucketing is wrong -- measure rather than infer.
static _Atomic uint64_t g_pp_pick_type[2][4];
// When the model PICKS A PASS, how much win% does it claim over the best tile
// play it declined? At bag_key 8 the physical bag holds 1 tile, so a pass draws
// nothing -- it cannot improve the rack, it only burns tempo, and six end the
// game. A large claimed edge there is far more likely a mis-scored pass head
// (K0_L7 is sixpass_diff-bucketed) than a real judgement. Sums are in
// micro-units to keep the atomics integral.
static _Atomic uint64_t g_pass_pick_n     = 0;
static _Atomic uint64_t g_pass_p_sum      = 0;  // pass win% * 1e6
static _Atomic uint64_t g_pass_alt_sum    = 0;  // best non-pass win% * 1e6
static _Atomic uint64_t g_pass_no_alt     = 0;  // pass was the ONLY scoreable move
static _Atomic uint64_t g_pass_gap_hist[10];    // (pass - best_play) in 0.1 bins
// How playouts actually END. Tests directly whether six-pass terminations are
// happening at all, rather than inferring it from ply counts (which is wrong
// under MAGPIE_PP_FANOUT: one worklist line branches many playouts).
static _Atomic uint64_t g_term_standard = 0;
static _Atomic uint64_t g_term_sixpass  = 0;
// Picker decisions where exchanges were barred by the standoff guard (2026-10-30).
static _Atomic uint64_t g_exch_guard_blocked = 0;
static _Atomic uint64_t g_vmodel_eg_pass_big  = 0;  // margin >= 0.05
static _Atomic uint64_t g_vmodel_eg_pass_live = 0;  // 0.02 < pass p < 0.98
// MAGPIE_VMODEL_PLAYOUT_NO_PASS=1: the V-model playout policy never picks a pass
// (kind 0). Used when RE-LABELLING a pass stratum: the on-turn mover's pass is
// the recorded move, and the opponent's reply is chosen by the bag model but
// restricted to real moves, so the (self-referential) pass sub-model is never
// consulted in its own label. -1 = uninitialized (lazy getenv on first pick).
static _Atomic int g_vmodel_playout_no_pass   = -1;
// MAGPIE_PP_MOVER_FORCE_PASS=1: in pp_playout_outcome, FORCE the mover (the
// player who made the recorded move) to keep passing every turn while the
// opponent optimally responds with a deterministic six-pass pass-back option
// (rack-sum tally, worst-case mover rack). Drives the game to the CONSECUTIVE_
// ZEROS terminus so a pass while behind actually loses. Used to RE-LABEL K0_L7.
// -1 = uninitialized (lazy getenv on first outcome).
static _Atomic int g_pp_mover_force_pass      = -1;
static _Atomic uint64_t g_vmodel_pick_pass    = 0;  // best_move was a pass
static _Atomic uint64_t g_vmodel_pick_exch    = 0;  // best_move was an exchange
static _Atomic uint64_t g_vmodel_pick_play    = 0;  // best_move was a play
static _Atomic uint64_t g_vmodel_top_pass     = 0;  // top-equity was a pass
static _Atomic uint64_t g_vmodel_top_exch     = 0;  // top-equity was an exchange
static _Atomic uint64_t g_vmodel_top_play     = 0;  // top-equity was a play
// Per-kind histograms over picked-move leave point-sum (0..50, clamped).
// For pass: leave == rack, so this is rack point sum.
// For exch/play: this is the kept-tile point sum.
#define VMDBG_PTS_BUCKETS 51
static _Atomic uint64_t g_vmodel_pts_hist_pass[VMDBG_PTS_BUCKETS];
static _Atomic uint64_t g_vmodel_pts_hist_exch[VMDBG_PTS_BUCKETS];
static _Atomic uint64_t g_vmodel_pts_hist_play[VMDBG_PTS_BUCKETS];
// Distribution of n_tiles_exchanged (1..7) when the pick was an exchange.
static _Atomic uint64_t g_vmodel_exch_n_hist[8];
// Histogram over rack-point-sum across ALL vmodel invocations (so we can
// sanity-check that the rack distribution is what we think it is).
static _Atomic uint64_t g_vmodel_rack_pts_hist[VMDBG_PTS_BUCKETS];

// Rank of the chosen move within its kind, equity-sorted (0 = top equity).
// Tracks whether the V model usually picks near the top of HastyBot's
// equity ranking (=> can be safely truncated to top-N candidates) or
// scatters across the list. One slot per rank up to MAX (last slot
// clamps anything deeper). MAX sized to fit the worst-case opener move
// count comfortably (plays can hit ~2000 candidates with ?-rich racks).
#define VMDBG_RANK_BUCKETS 2048
static _Atomic uint64_t g_vmodel_play_rank_hist[VMDBG_RANK_BUCKETS];
static _Atomic uint64_t g_vmodel_exch_rank_hist[VMDBG_RANK_BUCKETS];
// Total candidates in move list per kind (sum of counts across picks).
static _Atomic uint64_t g_vmodel_n_play_total = 0;
static _Atomic uint64_t g_vmodel_n_exch_total = 0;
static _Atomic uint64_t g_vmodel_n_call_total = 0;
// Cache hit/miss totals.
static _Atomic uint64_t g_vmodel_cache_hits = 0;
static _Atomic uint64_t g_vmodel_cache_misses = 0;

// Per-call cache: dedup vmodel_predict by (kind, canonical-leave, diff).
// Within a single vmodel_pick_top_move call, the rack is fixed, so the
// triple (kind, leave, diff) fully determines the prediction. Many move
// lists have duplicate signatures — e.g. bingos with the same word at
// different board positions all have leave="" and same score → same
// prediction. Caching collapses 100s of inferences to 1 per unique
// signature.
#define VMCACHE_SLOTS 1024
typedef struct VmCacheEntry {
  uint8_t used;
  uint8_t kind;
  uint8_t leave_len;
  uint8_t leave[STATIC_LEAVES_MAX_LEN];
  int32_t diff;
  float   p;
} VmCacheEntry;

static inline uint32_t vmcache_hash(uint8_t kind, const uint8_t *leave,
                                     int leave_len, int diff) {
  uint32_t h = 2166136261u;  // FNV-1a
  h = (h ^ kind) * 16777619u;
  h = (h ^ (uint32_t)diff) * 16777619u;
  h = (h ^ (uint32_t)leave_len) * 16777619u;
  for (int i = 0; i < leave_len; i++) {
    h = (h ^ leave[i]) * 16777619u;
  }
  return h;
}

// Look up cache for (kind, canonical leave, diff); return -1.0f if miss.
static float vmcache_get(const VmCacheEntry *cache, uint8_t kind,
                          const uint8_t *cleave, int leave_len, int diff) {
  uint32_t h = vmcache_hash(kind, cleave, leave_len, diff);
  for (int probe = 0; probe < VMCACHE_SLOTS; probe++) {
    uint32_t idx = (h + probe) & (VMCACHE_SLOTS - 1);
    const VmCacheEntry *e = &cache[idx];
    if (!e->used) return -2.0f;  // empty slot — miss
    if (e->kind == kind && e->leave_len == leave_len && e->diff == diff &&
        memcmp(e->leave, cleave, leave_len) == 0) {
      return e->p;
    }
  }
  return -2.0f;
}

static void vmcache_put(VmCacheEntry *cache, uint8_t kind,
                        const uint8_t *cleave, int leave_len, int diff,
                        float p) {
  uint32_t h = vmcache_hash(kind, cleave, leave_len, diff);
  for (int probe = 0; probe < VMCACHE_SLOTS; probe++) {
    uint32_t idx = (h + probe) & (VMCACHE_SLOTS - 1);
    VmCacheEntry *e = &cache[idx];
    if (!e->used) {
      e->used = 1;
      e->kind = kind;
      e->leave_len = (uint8_t)leave_len;
      memcpy(e->leave, cleave, leave_len);
      e->diff = diff;
      e->p = p;
      return;
    }
  }
  // Full — overwrite hash slot (rare with 1024 slots and ~500 candidates).
  uint32_t idx = h & (VMCACHE_SLOTS - 1);
  VmCacheEntry *e = &cache[idx];
  e->used = 1;
  e->kind = kind;
  e->leave_len = (uint8_t)leave_len;
  memcpy(e->leave, cleave, leave_len);
  e->diff = diff;
  e->p = p;
}
// English tile point values, indexed by python-canonical 0..26.
static const uint8_t k_vmodel_tile_pts[27] = {
    0,1,3,3,2,1,4,2,4,1,8,5,1,3,1,1,3,10,1,1,1,1,4,4,8,4,10};
static int vmodel_indices_to_pts(const uint8_t *idx, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (idx[i] < 27) s += k_vmodel_tile_pts[idx[i]];
  }
  return s;
}

void vmodel_log_stats(void) {
  {
    const uint64_t vm = atomic_load_explicit(&g_vmtc_v_moves, memory_order_relaxed);
    if (vm) {
      const uint64_t vp = atomic_load_explicit(&g_vmtc_v_picks, memory_order_relaxed);
      const uint64_t vk = atomic_load_explicit(&g_vmtc_v_pick, memory_order_relaxed);
      fprintf(stderr,
              "vmodel: TURN-CACHE VERIFY: moves %llu, win%% off by >1e-6 %llu, "
              "rounded win%% differs %llu; picks %llu, different pick %llu (%.6f%%)\n",
              (unsigned long long)vm,
              (unsigned long long)atomic_load_explicit(&g_vmtc_v_pdiff, memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&g_vmtc_v_round, memory_order_relaxed),
              (unsigned long long)vp, (unsigned long long)vk,
              vp ? 100.0 * (double)vk / (double)vp : 0.0);
    }
    const uint64_t sc = atomic_load_explicit(&g_vmtc_v_sortchecks, memory_order_relaxed);
    if (sc) {
      const uint64_t sp = atomic_load_explicit(&g_vmtc_v_sortpick, memory_order_relaxed);
      fprintf(stderr,
              "vmodel: NO-SORT VERIFY: picks %llu, differ from sorted pick %llu (%.6f%%)\n",
              (unsigned long long)sc, (unsigned long long)sp,
              100.0 * (double)sp / (double)sc);
    }
    const uint64_t zc = atomic_load_explicit(&g_vmtc_sparse_checks, memory_order_relaxed);
    if (zc) {
      fprintf(stderr,
              "vmodel: SPARSE VERIFY: cache misses %llu, z0 not bit-identical %llu\n",
              (unsigned long long)zc,
              (unsigned long long)atomic_load_explicit(&g_vmtc_sparse_mismatch,
                                                       memory_order_relaxed));
    }
    if (vm) {
      fprintf(stderr, "vmodel: FAST-LEAVE VERIFY: moves %llu, leave differs %llu\n",
              (unsigned long long)vm,
              (unsigned long long)atomic_load_explicit(&g_vmtc_v_leave,
                                                       memory_order_relaxed));
    }
  }
  {
    const uint64_t ts = atomic_load_explicit(&g_term_standard, memory_order_relaxed);
    const uint64_t tz = atomic_load_explicit(&g_term_sixpass, memory_order_relaxed);
    if (ts + tz)
      fprintf(stderr, "vmodel: PLAYOUT TERMINI: standard-out %llu, six-pass %llu (%.2f%%)\n",
              (unsigned long long)ts, (unsigned long long)tz,
              100.0 * (double)tz / (double)(ts + tz));
  }
  {
    const uint64_t pn = atomic_load_explicit(&g_pass_pick_n, memory_order_relaxed);
    if (pn) {
      const uint64_t noalt = atomic_load_explicit(&g_pass_no_alt, memory_order_relaxed);
      const uint64_t withalt = pn - noalt;
      fprintf(stderr, "vmodel: MODEL CHOSE PASS %llu time(s); only-legal-move %llu\n",
              (unsigned long long)pn, (unsigned long long)noalt);
      if (withalt) {
        fprintf(stderr, "vmodel:   mean win%% claimed for the pass %.4f vs best "
                "declined play %.4f (edge %+.4f)\n",
                (double)atomic_load_explicit(&g_pass_p_sum, memory_order_relaxed) / 1e6 / (double)pn,
                (double)atomic_load_explicit(&g_pass_alt_sum, memory_order_relaxed) / 1e6 / (double)withalt,
                ((double)atomic_load_explicit(&g_pass_p_sum, memory_order_relaxed) / (double)pn
                 - (double)atomic_load_explicit(&g_pass_alt_sum, memory_order_relaxed) / (double)withalt) / 1e6);
        char hb[400]; int hn = 0;
        hn += snprintf(hb + hn, sizeof(hb) - hn, "vmodel:   edge histogram:");
        for (int i = 0; i < 10; i++) {
          hn += snprintf(hb + hn, sizeof(hb) - hn, " %.1f-%.1f:%llu", i / 10.0,
                         (i + 1) / 10.0,
                         (unsigned long long)atomic_load_explicit(&g_pass_gap_hist[i], memory_order_relaxed));
        }
        fprintf(stderr, "%s\n", hb);
      }
    }
  }
  // Pre-endgame pick shape. OUTSIDE the `if (egc)` gate on purpose: the
  // equity-only arm of the fishing A/B loads no models, so egc is 0 and this
  // would print nothing exactly when it is needed for comparison.
for (int src = 0; src < 2; src++) {
    const uint64_t tot = atomic_load_explicit(&g_pp_pick_total[src],
                                          memory_order_relaxed);
    if (tot == 0) continue;
    char hb[512]; int hn = 0;
    hn += snprintf(hb + hn, sizeof(hb) - hn,
               "vmodel: PRE-ENDGAME picks by %s (%llu): tiles",
               src ? "MODEL " : "EQUITY", (unsigned long long)tot);
    for (int k = 0; k <= 7; k++) {
      const uint64_t c = atomic_load_explicit(&g_pp_pick_tiles[src][k],
                                          memory_order_relaxed);
      hn += snprintf(hb + hn, sizeof(hb) - hn, " %d:%.1f%%", k,
                 100.0 * (double)c / (double)tot);
    }
    fprintf(stderr, "%s\n", hb);
    fprintf(stderr, "vmodel:   %s types: pass %llu, exch %llu, play %llu, other %llu\n",
            src ? "MODEL " : "EQUITY",
            (unsigned long long)atomic_load_explicit(&g_pp_pick_type[src][0], memory_order_relaxed),
            (unsigned long long)atomic_load_explicit(&g_pp_pick_type[src][1], memory_order_relaxed),
            (unsigned long long)atomic_load_explicit(&g_pp_pick_type[src][2], memory_order_relaxed),
            (unsigned long long)atomic_load_explicit(&g_pp_pick_type[src][3], memory_order_relaxed));
    fprintf(stderr, "vmodel:   %s keeps blank %.1f%%, keeps S %.1f%%\n",
        src ? "MODEL " : "EQUITY",
        100.0 * (double)atomic_load_explicit(&g_pp_pick_blank[src], memory_order_relaxed) / (double)tot,
        100.0 * (double)atomic_load_explicit(&g_pp_pick_s[src], memory_order_relaxed) / (double)tot);
  }
  {
    const uint64_t hs = atomic_load_explicit(&g_vmh_scored, memory_order_relaxed);
    if (hs) fprintf(stderr, "vmodel: hierarchical (.vmh) models scored %llu moves\n",
                    (unsigned long long)hs);
  }
  // Endgame chain: pre-endgame model picks (MAGPIE_VMODEL_BAGS). "found" =
  // a model existed for the current unseen bag; "picked" = it returned a move.
  {
    const uint64_t egc = atomic_load_explicit(&g_vmodel_eg_called,
                                              memory_order_relaxed);
    if (egc) {
      const uint64_t egp = atomic_load_explicit(&g_vmodel_eg_picked,
                                                memory_order_relaxed);
      const uint64_t egpp = atomic_load_explicit(&g_vmodel_eg_pass_picked,
                                                 memory_order_relaxed);
      fprintf(stderr, "vmodel: endgame pre-endgame picks: model found %llu, "
              "returned a move %llu (%.1f%%), of which PASS %llu (%.2f%%)\n",
              (unsigned long long)egc, (unsigned long long)egp,
              100.0 * (double)egp / (double)egc,
              (unsigned long long)egpp,
              egp ? 100.0 * (double)egpp / (double)egp : 0.0);
      const uint64_t egpb = atomic_load_explicit(&g_vmodel_eg_pass_big,
                                                 memory_order_relaxed);
      const uint64_t egpl = atomic_load_explicit(&g_vmodel_eg_pass_live,
                                                 memory_order_relaxed);
      fprintf(stderr, "vmodel:   of those passes: margin>=0.05 %llu (%.2f%% of "
              "picks), live(0.02<p<0.98) %llu (%.2f%% of picks)\n",
              (unsigned long long)egpb,
              egp ? 100.0 * (double)egpb / (double)egp : 0.0,
              (unsigned long long)egpl,
              egp ? 100.0 * (double)egpl / (double)egp : 0.0);
      fprintf(stderr, "vmodel:   standoff guard barred exchanges in %llu picks\n",
              (unsigned long long)atomic_load_explicit(&g_exch_guard_blocked,
                                                       memory_order_relaxed));
      if (g_s2_on) {
        const uint64_t sp = atomic_load_explicit(&g_s2_picks, memory_order_relaxed);
        const uint64_t ts = atomic_load_explicit(&g_s2_tie_sets, memory_order_relaxed);
        const uint64_t tc = atomic_load_explicit(&g_s2_tie_changed, memory_order_relaxed);
        fprintf(stderr, "strategy2: %llu picks; tie sets %llu (%.2f%%), spread model "
                "changed the pick %llu (%.2f%%)\n", (unsigned long long)sp,
                (unsigned long long)ts, sp ? 100.0 * (double)ts / (double)sp : 0.0,
                (unsigned long long)tc, sp ? 100.0 * (double)tc / (double)sp : 0.0);
        if (g_sr_on) {
          const uint64_t sc = atomic_load_explicit(&g_sr_changed, memory_order_relaxed);
          fprintf(stderr, "spread rules: changed the pick %llu (%.2f%% of picks)\n",
                  (unsigned long long)sc, sp ? 100.0 * (double)sc / (double)sp : 0.0);
        }
        fprintf(stderr, "strategy2: pass removed -- bingo playable %llu, close game %llu, "
                "rack value < cutoff %llu, rack not in table %llu; kept (only move) %llu\n",
                (unsigned long long)atomic_load_explicit(&g_s2_pass_no_bingo, memory_order_relaxed),
                (unsigned long long)atomic_load_explicit(&g_s2_pass_no_close, memory_order_relaxed),
                (unsigned long long)atomic_load_explicit(&g_s2_pass_no_value, memory_order_relaxed),
                (unsigned long long)atomic_load_explicit(&g_s2_rack_missing, memory_order_relaxed),
                (unsigned long long)atomic_load_explicit(&g_s2_pass_kept_only, memory_order_relaxed));
      }
      fprintf(stderr, "vmodel:   HastyBot fell back: no-model %llu, no-moves "
              "%llu, none-scoreable %llu | moves unscored %llu/%llu (%.3f%%)\n",
              (unsigned long long)atomic_load_explicit(&g_vmodel_eg_null_nomodel, memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&g_vmodel_eg_null_nomoves, memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&g_vmodel_eg_null_unscored, memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&g_vmodel_eg_mv_unscored, memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&g_vmodel_eg_mv_total, memory_order_relaxed),
              atomic_load_explicit(&g_vmodel_eg_mv_total, memory_order_relaxed)
                ? 100.0 * (double)atomic_load_explicit(&g_vmodel_eg_mv_unscored, memory_order_relaxed)
                        / (double)atomic_load_explicit(&g_vmodel_eg_mv_total, memory_order_relaxed)
                : 0.0);
      {
        const uint64_t lf = atomic_load_explicit(&g_vmodel_eg_list_full,
                                                 memory_order_relaxed);
        if (lf > 0) {
          fprintf(stderr, "vmodel:   !! MOVE LIST SATURATED on %llu position(s)"
                  " -- ranking saw a TRUNCATED candidate set\n",
                  (unsigned long long)lf);
        }
      }
      if (g_pp_sign_cap != 0) {   // >0 capped, <0 never -- both worth reporting
        const long pl = atomic_load_explicit(&g_pp_sign_played,
                                             memory_order_relaxed);
        const long sk = atomic_load_explicit(&g_pp_sign_skipped,
                                             memory_order_relaxed);
        fprintf(stderr,
                "pp_index: sign playouts %ld, skipped %ld (%.1f%% skipped, "
                "cap %d/cell) -- skipped rows emit sign=%d and still credit\n",
                pl, sk, (pl + sk) ? 100.0 * (double)sk / (double)(pl + sk) : 0.0,
                g_pp_sign_cap, PP_SIGN_UNSAMPLED);
      }
      {
        char hb[512]; int hn = 0;
        hn += snprintf(hb + hn, sizeof(hb) - hn, "vmodel:   no-model by bag_key:");
        for (int bk = 0; bk < VM_NOMODEL_HIST; bk++) {
          const uint64_t c = atomic_load_explicit(&g_vmodel_eg_nomodel_hist[bk],
                                                  memory_order_relaxed);
          if (c && hn < (int)sizeof(hb) - 32)
            hn += snprintf(hb + hn, sizeof(hb) - hn, " %d=%llu", bk,
                           (unsigned long long)c);
        }
        fprintf(stderr, "%s\n", hb);
      }
    }
  }
  // Always emit picks stats up-front — when picks cover every rack the
  // inference path may have zero invocations, in which case we'd skip
  // the rest of this function but still want to report the picks usage.
  const uint64_t ph_top = atomic_load_explicit(&g_vmodel_picks_hits,
                                                memory_order_relaxed);
  const uint64_t pm_top = atomic_load_explicit(&g_vmodel_picks_misses,
                                                memory_order_relaxed);
  if (ph_top + pm_top) {
    fprintf(stderr,
            "vmodel_picks: %llu hits, %llu misses (%.2f%% hit rate)\n",
            (unsigned long long)ph_top, (unsigned long long)pm_top,
            100.0 * (double)ph_top / (double)(ph_top + pm_top));
  }
  const uint64_t invos = atomic_load_explicit(&g_vmodel_invocations,
                                              memory_order_relaxed);
  if (invos == 0) return;
  const uint64_t total = atomic_load_explicit(&g_vmodel_total_calls,
                                              memory_order_relaxed);
  const uint64_t nop = atomic_load_explicit(&g_vmodel_no_pick,
                                            memory_order_relaxed);
  const uint64_t disagree = atomic_load_explicit(&g_vmodel_disagreements,
                                                  memory_order_relaxed);
  const uint64_t pp = atomic_load_explicit(&g_vmodel_pick_pass, memory_order_relaxed);
  const uint64_t pe = atomic_load_explicit(&g_vmodel_pick_exch, memory_order_relaxed);
  const uint64_t pl = atomic_load_explicit(&g_vmodel_pick_play, memory_order_relaxed);
  const uint64_t tp = atomic_load_explicit(&g_vmodel_top_pass, memory_order_relaxed);
  const uint64_t te = atomic_load_explicit(&g_vmodel_top_exch, memory_order_relaxed);
  const uint64_t tl = atomic_load_explicit(&g_vmodel_top_play, memory_order_relaxed);
  fprintf(stderr,
          "vmodel: %llu invocations | %llu picks | %llu no-pick | "
          "%llu disagreed with top equity (%.2f%% of picks)\n",
          (unsigned long long)invos, (unsigned long long)total,
          (unsigned long long)nop, (unsigned long long)disagree,
          total ? 100.0 * (double)disagree / (double)total : 0.0);
  fprintf(stderr,
          "vmodel: pick distribution: pass=%llu (%.1f%%) exch=%llu (%.1f%%) "
          "play=%llu (%.1f%%)\n",
          (unsigned long long)pp, total ? 100.0*pp/total : 0.0,
          (unsigned long long)pe, total ? 100.0*pe/total : 0.0,
          (unsigned long long)pl, total ? 100.0*pl/total : 0.0);
  fprintf(stderr,
          "vmodel: top-equity dist:  pass=%llu (%.1f%%) exch=%llu (%.1f%%) "
          "play=%llu (%.1f%%)\n",
          (unsigned long long)tp, total ? 100.0*tp/total : 0.0,
          (unsigned long long)te, total ? 100.0*te/total : 0.0,
          (unsigned long long)tl, total ? 100.0*tl/total : 0.0);

  // Histograms — print non-empty buckets.
  fprintf(stderr, "vmodel: ALL-invocation rack-pts hist:\n");
  for (int b = 0; b < VMDBG_PTS_BUCKETS; b++) {
    uint64_t c = atomic_load_explicit(&g_vmodel_rack_pts_hist[b], memory_order_relaxed);
    if (c) fprintf(stderr, "  %s%d: %llu\n", b == VMDBG_PTS_BUCKETS-1 ? ">=" : "",
                   b, (unsigned long long)c);
  }
  fprintf(stderr, "vmodel: PASS leave-pts hist (rack pts when passing):\n");
  for (int b = 0; b < VMDBG_PTS_BUCKETS; b++) {
    uint64_t c = atomic_load_explicit(&g_vmodel_pts_hist_pass[b], memory_order_relaxed);
    if (c) fprintf(stderr, "  %s%d: %llu\n", b == VMDBG_PTS_BUCKETS-1 ? ">=" : "",
                   b, (unsigned long long)c);
  }
  fprintf(stderr, "vmodel: EXCH leave-pts hist (kept-tile pts when exchanging):\n");
  for (int b = 0; b < VMDBG_PTS_BUCKETS; b++) {
    uint64_t c = atomic_load_explicit(&g_vmodel_pts_hist_exch[b], memory_order_relaxed);
    if (c) fprintf(stderr, "  %s%d: %llu\n", b == VMDBG_PTS_BUCKETS-1 ? ">=" : "",
                   b, (unsigned long long)c);
  }
  fprintf(stderr, "vmodel: EXCH n_tiles_exch hist (1..7 throwbacks):\n");
  for (int b = 1; b < 8; b++) {
    uint64_t c = atomic_load_explicit(&g_vmodel_exch_n_hist[b], memory_order_relaxed);
    if (c) fprintf(stderr, "  exch %d tiles: %llu\n", b, (unsigned long long)c);
  }
  fprintf(stderr, "vmodel: PLAY leave-pts hist (kept-tile pts after a play):\n");
  for (int b = 0; b < VMDBG_PTS_BUCKETS; b++) {
    uint64_t c = atomic_load_explicit(&g_vmodel_pts_hist_play[b], memory_order_relaxed);
    if (c) fprintf(stderr, "  %s%d: %llu\n", b == VMDBG_PTS_BUCKETS-1 ? ">=" : "",
                   b, (unsigned long long)c);
  }
  // Equity-rank histogram per kind: how deep into the equity-sorted
  // candidate list does the V model pick? Tight to the top → top-N
  // truncation is safe; long tail → vmodel needs full list.
  fprintf(stderr, "vmodel: PLAY equity-rank hist (picked play's index in"
                  " equity-sorted plays):\n");
  for (int b = 0; b < VMDBG_RANK_BUCKETS; b++) {
    uint64_t c = atomic_load_explicit(&g_vmodel_play_rank_hist[b],
                                       memory_order_relaxed);
    if (c) fprintf(stderr, "  %srank %d: %llu\n",
                   b == VMDBG_RANK_BUCKETS-1 ? ">=" : "",
                   b, (unsigned long long)c);
  }
  fprintf(stderr, "vmodel: EXCH equity-rank hist (picked exch's index in"
                  " equity-sorted exch):\n");
  for (int b = 0; b < VMDBG_RANK_BUCKETS; b++) {
    uint64_t c = atomic_load_explicit(&g_vmodel_exch_rank_hist[b],
                                       memory_order_relaxed);
    if (c) fprintf(stderr, "  %srank %d: %llu\n",
                   b == VMDBG_RANK_BUCKETS-1 ? ">=" : "",
                   b, (unsigned long long)c);
  }
  // Mean candidates per call (helps decide top-N truncation).
  const uint64_t ncall = atomic_load_explicit(&g_vmodel_n_call_total,
                                                memory_order_relaxed);
  const uint64_t npl = atomic_load_explicit(&g_vmodel_n_play_total,
                                              memory_order_relaxed);
  const uint64_t nex = atomic_load_explicit(&g_vmodel_n_exch_total,
                                              memory_order_relaxed);
  if (ncall) {
    fprintf(stderr,
            "vmodel: mean candidates per call: play=%.1f exch=%.1f "
            "(over %llu calls)\n",
            (double)npl / (double)ncall, (double)nex / (double)ncall,
            (unsigned long long)ncall);
  }
  // Cache stats.
  const uint64_t ch = atomic_load_explicit(&g_vmodel_cache_hits,
                                            memory_order_relaxed);
  const uint64_t cm = atomic_load_explicit(&g_vmodel_cache_misses,
                                            memory_order_relaxed);
  if (ch + cm) {
    fprintf(stderr,
            "vmodel: cache: hits=%llu misses=%llu (%.1f%% hit rate)\n",
            (unsigned long long)ch, (unsigned long long)cm,
            100.0 * (double)ch / (double)(ch + cm));
  }
}

// V-model pick: score every move in the move-list with the trained model,
// return the highest-win% move. Strict greater-than scan preserves the
// movegen-sort tiebreak (equity desc). Returns NULL if vmodel is not
// active for this turn or if no move is scoreable.
static const Move *vmodel_pick_top_move(AutoplayWorker *autoplay_worker,
                                        GameRunner *game_runner) {
  AutoplaySharedData *shared = game_runner->shared_data;
  if (!shared->vmodel_any_loaded) return NULL;
  // turn_number is 0-indexed; convert to 1-indexed game turn.
  const int game_turn = game_runner->turn_number + 1;
  if (game_turn < 1 || game_turn > 6) return NULL;
  const VModel *model = shared->vmodels[game_turn];
  const VModelHier *hmod = g_vmh_use ? g_vmh_turn[game_turn] : NULL;
  if (!model && !hmod) return NULL;
  Game *game = game_runner->game;
  // V model assumes bag=93 / board empty / both scores 0 (its training
  // distribution). Skip if the game state doesn't match those
  // assumptions — falls through to HastyBot. In EB cycle target=T runs,
  // turns 1..T-1 are forced pass/exchange so board stays empty; once
  // T's recorded move plays tiles, post-T turns no longer satisfy this.
  if (board_get_tiles_played(game_get_board(game)) != 0) return NULL;
  atomic_fetch_add_explicit(&g_vmodel_invocations, 1, memory_order_relaxed);
  {
    Rack *_pr = player_get_rack(game_get_player(game,
                  game_get_player_on_turn_index(game)));
    uint8_t _ri[16];
    int _rl = vmodel_extract_rack_indices(_pr, _ri, 16);
    int _rp = vmodel_indices_to_pts(_ri, _rl);
    if (_rp < 0) _rp = 0;
    if (_rp >= VMDBG_PTS_BUCKETS) _rp = VMDBG_PTS_BUCKETS - 1;
    atomic_fetch_add_explicit(&g_vmodel_rack_pts_hist[_rp], 1,
                              memory_order_relaxed);
  }

  const int player_on_turn_index = game_get_player_on_turn_index(game);
  // Per-player move_lists are sized to num_plays (often 1), so
  // MOVE_RECORD_ALL into them would prune to top-1. eb_move_list is
  // pre-allocated large for exactly this kind of full-enumeration.
  MoveList *ml = autoplay_worker->eb_move_list
                     ? autoplay_worker->eb_move_list
                     : autoplay_worker->move_lists[player_on_turn_index];
  const MoveGenArgs gen_args = {
      .game = game,
      .move_list = ml,
      .move_record_type = MOVE_RECORD_ALL,
      .move_sort_type = MOVE_SORT_EQUITY,
      .override_kwg = NULL,
      .eq_margin_movegen = 0,
      .target_equity = EQUITY_MAX_VALUE,
      .tiles_played_bv = NULL,
      .initial_tiles_bv = 0};
  generate_moves(&gen_args);
  move_list_sort_moves(ml);
  const int n_moves = move_list_get_count(ml);
  if (n_moves == 0) return NULL;

  Rack *player_rack =
      player_get_rack(game_get_player(game, player_on_turn_index));
  uint8_t rack_idx[16];
  int rack_len = vmodel_extract_rack_indices(player_rack, rack_idx, 16);

  // Pre-action diff (this player's score advantage before the move).
  const Player *me  = game_get_player(game, player_on_turn_index);
  const Player *opp = game_get_player(game, 1 - player_on_turn_index);
  const int pre_diff =
      equity_to_int(player_get_score(me)) - equity_to_int(player_get_score(opp));

  if (hmod) {
    // empty board: the unseen pool is the full bag minus the rack, as the bag-93
    // training rows were built (hier_model.row_unseen)
    static const uint8_t full_bag[VMH_NT] = {2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2,
                                             6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1};
    int unseen93[VMH_NT];
    for (int t = 0; t < VMH_NT; t++) unseen93[t] = full_bag[t];
    for (int k = 0; k < rack_len; k++) unseen93[rack_idx[k]]--;
    if (!tl_vmh_tc) tl_vmh_tc = vmh_turn_cache_create();
    vmh_turn_begin(tl_vmh_tc, hmod, rack_idx, rack_len, unseen93, vmh_static_cb,
                   (void *)shared->vmodel_static_leaves);
  }

  Move *best_move = NULL;
  float best_win  = -1.0f;
  int   best_idx  = -1;  // equity-sorted index of best_move (for rank stats)
  int   n_play = 0, n_exch = 0;
  int   play_idx_in_kind = 0, exch_idx_in_kind = 0;
  int   best_kind_idx = -1;  // index within own kind (play or exch)

  // Per-call dedup cache: (kind, canonical-leave, diff) → prediction.
  // Movegen produces many duplicate (leave, diff) signatures (especially
  // for plays — a bingo word has many positional variants all with
  // leave="" and same score). Hash-table dedup collapses these to one
  // inference per unique signature.
  VmCacheEntry cache[VMCACHE_SLOTS];
  memset(cache, 0, sizeof(cache));
  uint64_t local_hits = 0, local_misses = 0;

  Rack leave_rack;
  rack_set_dist_size(&leave_rack, rack_get_dist_size(player_rack));

  for (int i = 0; i < n_moves; i++) {
    Move *m = move_list_get_move(ml, i);
    int kind;
    switch (move_get_type(m)) {
      case GAME_EVENT_PASS:                kind = 0; break;
      case GAME_EVENT_EXCHANGE:            kind = 1; break;
      case GAME_EVENT_TILE_PLACEMENT_MOVE: kind = 2; break;
      default: continue;
    }
    int kind_idx = -1;
    if (kind == 1) { kind_idx = exch_idx_in_kind++; n_exch++; }
    else if (kind == 2) { kind_idx = play_idx_in_kind++; n_play++; }
    rack_reset(&leave_rack);
    get_leave_for_move(m, game, &leave_rack);
    uint8_t leave_idx[16];
    int leave_len = vmodel_extract_rack_indices(&leave_rack, leave_idx, 16);
    int diff = pre_diff;
    if (kind == 2) {
      diff += equity_to_int(move_get_score(m));
    }
    // Cache lookup keyed on canonical leave + kind + diff.
    uint8_t cleave[STATIC_LEAVES_MAX_LEN] = {0};
    int cleave_len = leave_len < STATIC_LEAVES_MAX_LEN ? leave_len
                                                       : STATIC_LEAVES_MAX_LEN;
    static_leaves_canonicalize(leave_idx, cleave_len, cleave);
    float p = hmod ? (float)vmh_turn_predict(tl_vmh_tc, leave_idx, leave_len, kind, diff)
                   : vmcache_get(cache, (uint8_t)kind, cleave, cleave_len, diff);
    if (!hmod && p < -1.5f) {
      // miss
      p = vmodel_predict(
          model,
          rack_idx, rack_len,
          leave_idx, leave_len,
          kind, diff, game_turn,
          NULL,  // opener (bag==93): derive unseen from own rack
          shared->vmodel_static_leaves);
      vmcache_put(cache, (uint8_t)kind, cleave, cleave_len, diff, p);
      local_misses++;
    } else {
      local_hits++;
    }
    if (p < 0.0f) continue;  // unscored (stratum/bucket missing)
    // Round to 4 decimal places (0.01%) before tie-breaking: model SE on
    // any single prediction is ~0.005, so numerical jitter finer than
    // 1e-4 isn't real signal. Ties at this granularity fall back to
    // movegen's equity-desc sort order (= HastyBot static equity).
    const float p_round = roundf(p * 10000.0f) / 10000.0f;
    if (p_round > best_win) {  // strict > preserves equity-sorted tie order
      best_win  = p_round;
      best_move = m;
      best_idx  = i;
      best_kind_idx = kind_idx;
    }
  }
  // Movegen does NOT include a pass move alongside plays/exchanges. The V
  // model needs to consider passing too, so score pass explicitly and
  // override `best_move` if its win% beats the best play/exchange.
  {
    uint8_t pass_cleave[STATIC_LEAVES_MAX_LEN] = {0};
    int pass_clen = rack_len < STATIC_LEAVES_MAX_LEN ? rack_len
                                                      : STATIC_LEAVES_MAX_LEN;
    static_leaves_canonicalize(rack_idx, pass_clen, pass_cleave);
    float p_pass;
    if (hmod) {
      int pd = pre_diff;
      if (hmod->pass_sixpass) {
        uint8_t rc[VMH_NT] = {0};
        int u93[VMH_NT];
        static const uint8_t fb[VMH_NT] = {2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2,
                                           6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1};
        for (int k = 0; k < rack_len; k++) rc[rack_idx[k]]++;
        for (int t = 0; t < VMH_NT; t++) u93[t] = fb[t] - rc[t];
        pd = vmodel_hier_sixpass_diff(rc, u93, pre_diff);
      }
      p_pass = (float)vmh_turn_predict(tl_vmh_tc, rack_idx, rack_len, 0, pd);
    } else {
      p_pass = vmcache_get(cache, 0, pass_cleave, pass_clen, pre_diff);
    }
    if (!hmod && p_pass < -1.5f) {
      p_pass = vmodel_predict(
          model, rack_idx, rack_len,
          rack_idx, rack_len,  // pass: leave == rack
          0, pre_diff, game_turn,
          NULL,  // opener (bag==93)
          shared->vmodel_static_leaves);
      vmcache_put(cache, 0, pass_cleave, pass_clen, pre_diff, p_pass);
      local_misses++;
    } else {
      local_hits++;
    }
    if (p_pass >= 0.0f) {
      const float pp_round = roundf(p_pass * 10000.0f) / 10000.0f;
      // Strict > so that if pass ties a play, the equity-sorted play wins
      // (matches the per-move tiebreak convention).
      if (pp_round > best_win) {
        Move *spare = move_list_get_spare_move(ml);
        move_set_as_pass(spare);
        best_win = pp_round;
        best_move = spare;
        best_kind_idx = 0;  // pass is rank 0 in its own (degenerate) kind
      }
    }
  }
  // Roll up cache stats once per call (cheaper than per-move atomics).
  atomic_fetch_add_explicit(&g_vmodel_cache_hits, local_hits,
                            memory_order_relaxed);
  atomic_fetch_add_explicit(&g_vmodel_cache_misses, local_misses,
                            memory_order_relaxed);
  atomic_fetch_add_explicit(&g_vmodel_n_play_total, (uint64_t)n_play,
                            memory_order_relaxed);
  atomic_fetch_add_explicit(&g_vmodel_n_exch_total, (uint64_t)n_exch,
                            memory_order_relaxed);
  atomic_fetch_add_explicit(&g_vmodel_n_call_total, 1, memory_order_relaxed);
  (void)best_idx;  // available for future use
  if (best_move) {
    atomic_fetch_add_explicit(&g_vmodel_total_calls, 1, memory_order_relaxed);
    // Disagreement = picked move is not the top-equity (movegen-sorted index 0).
    Move *top_eq = move_list_get_move(ml, 0);
    if (best_move != top_eq) {
      atomic_fetch_add_explicit(&g_vmodel_disagreements, 1,
                                memory_order_relaxed);
    }
    // Re-derive the best move's leave for histogram bucketing.
    rack_reset(&leave_rack);
    get_leave_for_move(best_move, game, &leave_rack);
    uint8_t bm_leave_idx[16];
    int bm_leave_len = vmodel_extract_rack_indices(&leave_rack, bm_leave_idx, 16);
    // MAGPIE_VMODEL_TURN_PICK_LOG=1: one line per pick (check against the Python
    // book: picktest_turn_compare.py)
    static int turn_pick_log = -1;
    if (turn_pick_log < 0) turn_pick_log = getenv("MAGPIE_VMODEL_TURN_PICK_LOG") ? 1 : 0;
    if (turn_pick_log) {
      char rs[16], ls[16];
      int n = 0;
      for (int k = 0; k < rack_len && n < 15; k++)
        rs[n++] = rack_idx[k] ? (char)('A' + rack_idx[k] - 1) : '?';
      rs[n] = '\0';
      n = 0;
      for (int k = 0; k < bm_leave_len && n < 15; k++)
        ls[n++] = bm_leave_idx[k] ? (char)('A' + bm_leave_idx[k] - 1) : '?';
      ls[n] = '\0';
      const int bk = move_get_type(best_move) == GAME_EVENT_PASS       ? 0
                     : move_get_type(best_move) == GAME_EVENT_EXCHANGE ? 1 : 2;
      printf("[turnpick] T%d %s rack %s -> %d:%d:%s %.4f\n", game_turn,
             hmod ? "vmh" : "vmt", rs, bk,
             bk == 2 ? equity_to_int(move_get_score(best_move)) : 0, ls, best_win);
      fflush(stdout);
    }
    int leave_pts = vmodel_indices_to_pts(bm_leave_idx, bm_leave_len);
    if (leave_pts < 0) leave_pts = 0;
    if (leave_pts >= VMDBG_PTS_BUCKETS) leave_pts = VMDBG_PTS_BUCKETS - 1;
    // Record the picked move's rank within its kind (equity-sorted).
    if (best_kind_idx >= 0) {
      int rb = best_kind_idx;
      if (rb >= VMDBG_RANK_BUCKETS) rb = VMDBG_RANK_BUCKETS - 1;
      if (move_get_type(best_move) == GAME_EVENT_EXCHANGE) {
        atomic_fetch_add_explicit(&g_vmodel_exch_rank_hist[rb], 1,
                                  memory_order_relaxed);
      } else if (move_get_type(best_move) == GAME_EVENT_TILE_PLACEMENT_MOVE) {
        atomic_fetch_add_explicit(&g_vmodel_play_rank_hist[rb], 1,
                                  memory_order_relaxed);
      }
    }
    switch (move_get_type(best_move)) {
      case GAME_EVENT_PASS:
        atomic_fetch_add_explicit(&g_vmodel_pick_pass, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_vmodel_pts_hist_pass[leave_pts], 1,
                                  memory_order_relaxed);
        break;
      case GAME_EVENT_EXCHANGE: {
        atomic_fetch_add_explicit(&g_vmodel_pick_exch, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_vmodel_pts_hist_exch[leave_pts], 1,
                                  memory_order_relaxed);
        int n_exch = rack_len - bm_leave_len;
        if (n_exch >= 1 && n_exch <= 7) {
          atomic_fetch_add_explicit(&g_vmodel_exch_n_hist[n_exch], 1,
                                    memory_order_relaxed);
        }
        break;
      }
      case GAME_EVENT_TILE_PLACEMENT_MOVE:
        atomic_fetch_add_explicit(&g_vmodel_pick_play, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_vmodel_pts_hist_play[leave_pts], 1,
                                  memory_order_relaxed);
        break;
      default: break;
    }
    switch (move_get_type(top_eq)) {
      case GAME_EVENT_PASS:
        atomic_fetch_add_explicit(&g_vmodel_top_pass, 1, memory_order_relaxed); break;
      case GAME_EVENT_EXCHANGE:
        atomic_fetch_add_explicit(&g_vmodel_top_exch, 1, memory_order_relaxed); break;
      case GAME_EVENT_TILE_PLACEMENT_MOVE:
        atomic_fetch_add_explicit(&g_vmodel_top_play, 1, memory_order_relaxed); break;
      default: break;
    }
  } else {
    atomic_fetch_add_explicit(&g_vmodel_no_pick, 1, memory_order_relaxed);
  }
  return best_move;
}

// MAGPIE_VMODEL_TURN_MEMO=1 (2026-11-29): memo of vmodel_pick_top_move's choice per
// (game turn, rack). On an empty board the pick is a pure function of the turn and
// the mover's rack -- unseen = full bag minus the rack, score diff 0 (only passes and
// exchanges happened), no randomness, ties broken by the equity sort -- so the first
// result is stored and every later call with the same (turn, rack) copies it instead
// of running movegen + scoring. In natural EB runs ~92% of games end on the T1 pick,
// so this removes most of the sampling cost. Results are identical by construction;
// the same-seed A/B (rows and final.csv) is the check. Lock-free open addressing:
// the key is CAS-claimed, the move written, then `ready` released; a reader that
// finds the key but not ready just computes (a miss). Inserts stop at half full.
#define TM_SLOTS_LOG2 24
#define TM_SLOTS (1u << TM_SLOTS_LOG2)
typedef struct {
  _Atomic uint64_t key;
  _Atomic int ready;
  Move move;
} TurnMemoSlot;
static TurnMemoSlot *g_tm = NULL;
static int g_tm_on = 0;
static pthread_once_t g_tm_once = PTHREAD_ONCE_INIT;
static _Atomic uint64_t g_tm_hits = 0, g_tm_misses = 0, g_tm_inserts = 0,
                        g_tm_refused = 0;
static void turn_memo_init(void) {
  const char *e = getenv("MAGPIE_VMODEL_TURN_MEMO");
  if (!(e && e[0] == '1')) return;
  g_tm = calloc(TM_SLOTS, sizeof(TurnMemoSlot));
  if (!g_tm) log_fatal("MAGPIE_VMODEL_TURN_MEMO: cannot allocate the memo table");
  g_tm_on = 1;
  fprintf(stderr, "vmodel turn memo: on (%u slots)\n", TM_SLOTS);
}
static inline uint64_t tm_hash(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
static const Move *vmodel_turn_memo_pick(AutoplayWorker *autoplay_worker,
                                         GameRunner *game_runner) {
  pthread_once(&g_tm_once, turn_memo_init);
  const int game_turn = game_runner->turn_number + 1;
  Game *game = game_runner->game;
  if (!g_tm_on || !game_runner->shared_data->vmodel_any_loaded || game_turn < 1 ||
      game_turn > 6 || board_get_tiles_played(game_get_board(game)) != 0)
    return vmodel_pick_top_move(autoplay_worker, game_runner);
  const int on = game_get_player_on_turn_index(game);
  uint8_t ri[16];
  const int rl = vmodel_extract_rack_indices(
      player_get_rack(game_get_player(game, on)), ri, 16);
  if (rl < 1 || rl > RACK_SIZE) return vmodel_pick_top_move(autoplay_worker, game_runner);
  uint64_t key = (uint64_t)game_turn << 40;
  for (int k = 0; k < rl; k++) key |= (uint64_t)(ri[k] + 1) << (5 * k);
  const uint64_t mask = TM_SLOTS - 1;
  uint64_t h = tm_hash(key) & mask;
  for (uint64_t probe = 0; probe < TM_SLOTS; probe++, h = (h + 1) & mask) {
    const uint64_t k = atomic_load_explicit(&g_tm[h].key, memory_order_acquire);
    if (k == 0) break;
    if (k != key) continue;
    if (!atomic_load_explicit(&g_tm[h].ready, memory_order_acquire)) break;
    atomic_fetch_add_explicit(&g_tm_hits, 1, memory_order_relaxed);
    MoveList *ml = autoplay_worker->eb_move_list ? autoplay_worker->eb_move_list
                                                 : autoplay_worker->move_lists[on];
    Move *spare = move_list_get_spare_move(ml);
    move_copy(spare, &g_tm[h].move);
    return spare;
  }
  atomic_fetch_add_explicit(&g_tm_misses, 1, memory_order_relaxed);
  const Move *m = vmodel_pick_top_move(autoplay_worker, game_runner);
  if (!m) return m;
  if (atomic_load_explicit(&g_tm_inserts, memory_order_relaxed) >= TM_SLOTS / 2) {
    atomic_fetch_add_explicit(&g_tm_refused, 1, memory_order_relaxed);
    return m;
  }
  h = tm_hash(key) & mask;
  for (uint64_t probe = 0; probe < TM_SLOTS; probe++, h = (h + 1) & mask) {
    uint64_t k = atomic_load_explicit(&g_tm[h].key, memory_order_acquire);
    if (k == key) break;  // another thread has it (or is writing it)
    if (k == 0) {
      uint64_t zero = 0;
      if (atomic_compare_exchange_strong(&g_tm[h].key, &zero, key)) {
        move_copy(&g_tm[h].move, m);
        atomic_store_explicit(&g_tm[h].ready, 1, memory_order_release);
        atomic_fetch_add_explicit(&g_tm_inserts, 1, memory_order_relaxed);
        break;
      }
      if (zero == key) break;  // lost the race to the same key
    }
  }
  return m;
}

// Endgame chain pick: at a PRE-endgame rollout state (bag not yet empty), score
// every legal move with the V-model for the CURRENT unseen bag and return the
// win%-argmax — replacing HastyBot's equity pick. Unlike vmodel_pick_top_move
// this works on a NON-empty board: it selects the model by unseen count (==
// physical bag + RACK_SIZE, the force-table convention) and feeds the true
// unseen vector (physical bag + opponent rack). Returns NULL if no model is
// loaded for this unseen count (caller keeps HastyBot). Pass is not scored
// (matches get_top_equity_move's movegen candidate set); a refinement.
// Defined further down (near the position-pool code); needed here for the
// standoff guard.
static int pp_sixpass_diff(const Game *game, int mover, int pre_diff);

// Record the shape of a pre-endgame pick. from_model: 1 = V-model argmax,
// 0 = HastyBot equity. English ld letter indices: blank 0, A 1 .. S 19 .. Z 26.
static void pp_record_pick(Game *game, const Move *m, int from_model) {
  if (m == NULL) return;
  const Bag *b = game_get_bag(game);
  if (bag_get_letters(b) <= 0) return;  // endgame tail is solved, not chosen
  const int idx = from_model ? 1 : 0;
  int tp = move_get_tiles_played(m);
  if (tp < 0) tp = 0;
  if (tp > 7) tp = 7;
  atomic_fetch_add_explicit(&g_pp_pick_tiles[idx][tp], 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&g_pp_pick_total[idx], 1, memory_order_relaxed);
  int mt;
  switch (move_get_type(m)) {
    case GAME_EVENT_PASS:                mt = 0; break;
    case GAME_EVENT_EXCHANGE:            mt = 1; break;
    case GAME_EVENT_TILE_PLACEMENT_MOVE: mt = 2; break;
    default:                             mt = 3; break;
  }
  atomic_fetch_add_explicit(&g_pp_pick_type[idx][mt], 1, memory_order_relaxed);
  const int on = game_get_player_on_turn_index(game);
  Rack *pr = player_get_rack(game_get_player(game, on));
  Rack leave;
  rack_set_dist_size(&leave, rack_get_dist_size(pr));
  rack_reset(&leave);
  get_leave_for_move(m, game, &leave);
  if (rack_get_letter(&leave, 0) > 0)
    atomic_fetch_add_explicit(&g_pp_pick_blank[idx], 1, memory_order_relaxed);
  if (rack_get_letter(&leave, 19) > 0)
    atomic_fetch_add_explicit(&g_pp_pick_s[idx], 1, memory_order_relaxed);
}

static const Move *vmodel_endgame_pick_move(Game *game,
                                            VModel *const *vmodels_by_bag,
                                            const StaticLeaves *sl,
                                            int worker_index, MoveList *ml) {
  const Bag *bag = game_get_bag(game);
  const int bag_key = bag_get_letters(bag) + (RACK_SIZE);
  if (bag_key < 0 || bag_key >= VMODEL_MAX_BAG) return NULL;
  const VModel *model = vmodels_by_bag[bag_key];
  // A hierarchical model for this bag takes precedence over the bucketed one.
  const VModelHier *hmod = g_vmh_use ? g_vmh_by_bag[bag_key] : NULL;
  if (!model && !hmod) {
    atomic_fetch_add_explicit(&g_vmodel_eg_null_nomodel, 1, memory_order_relaxed);
    if (bag_key < VM_NOMODEL_HIST)
      atomic_fetch_add_explicit(&g_vmodel_eg_nomodel_hist[bag_key], 1,
                                memory_order_relaxed);
    return NULL;
  }
  atomic_fetch_add_explicit(&g_vmodel_eg_called, 1, memory_order_relaxed);

  // Lazy one-time read of the play-only playout flag (benign race: every thread
  // resolves the same env value). When set, this pick skips passes below.
  int no_pass = atomic_load_explicit(&g_vmodel_playout_no_pass,
                                     memory_order_relaxed);
  if (no_pass < 0) {
    const char *e = getenv("MAGPIE_VMODEL_PLAYOUT_NO_PASS");
    no_pass = (e && e[0] && e[0] != '0') ? 1 : 0;
    atomic_store_explicit(&g_vmodel_playout_no_pass, no_pass,
                          memory_order_relaxed);
  }

  const int on = game_get_player_on_turn_index(game);
  Rack *player_rack = player_get_rack(game_get_player(game, on));
  // Unseen (on-turn perspective) = physical bag + opponent rack.
  int unseen[27] = {0};
  int ds = rack_get_dist_size(player_rack);
  if (ds > 27) ds = 27;
  for (int t = 0; t < ds; t++) unseen[t] += bag_get_letter(bag, t);
  rack_increment_unseen_count(player_get_rack(game_get_player(game, 1 - on)),
                              unseen);

  const MoveGenArgs gen_args = {
      .game = game, .move_list = ml, .move_record_type = MOVE_RECORD_ALL,
      .move_sort_type = MOVE_SORT_EQUITY, .override_kwg = NULL,
      .eq_margin_movegen = 0,
      .target_equity = EQUITY_MAX_VALUE,
      .tiles_played_bv = NULL, .initial_tiles_bv = 0};
  generate_moves(&gen_args);
  // The sort only fixes which of several equal-win% moves is picked: the first
  // in equity order. compare_moves is a TOTAL order on move content (equity,
  // score, type, row, col, dir, tiles), so the same move can be found in one
  // pass -- keep the best win%, and on a tie the move compare_moves ranks first
  // -- without sorting thousands of moves every playout turn.
  // That path is the default (bag 40: 0 of 6.65M picks differ, 70.0s -> 62.2s);
  // MAGPIE_VMODEL_PICK_NOSORT=0 restores the sort. Verify mode checks the
  // single-pass pick against the sorted one.
  static _Thread_local int pick_nosort = -1;
  if (pick_nosort < 0) {
    const char *e = getenv("MAGPIE_VMODEL_PICK_NOSORT");
    pick_nosort = (e && e[0] == '0') ? 0 : 1;
  }
  if (!pick_nosort) move_list_sort_moves(ml);
  const int n_moves = move_list_get_count(ml);
  if (n_moves == 0) {
    atomic_fetch_add_explicit(&g_vmodel_eg_null_nomoves, 1, memory_order_relaxed);
    return NULL;
  }
  // A full list means movegen produced at least as many moves as the list can
  // hold, so the min-heap DROPPED the lowest-equity ones -- exactly the moves a
  // win%-argmax might have wanted. Count it and say so; never truncate quietly.
  if (n_moves >= move_list_get_capacity(ml)) {
    atomic_fetch_add_explicit(&g_vmodel_eg_list_full, 1, memory_order_relaxed);
    static int warned_full = 0;
    if (warned_full++ < 4) {
      fprintf(stderr, "vmodel: MOVE LIST SATURATED (%d moves, capacity %d) -- "
              "low-equity moves were dropped before ranking. Raise "
              "MAGPIE_VMODEL_MOVE_CAP.\n", n_moves, move_list_get_capacity(ml));
    }
  }

  uint8_t rack_idx[16];
  int rack_len = vmodel_extract_rack_indices(player_rack, rack_idx, 16);
  const int pre_diff =
      equity_to_int(player_get_score(game_get_player(game, on))) -
      equity_to_int(player_get_score(game_get_player(game, 1 - on)));

  Move *best_move = NULL;
  float best_win = -1.0f;
  float best_nonpass = -1.0f;  // best win% among NON-pass moves
  Rack leave_rack;
  rack_set_dist_size(&leave_rack, rack_get_dist_size(player_rack));

  // Per-turn prediction cache (vmodel_features.h). MAGPIE_VMODEL_TURN_CACHE=0
  // disables it for A/B; MAGPIE_VMODEL_CACHE_VERIFY=1 runs the reference
  // vmodel_predict alongside and counts every disagreement -- per move, per
  // rounded win%, and per chosen move.
  static _Thread_local int tc_on = -1, tc_verify = -1;
  if (tc_on < 0) {
    const char *e = getenv("MAGPIE_VMODEL_TURN_CACHE");
    tc_on = (e && e[0] == '0') ? 0 : 1;
    const char *v = getenv("MAGPIE_VMODEL_CACHE_VERIFY");
    tc_verify = (v && v[0] == '1') ? 1 : 0;
  }
  VModelTurnCache *tc = (tc_on && !hmod) ? vmodel_turn_cache_get() : NULL;
  if (tc) vmodel_turn_cache_begin(tc, model, rack_idx, rack_len, unseen, sl);
  if (hmod) {
    if (!tl_vmh_tc) tl_vmh_tc = vmh_turn_cache_create();
    vmh_turn_begin(tl_vmh_tc, hmod, rack_idx, rack_len, unseen, vmh_static_cb,
                   (void *)sl);
  }
  Move *ref_best = NULL;
  float ref_best_win = -1.0f;
  uint64_t v_pdiff = 0, v_round = 0;

  // Counted locally and published once per call. These were atomic increments
  // on a single shared counter, once per scored move from all 256 threads --
  // billions per rung, each bouncing the cache line between cores and sockets.
  uint64_t n_scored = 0, n_unscored = 0;
  // EXCHANGE STANDOFF GUARD (2026-10-30): an exchange is a scoreless turn too, but
  // only passes were guarded. In decided self-play games the side that loses the
  // six-pass tally, barred from passing at 4 scoreless turns, exchanged instead and
  // the leader passed the game out (274 of 2,000 test games ended on scoreless
  // turns). Same rule as the pass below: an exchange that makes the count 5 or 6
  // is only allowed if we win the six-pass ending (tally on the current rack).
  bool exch_allowed = true;
  {
    const int zeros = game_get_consecutive_scoreless_turns(game);
    const int maxz = game_get_max_scoreless_turns(game);
    if (zeros + 1 >= maxz - 1 && pp_sixpass_diff(game, on, pre_diff) <= 0) {
      exch_allowed = false;
      atomic_fetch_add_explicit(&g_exch_guard_blocked, 1, memory_order_relaxed);
    }
  }
  // strategy 2: every scored candidate (for the tie rule) and whether a bingo is legal
  typedef struct { Move *m; float p; int8_t kind; uint8_t llen; uint8_t leave[8]; int diff; }
      S2Cand;
  static _Thread_local S2Cand *s2c = NULL;
  static _Thread_local int s2c_cap = 0;
  int s2_n = 0;
  bool s2_bingo = false;
  for (int i = 0; i < n_moves; i++) {
    Move *m = move_list_get_move(ml, i);
    int kind;
    switch (move_get_type(m)) {
      case GAME_EVENT_PASS:                kind = 0; break;
      case GAME_EVENT_EXCHANGE:            kind = 1; break;
      case GAME_EVENT_TILE_PLACEMENT_MOVE: kind = 2; break;
      default: continue;
    }
    if (kind == 1 && !exch_allowed) continue;
    // Passing is considered ONLY in the guarded pass block below. movegen DOES
    // emit a pass here (MAGPIE_VMODEL_PICK_TEST, 2026-10-20: a bag-8 position at
    // 5 scoreless turns, 100 behind, picked this unguarded pass -- passing into a
    // lost six-pass ending), so scoring it here bypassed the standoff guard.
    if (kind == 0) continue;
    // Leave = rack minus the tiles the move takes from it (get_leave_for_move's
    // rules: 0 is played-through in a placement, a thrown blank in an exchange),
    // walked off the sorted rack indices so it comes out sorted exactly as the
    // Rack-based path produced it -- without copying, resetting and re-scanning
    // a whole Rack for every move.
    uint8_t played[32] = {0};
    const int ntl = move_get_tiles_length(m);
    for (int k = 0; k < ntl; k++) {
      MachineLetter L = move_get_tile(m, k);
      if (kind != 1 && L == PLAYED_THROUGH_MARKER) continue;
      if (get_is_blanked(L)) L = BLANK_MACHINE_LETTER;
      played[L & 31]++;
    }
    uint8_t leave_idx[16];
    int leave_len = 0;
    for (int k = 0; k < rack_len; k++) {
      const uint8_t t = rack_idx[k];
      if (played[t & 31]) played[t & 31]--;
      else leave_idx[leave_len++] = t;
    }
    if (kind == 2 && rack_len == RACK_SIZE && leave_len == 0) s2_bingo = true;
    if (tc_verify) {
      rack_reset(&leave_rack);
      get_leave_for_move(m, game, &leave_rack);
      uint8_t ref_idx[16];
      int ref_len = vmodel_extract_rack_indices(&leave_rack, ref_idx, 16);
      if (ref_len != leave_len || memcmp(ref_idx, leave_idx, (size_t)leave_len) != 0)
        atomic_fetch_add_explicit(&g_vmtc_v_leave, 1, memory_order_relaxed);
    }
    int diff = pre_diff;
    if (kind == 2) diff += equity_to_int(move_get_score(m));
    float p = hmod ? (float)vmh_turn_predict(tl_vmh_tc, leave_idx, leave_len, kind, diff)
              : tc ? vmodel_turn_cache_predict(tc, leave_idx, leave_len, kind, diff)
                   : vmodel_predict(model, rack_idx, rack_len, leave_idx, leave_len,
                                    kind, diff, model->turn, unseen, sl);
    if (tc && tc_verify) {
      const float pr = vmodel_predict(model, rack_idx, rack_len, leave_idx,
                                      leave_len, kind, diff, model->turn,
                                      unseen, sl);
      if (fabsf(p - pr) > 1e-6f) v_pdiff++;
      if (pr >= 0.0f) {
        const float prr = roundf(pr * 10000.0f) / 10000.0f;
        if (p < 0.0f || prr != roundf(p * 10000.0f) / 10000.0f) v_round++;
        if (prr > ref_best_win) { ref_best_win = prr; ref_best = m; }
      }
    }
    n_scored++;
    if (p < 0.0f) {  // unscored (stratum/bucket missing)
      n_unscored++;
      continue;
    }
    const float p_round = roundf(p * 10000.0f) / 10000.0f;
    if (g_s2_on) {
      if (s2_n >= s2c_cap) {
        s2c_cap = s2c_cap ? 2 * s2c_cap : 1024;
        s2c = realloc_or_die(s2c, sizeof(*s2c) * (size_t)s2c_cap);
      }
      S2Cand *c = &s2c[s2_n++];
      c->m = m; c->p = p_round; c->kind = (int8_t)kind; c->diff = diff;
      c->llen = (uint8_t)(leave_len < 8 ? leave_len : 7);
      memcpy(c->leave, leave_idx, c->llen);
    }
    // Sorted list: strict > keeps the equity-first tie order. Unsorted: break
    // the tie explicitly with the same comparator the sort uses.
    if (p_round > best_win ||
        (pick_nosort && p_round == best_win && best_move &&
         compare_moves(m, best_move, false))) {
      best_win = p_round;
      best_move = m;
    }
    if (kind != 0 && p_round > best_nonpass) best_nonpass = p_round;
  }
  atomic_fetch_add_explicit(&g_vmodel_eg_mv_total, n_scored, memory_order_relaxed);
  if (hmod) atomic_fetch_add_explicit(&g_vmh_scored, n_scored, memory_order_relaxed);
  if (n_unscored)
    atomic_fetch_add_explicit(&g_vmodel_eg_mv_unscored, n_unscored,
                              memory_order_relaxed);
  if (tc && tc_verify) {
    atomic_fetch_add_explicit(&g_vmtc_v_moves, n_scored, memory_order_relaxed);
    if (v_pdiff) atomic_fetch_add_explicit(&g_vmtc_v_pdiff, v_pdiff, memory_order_relaxed);
    if (v_round) atomic_fetch_add_explicit(&g_vmtc_v_round, v_round, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_vmtc_v_picks, 1, memory_order_relaxed);
    if (ref_best != best_move)
      atomic_fetch_add_explicit(&g_vmtc_v_pick, 1, memory_order_relaxed);
  }
  // No-sort check, independent of the single-pass tie-break above: sort a copy
  // of the move pointers with qsort on the same comparator, take the FIRST
  // best-win% move the original way, and compare. The move list is untouched.
  if (tc_verify && pick_nosort && n_moves > 0 && !hmod) {
    static _Thread_local Move **vs = NULL;
    static _Thread_local int vs_cap = 0;
    if (n_moves > vs_cap) {
      vs = realloc_or_die(vs, sizeof(*vs) * (size_t)n_moves);
      vs_cap = n_moves;
    }
    for (int i = 0; i < n_moves; i++) vs[i] = move_list_get_move(ml, i);
    qsort(vs, (size_t)n_moves, sizeof(*vs), vmodel_cmp_moves_desc);
    Move *sref = NULL;
    float sref_win = -1.0f;
    for (int i = 0; i < n_moves; i++) {
      Move *m = vs[i];
      int kind;
      switch (move_get_type(m)) {
        case GAME_EVENT_PASS:                kind = 0; break;
        case GAME_EVENT_EXCHANGE:            kind = 1; break;
        case GAME_EVENT_TILE_PLACEMENT_MOVE: kind = 2; break;
        default: continue;
      }
      if (kind == 0 && no_pass) continue;
      if (kind == 1 && !exch_allowed) continue;
      rack_reset(&leave_rack);
      get_leave_for_move(m, game, &leave_rack);
      uint8_t leave_idx[16];
      int leave_len = vmodel_extract_rack_indices(&leave_rack, leave_idx, 16);
      int diff = pre_diff;
      if (kind == 2) diff += equity_to_int(move_get_score(m));
      float p = tc ? vmodel_turn_cache_predict(tc, leave_idx, leave_len, kind, diff)
                   : vmodel_predict(model, rack_idx, rack_len, leave_idx,
                                    leave_len, kind, diff, model->turn, unseen, sl);
      if (p < 0.0f) continue;
      const float pr = roundf(p * 10000.0f) / 10000.0f;
      if (pr > sref_win) { sref_win = pr; sref = m; }
    }
    atomic_fetch_add_explicit(&g_vmtc_v_sortchecks, 1, memory_order_relaxed);
    if (sref != best_move)
      atomic_fetch_add_explicit(&g_vmtc_v_sortpick, 1, memory_order_relaxed);
  }
  if (best_move != NULL && move_get_type(best_move) == GAME_EVENT_PASS) {
    atomic_fetch_add_explicit(&g_pass_pick_n, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pass_p_sum, (uint64_t)(best_win * 1e6f),
                              memory_order_relaxed);
    if (best_nonpass < 0.0f) {
      atomic_fetch_add_explicit(&g_pass_no_alt, 1, memory_order_relaxed);
    } else {
      atomic_fetch_add_explicit(&g_pass_alt_sum, (uint64_t)(best_nonpass * 1e6f),
                                memory_order_relaxed);
      int gi = (int)((best_win - best_nonpass) * 10.0f);
      if (gi < 0) gi = 0;
      if (gi > 9) gi = 9;
      atomic_fetch_add_explicit(&g_pass_gap_hist[gi], 1, memory_order_relaxed);
    }
  }
  // Movegen does NOT emit a pass, so (unlike vmodel_pick_top_move, which adds
  // one explicitly) this picker could never choose to pass — the GAME_EVENT_PASS
  // case above was dead. That is a biased policy hole, not a neutral one:
  // passing is best exactly when the mover is AHEAD with an unplayable rack, so
  // never passing systematically costs the leading player. Measured on the
  // installed models, a pass beats every play in 8.77% of contested-ahead bag-8
  // positions (2.69% bag 9, 0.29% bag 10, 0.03% bag 11). Score the pass here
  // too, unless the caller asked for a play-only playout.
  // STANDOFF GUARD (hard rule, not model): the pass model's features are
  // (rack, unseen, tally) — it has NO idea how many consecutive scoreless turns
  // have already happened, so it scores a pass at zero-count 0 identically to
  // one at zero-count 5 that ENDS THE GAME. Those are different decisions, and
  // without this the bot passes into a loss.
  //
  // A six-pass ending is won iff sixpass_diff > 0, i.e.
  //   (my_score - my_rack_pts) > (opp_score - sum(7 lowest UNSEEN))
  // taking the opponent's rack as the lowest-value unseen tiles (worst case for
  // us, since it minimises their end-rack penalty).
  //
  // So: if a pass would put the count at 5 or 6, the game can be ended by the
  // opponent (or by us) on the next zero — only pass there if we win the
  // ending. Below that the model decides. Symmetric: both sides run this
  // picker, so whoever LOSES the tally breaks the standoff on what would be
  // their third pass.
  bool pass_allowed = !no_pass;
  // WINNING PASS-OUT (2026-10-20): if this pass is the LAST scoreless turn it
  // ends the game, and s6 > 0 means we win that ending even if the opponent
  // holds the cheapest possible rack -- a certain win, so score it 1.0 instead
  // of asking the pass model, which does not know the game is ending.
  bool pass_wins_outright = false;
  if (pass_allowed) {
    const int zeros = game_get_consecutive_scoreless_turns(game);
    const int maxz = game_get_max_scoreless_turns(game);
    if (zeros + 1 >= maxz - 1) {   // this pass reaches the end, or lets opp end it
      const int s6 = pp_sixpass_diff(game, on, pre_diff);
      if (s6 <= 0) pass_allowed = false;   // we would lose the six-pass ending
      else if (zeros + 1 >= maxz) pass_wins_outright = true;
    }
  }
  // strategy 2 pass filter (bags 10-91; not a certain winning pass-out)
  const bool s2_mine = g_s2_on && (g_s2_player < 0 || on == g_s2_player);
  if (pass_allowed && s2_mine && g_s2_filter_on && !pass_wins_outright &&
      bag_key >= g_s2_filter_min[on] && bag_key <= 91) {
    if (s2_n == 0) {
      atomic_fetch_add_explicit(&g_s2_pass_kept_only, 1, memory_order_relaxed);
    } else if (s2_bingo && !(bag_key <= g_s2_bingo_ahead_max_bag &&
                             pre_diff >= g_s2_bingo_ahead)) {
      pass_allowed = false;
      atomic_fetch_add_explicit(&g_s2_pass_no_bingo, 1, memory_order_relaxed);
    } else if (bag_key <= g_s2_close_max_bag && pre_diff >= g_s2_close_lo &&
               pre_diff < g_s2_close_hi) {
      pass_allowed = false;   // close game at a low bag (see g_s2_close_max_bag)
      atomic_fetch_add_explicit(&g_s2_pass_no_close, 1, memory_order_relaxed);
    } else {
      const S2RackEntry *re = rack_len == RACK_SIZE ? s2_rack_lookup(rack_idx, rack_len)
                                                    : NULL;
      if (!re) {
        pass_allowed = false;
        atomic_fetch_add_explicit(&g_s2_rack_missing, 1, memory_order_relaxed);
      } else if (re->v < g_s2_cut[re->t][bag_key]) {
        pass_allowed = false;
        atomic_fetch_add_explicit(&g_s2_pass_no_value, 1, memory_order_relaxed);
      }
    }
  }
  if (pass_allowed) {
    Move *spare = move_list_get_spare_move(ml);
    move_set_as_pass(spare);
    // A pass keeps the whole rack, so leave == rack, and the score diff is
    // unchanged (kind 0 scores nothing).
    float p;
    if (pass_wins_outright) {
      p = 1.0f;
    } else if (hmod) {
      // the pass rows were fit on sixpass_diff where the model says so
      int pd = pre_diff;
      if (hmod->pass_sixpass) {
        uint8_t rc[VMH_NT] = {0};
        for (int k = 0; k < rack_len; k++) rc[rack_idx[k]]++;
        pd = vmodel_hier_sixpass_diff(rc, unseen, pre_diff);
      }
      p = (float)vmh_turn_predict(tl_vmh_tc, rack_idx, rack_len, 0, pd);
    } else {
      p = vmodel_predict(model, rack_idx, rack_len, rack_idx, rack_len, 0, pre_diff,
                         model->turn, unseen, sl);
    }
    if (p >= 0.0f) {
      const float p_round = roundf(p * 10000.0f) / 10000.0f;
      if (g_s2_on) {   // the pass as a tie-rule candidate (diff = raw lead here)
        if (s2_n >= s2c_cap) {
          s2c_cap = s2c_cap ? 2 * s2c_cap : 1024;
          s2c = realloc_or_die(s2c, sizeof(*s2c) * (size_t)s2c_cap);
        }
        S2Cand *c = &s2c[s2_n++];
        c->m = spare; c->p = p_round; c->kind = 0; c->diff = pre_diff;
        c->llen = (uint8_t)(rack_len < 8 ? rack_len : 7);
        memcpy(c->leave, rack_idx, c->llen);
      }
      // Strict > so a tie keeps the play: in a decided position the spread head
      // decides, and its MAE (20-25 pts) exceeds the gaps it would adjudicate.
      // Except a winning pass-out: that win is CERTAIN, a play's 1.0 is a model
      // estimate, so the pass-out also wins ties.
      if (p_round > best_win || pass_wins_outright) {
        const float margin = p_round - best_win;   // best_win = best PLAY here
        best_win = p_round;
        best_move = spare;
        atomic_fetch_add_explicit(&g_vmodel_eg_pass_picked, 1,
                                  memory_order_relaxed);
        if (margin >= 0.05f)
          atomic_fetch_add_explicit(&g_vmodel_eg_pass_big, 1,
                                    memory_order_relaxed);
        if (p_round > 0.02f && p_round < 0.98f)
          atomic_fetch_add_explicit(&g_vmodel_eg_pass_live, 1,
                                    memory_order_relaxed);
      }
    }
  }
  // strategy 2 tie rule: the spread model picks among the moves within delta of the
  // best win% (measured from the top move). Not for a certain winning pass-out.
  if (s2_mine && g_s2_tie_on && bag_key >= g_s2_tie_min_bag && best_move && hmod &&
      !pass_wins_outright) {
    atomic_fetch_add_explicit(&g_s2_picks, 1, memory_order_relaxed);
    const VModelHier *smod = g_vmh_spread_by_bag[bag_key];
    const float floor_p = best_win - g_s2_delta - 1e-6f;
    int nt = 0;
    for (int i = 0; i < s2_n; i++) nt += s2c[i].p >= floor_p;
    if (smod && nt >= 2) {
      atomic_fetch_add_explicit(&g_s2_tie_sets, 1, memory_order_relaxed);
      if (!tl_vmh_tc_spr) tl_vmh_tc_spr = vmh_turn_cache_create();
      vmh_turn_begin(tl_vmh_tc_spr, smod, rack_idx, rack_len, unseen, vmh_static_cb,
                     (void *)sl);
      Move *pick = NULL;
      double pick_s = 0.0;
      float pick_p = -1.0f;
      for (int i = 0; i < s2_n; i++) {
        const S2Cand *c = &s2c[i];
        if (c->p < floor_p) continue;
        int d = c->diff;
        if (c->kind == 0 && smod->pass_sixpass) {
          uint8_t rc[VMH_NT] = {0};
          for (int k = 0; k < rack_len; k++) rc[rack_idx[k]]++;
          d = vmodel_hier_sixpass_diff(rc, unseen, c->diff);
        }
        const double s = vmh_turn_predict(tl_vmh_tc_spr, c->leave, c->llen, c->kind, d);
        // ties in spread keep the win model's order (higher win%, then compare_moves)
        if (!pick || s > pick_s ||
            (s == pick_s && (c->p > pick_p ||
                             (c->p == pick_p && compare_moves(c->m, pick, false))))) {
          pick = c->m; pick_s = s; pick_p = c->p;
        }
      }
      if (pick && pick != best_move) {
        atomic_fetch_add_explicit(&g_s2_tie_changed, 1, memory_order_relaxed);
        best_move = pick;
        best_win = pick_p;
      }
    }
  }
  // Spread rules (see g_sr_*): decided games by the spread model over ALL candidates; a pass
  // at a low win% too. Not for a certain winning pass-out.
  if (g_sr_on && s2_mine && best_move && hmod && !pass_wins_outright && s2_n >= 2 &&
      (best_win < g_sr_lo || best_win > g_sr_hi ||
       (move_get_type(best_move) == GAME_EVENT_PASS && best_win < g_sr_pass_lo))) {
    const VModelHier *smod = g_vmh_spread_by_bag[bag_key];
    if (smod) {
      if (!tl_vmh_tc_spr) tl_vmh_tc_spr = vmh_turn_cache_create();
      vmh_turn_begin(tl_vmh_tc_spr, smod, rack_idx, rack_len, unseen, vmh_static_cb,
                     (void *)sl);
      Move *pick = NULL;
      double pick_s = 0.0;
      float pick_p = -1.0f;
      for (int i = 0; i < s2_n; i++) {
        const S2Cand *c = &s2c[i];
        int d = c->diff;
        if (c->kind == 0 && smod->pass_sixpass) {
          uint8_t rc[VMH_NT] = {0};
          for (int k = 0; k < rack_len; k++) rc[rack_idx[k]]++;
          d = vmodel_hier_sixpass_diff(rc, unseen, c->diff);
        }
        const double s = vmh_turn_predict(tl_vmh_tc_spr, c->leave, c->llen, c->kind, d);
        if (!pick || s > pick_s ||
            (s == pick_s && (c->p > pick_p ||
                             (c->p == pick_p && compare_moves(c->m, pick, false))))) {
          pick = c->m; pick_s = s; pick_p = c->p;
        }
      }
      if (pick && pick != best_move) {
        atomic_fetch_add_explicit(&g_sr_changed, 1, memory_order_relaxed);
        best_move = pick;
        best_win = pick_p;
      }
    }
  }
  if (best_move)
    atomic_fetch_add_explicit(&g_vmodel_eg_picked, 1, memory_order_relaxed);
  else
    atomic_fetch_add_explicit(&g_vmodel_eg_null_unscored, 1,
                              memory_order_relaxed);
  return best_move;  // NULL -> nothing scoreable -> caller keeps HastyBot
}

// MAGPIE_TRAJECTORY_MIN_BAG: true once the on-turn position's unseen count (the
// recorder's convention: physical bag + the opponent's rack) is below the floor --
// the game loop then ends the game, since nothing below the floor is recorded.
static bool traj_below_floor(GameRunner *gr) {
  const int floor = gr->shared_data->traj_min_bag;
  if (floor <= 0) return false;
  Game *g = gr->game;
  const int opp = 1 - game_get_player_on_turn_index(g);
  const int unseen = bag_get_letters(game_get_bag(g)) +
                     rack_get_total_letters(player_get_rack(game_get_player(g, opp)));
  return unseen < floor;
}

// Returns the played move
// Stage one trajectory row for `move` at the current (pre-move) position into
// the game runner's per-game buffer, when the trajectory recorder is active.
// Factored out of game_runner_play_move so the position-pool mode can record
// the same schema without going through the autoplay move-selection path.
static void eb_stage_trajectory_row(GameRunner *game_runner, Game *game,
                                    const Move *move,
                                    int player_on_turn_index) {
  TrajectoryRecorder *traj_r = game_runner->shared_data->trajectory_recorder;
  TrajectoryGameBuffer *traj_buf = game_runner->trajectory_buf;
  if (!(traj_r && traj_buf)) return;
  const Rack *player_rack =
      player_get_rack(game_get_player(game, player_on_turn_index));
  const LetterDistribution *traj_ld = game_get_ld(game);
  // Unseen-total convention: physical bag + opp's actual rack size.
  const int traj_opp_idx = 1 - player_on_turn_index;
  const int traj_opp_rack_size = rack_get_total_letters(
      player_get_rack(game_get_player(game, traj_opp_idx)));
  const int traj_bag =
      bag_get_letters(game_get_bag(game)) + traj_opp_rack_size;
  // MAGPIE_TRAJECTORY_MIN_BAG: rows below the floor are not recorded.
  if (traj_bag < game_runner->shared_data->traj_min_bag) return;
  char p1_rack_str[RACK_SIZE + 2] = {0};
  char p2_rack_str[RACK_SIZE + 2] = {0};
  for (int pp = 0; pp < 2; pp++) {
    const Rack *rk = player_get_rack(game_get_player(game, pp));
    char *out = (pp == 0) ? p1_rack_str : p2_rack_str;
    int n = 0;
    const uint16_t ds = rack_get_dist_size(rk);
    for (uint16_t i = 1; i < ds && n < RACK_SIZE; i++) {
      const int c = rack_get_letter(rk, i);
      for (int k = 0; k < c && n < RACK_SIZE; k++) {
        out[n++] = traj_ld->ld_ml_to_hl[i][0];
      }
    }
    const int nb = rack_get_letter(rk, 0);
    for (int k = 0; k < nb && n < RACK_SIZE; k++) out[n++] = '?';
    out[n] = '\0';
  }
  const game_event_t mt = move_get_type(move);
  int act_kind;
  int act_size;
  if (mt == GAME_EVENT_PASS) {
    act_kind = 0;
    act_size = 0;
  } else if (mt == GAME_EVENT_EXCHANGE) {
    act_kind = 1;
    act_size = move_get_tiles_played(move);
  } else {
    act_kind = 2;
    act_size = move_get_tiles_played(move);
  }
  char act_repr[64];
  StringBuilder *act_sb = string_builder_create();
  string_builder_add_move(act_sb, game_get_board(game), move, traj_ld, false);
  size_t act_len = 0;
  char *act_dump = string_builder_dump(act_sb, &act_len);
  snprintf(act_repr, sizeof(act_repr), "%s", act_dump ? act_dump : "");
  free(act_dump);
  string_builder_destroy(act_sb);
  Rack traj_leave;
  rack_set_dist_size(&traj_leave, rack_get_dist_size(player_rack));
  rack_reset(&traj_leave);
  if (mt == GAME_EVENT_PASS) {
    rack_copy(&traj_leave, player_rack);
  } else {
    get_leave_for_move(move, game, &traj_leave);
  }
  char leave_str[RACK_SIZE + 2] = {0};
  int ln = 0;
  const uint16_t lds = rack_get_dist_size(&traj_leave);
  for (uint16_t i = 1; i < lds && ln < RACK_SIZE; i++) {
    const int c = rack_get_letter(&traj_leave, i);
    for (int k = 0; k < c && ln < RACK_SIZE; k++) {
      leave_str[ln++] = traj_ld->ld_ml_to_hl[i][0];
    }
  }
  const int lvb = rack_get_letter(&traj_leave, 0);
  for (int k = 0; k < lvb && ln < RACK_SIZE; k++) leave_str[ln++] = '?';
  leave_str[ln] = '\0';
  char *cgp_str = game_get_cgp(game, false);
  const int p1_score =
      equity_to_int(player_get_score(game_get_player(game, 0)));
  const int p2_score =
      equity_to_int(player_get_score(game_get_player(game, 1)));
  const int move_score_int =
      (mt == GAME_EVENT_TILE_PLACEMENT_MOVE)
          ? equity_to_int(move_get_score(move))
          : 0;
  const int on_turn_score = (player_on_turn_index == 0) ? p1_score : p2_score;
  const int opp_score = (player_on_turn_index == 0) ? p2_score : p1_score;
  const int score_diff_pre = on_turn_score - opp_score;
  const int score_diff_post = score_diff_pre + move_score_int;
  trajectory_game_buffer_add(
      traj_buf, game_runner->game_number, game_runner->turn_number + 1,
      traj_bag, player_on_turn_index, p1_rack_str, p2_rack_str, p1_score,
      p2_score, cgp_str ? cgp_str : "", act_kind, act_repr, act_size,
      move_score_int, score_diff_pre, score_diff_post, leave_str);
  free(cgp_str);
}

// Stage-1 late play-index build: emit one play-record row (position, injected
// rack, bag-emptying play, and the force-cell ordinals it credits) to a
// per-worker per-bag shard, WITHOUT solving. idx_fhs[bag] is lazily opened;
// mirrors the per-worker shard pattern of trajectory_recorder.c:tr_get_own_file.
// action_repr/rack/leave are comma-free (letters, digits, spaces), so the CSV
// needs no quoting.
// PP_INDEX_MAX_BAG: bag_key is physical bag + RACK_SIZE, so the full range is
// 7 (bag empty) .. 93 (opener). This was 16 -- sized when the catalog only ever
// ran on the 8-14 endgame rungs -- and pp_index_emit RETURNED SILENTLY above it.
// Bag 15 was the last value that fit; bag 16 catalogued for 33 minutes, matched
// cells and credited the force table to 80.4%, and wrote zero rows, so every one
// of its 1,624 stratum cells came back zero-data and the rung aborted at GATE 5a
// with "no new natural positions available". Nothing in the log said why.
#define PP_INDEX_MAX_BAG 94
static void pp_index_emit(FILE **idx_fhs, const char *dir, int worker_index,
                          int bag, int pool_idx, uint64_t pos_id, Game *game,
                          int on_idx, const Move *mv, int score,
                          const char *leave, int leave_len, int eff_diff,
                          ForceTable *ft, ForceTarget **ftgts, int nft,
                          int sign, int band) {
  if (bag < 0 || bag >= PP_INDEX_MAX_BAG) {
    // Loud, not silent: a dropped row here is invisible downstream -- the cell
    // simply reports zero supply and the rung dies several stages later.
    static _Atomic int warned = 0;
    if (atomic_fetch_add_explicit(&warned, 1, memory_order_relaxed) == 0) {
      fprintf(stderr, "pp_index: !! bag %d outside [0,%d) -- rows DROPPED. "
              "Raise PP_INDEX_MAX_BAG.\n", bag, PP_INDEX_MAX_BAG);
    }
    return;
  }
  FILE *fh = idx_fhs[bag];
  if (fh == NULL) {
    char path[600];
    snprintf(path, sizeof(path), "%s/late_play.bag_%02d.w%d.csv", dir, bag,
             worker_index);
    fh = fopen(path, "w");
    if (!fh) {
      return;
    }
    // sign: HastyBot playout, mover view (1=win,0=loss,2=tie).
    // band: 1 = eff_diff inside the EG_CUTOFF contested band (needs endgame solve),
    //       0 = deterministic (outside band; HastyBot sign is exact -> final label).
    fprintf(fh, "pool_idx,pos_id,rack,action_kind,score,action_repr,leave,"
                "leave_len,eff_diff,cell_ords,sign,band\n");
    idx_fhs[bag] = fh;
  }
  const LetterDistribution *ld = game_get_ld(game);
  // On-turn rack in human letters (blanks -> '?').
  char rack_str[RACK_SIZE + 2] = {0};
  const Rack *rk = player_get_rack(game_get_player(game, on_idx));
  int rn = 0;
  const uint16_t ds = rack_get_dist_size(rk);
  for (uint16_t t = 1; t < ds && rn < RACK_SIZE; t++) {
    const int c = rack_get_letter(rk, t);
    for (int k = 0; k < c && rn < RACK_SIZE; k++) {
      rack_str[rn++] = ld->ld_ml_to_hl[t][0];
    }
  }
  const int nb = rack_get_letter(rk, 0);
  for (int k = 0; k < nb && rn < RACK_SIZE; k++) {
    rack_str[rn++] = '?';
  }
  rack_str[rn] = '\0';
  const game_event_t mt = move_get_type(mv);
  const int act_kind =
      (mt == GAME_EVENT_PASS) ? 0 : (mt == GAME_EVENT_EXCHANGE) ? 1 : 2;
  char act_repr[64];
  StringBuilder *sb = string_builder_create();
  string_builder_add_move(sb, game_get_board(game), mv, ld, false);
  size_t al = 0;
  char *ad = string_builder_dump(sb, &al);
  snprintf(act_repr, sizeof(act_repr), "%s", ad ? ad : "");
  free(ad);
  string_builder_destroy(sb);
  fprintf(fh, "%d,%llu,%s,%d,%d,%s,%s,%d,%d,", pool_idx,
          (unsigned long long)pos_id, rack_str, act_kind, score, act_repr, leave,
          leave_len, eff_diff);
  for (int k = 0; k < nft; k++) {
    if (k) {
      fputc(';', fh);
    }
    fprintf(fh, "%d", force_table_target_index(ft, ftgts[k]));
  }
  fprintf(fh, ",%d,%d\n", sign, band);
}

// The move the player on turn plays, within its movegen budget for the move
// if it has one (-mb1, -mb2): every generation its search makes, on this
// thread or one the search starts, is charged to that budget, and the search
// stops when it is spent.
const Move *game_runner_get_best_move(AutoplayWorker *autoplay_worker,
                                      GameRunner *game_runner) {
  const int player_on_turn_index =
      game_get_player_on_turn_index(game_runner->game);
  const uint64_t limit =
      autoplay_worker->args.movegen_budget[player_on_turn_index];
  if (limit == 0) {
    return game_runner_choose_best_move(autoplay_worker, game_runner);
  }
  MovegenBudget budget;
  movegen_budget_init(&budget, limit);
  MovegenBudget *previous = gen_set_movegen_budget(&budget);
  const Move *move = game_runner_choose_best_move(autoplay_worker, game_runner);
  (void)gen_set_movegen_budget(previous);
  return move;
}

const Move *game_runner_play_move(AutoplayWorker *autoplay_worker,
                                  GameRunner *game_runner) {
  if (game_runner_is_game_over(game_runner)) {
    log_fatal("game runner attempted to play a move when the game is over");
  }
  Game *game = game_runner->game;
  const int player_on_turn_index = game_get_player_on_turn_index(game);
  LeavegenSharedData *lg_shared_data =
      game_runner->shared_data->leavegen_shared_data;
  // If we are forcing a draw, we need to draw a rare leave. The drawn
  // leave does not necessarily fit in the bag. If we've reached the
  // target minimum leave count for all leaves, no rare leave can be
  // drawn.
  Rack *player_rack =
      player_get_rack(game_get_player(game, player_on_turn_index));
  const int ld_size = ld_get_size(game_get_ld(game));
  Rack rare_rack_or_move_leave;
  rack_set_dist_size(&rare_rack_or_move_leave, ld_size);

  if (game_runner->force_draw &&
      rack_list_get_rare_rack(lg_shared_data->rack_list, autoplay_worker->prng,
                              &rare_rack_or_move_leave)) {
    // Backup the original rack
    Rack original_rack;
    rack_copy(&original_rack, player_rack);

    // Set the rack to the rare leave
    rack_copy(player_rack, &rare_rack_or_move_leave);

    const Move *forced_move =
        game_runner_get_best_move(autoplay_worker, game_runner);
    // A forced rack is under no obligation to have a legal play, and a
    // pass's equity is a sentinel value that can't be recorded, so passes
    // are skipped entirely here. This is more likely than usual when
    // lg_shared_data->rack_list is restricted to forced racks (see
    // rack_list_create), since those racks are picked externally rather
    // than drawn from the actual remaining tile pool.
    if (move_get_type(forced_move) != GAME_EVENT_PASS) {
      rack_list_add_rack(lg_shared_data->rack_list, &rare_rack_or_move_leave,
                         equity_to_double(move_get_equity(forced_move)));
    }

    rack_copy(player_rack, &original_rack);
  }

  const Move *move = NULL;
  // Empty-board K-way DFS (slice 2): if caller pre-decided the action for
  // this fork branch, use it verbatim. Highest priority — overrides every
  // other selection path.
  if (game_runner->eb_forced_move) {
    Move *spare = move_list_get_spare_move(
        autoplay_worker->move_lists[player_on_turn_index]);
    move_copy(spare, game_runner->eb_forced_move);
    move = spare;
  }
  // Forced opening: player 0's turn-0 move (parsed once per run: the board is
  // empty and the rack identical in every game).
  if (!move && autoplay_worker->ob_active && game_runner->turn_number == 0 &&
      player_on_turn_index == 0) {
    if (!autoplay_worker->ob_forced_move_ready) {
      ErrorStack *es = error_stack_create();
      ValidatedMoves *vms = validated_moves_create(
          game, 0, autoplay_worker->ob_force_opening, false, false, es);
      if (!error_stack_is_empty(es) ||
          validated_moves_get_number_of_moves(vms) < 1) {
        log_fatal("forced opening: cannot parse '%s' for rack '%s'",
                  autoplay_worker->ob_force_opening,
                  autoplay_worker->ob_force_rack);
      }
      move_copy(&autoplay_worker->ob_forced_move,
                validated_moves_get_move(vms, 0));
      validated_moves_destroy(vms);
      error_stack_destroy(es);
      autoplay_worker->ob_forced_move_ready = true;
    }
    Move *spare = move_list_get_spare_move(
        autoplay_worker->move_lists[player_on_turn_index]);
    move_copy(spare, &autoplay_worker->ob_forced_move);
    move = spare;
  }
  // Forced-opening POOL: this game's turn-0 move (parsed per game).
  if (!move && game_runner->ob_game_active && game_runner->turn_number == 0 &&
      player_on_turn_index == 0) {
    ErrorStack *es = error_stack_create();
    ValidatedMoves *vms = validated_moves_create(game, 0, game_runner->ob_game_move,
                                                 false, false, es);
    if (!error_stack_is_empty(es) || validated_moves_get_number_of_moves(vms) < 1) {
      log_fatal("MAGPIE_OB_POOL: cannot parse '%s' for rack '%s'",
                game_runner->ob_game_move, game_runner->ob_game_rack);
    }
    Move *spare = move_list_get_spare_move(
        autoplay_worker->move_lists[player_on_turn_index]);
    move_copy(spare, validated_moves_get_move(vms, 0));
    validated_moves_destroy(vms);
    error_stack_destroy(es);
    move = spare;
  }
  // Opening-pass mode: on the opening turn of the starter (the player with
  // the forced rack) in the pass branch, override the move with a pass.
  if (!move && game_runner->opening_pass_rack_idx >= 0 &&
      game_runner->opening_pass_branch == 0 &&
      game_runner->turn_number == 0 &&
      player_on_turn_index == game_runner->opening_pass_player_index) {
    Move *spare = move_list_get_spare_move(
        autoplay_worker->move_lists[player_on_turn_index]);
    move_set_as_pass(spare);
    move = spare;
  }
  // Single-target-turn EB role-driven forcing. Replaces the legacy T1/T2
  // explicit force block. Runs only when EB DFS is active and we're still
  // on an empty board pre-target.
  if (!move && game_runner->eb_active &&
      game_runner->pass_cycle_active &&
      game_runner->pass_cycle_branch == 0 &&
      board_get_tiles_played(game_get_board(game)) == 0) {
    const int target = game_runner->shared_data->eb_target_turn;
    const int turn = game_runner->pass_cycle_n_moves + 1;
    const EbTurnRole role = eb_classify_turn(target, turn);
    if (role == EB_ROLE_REC_PRE) {
      // Recording player pre-target turn — rack will be discarded at TARGET
      // inject, just force pass to keep board empty.
      Move *spare = move_list_get_spare_move(
          autoplay_worker->move_lists[player_on_turn_index]);
      move_set_as_pass(spare);
      move = spare;
    } else if (role == EB_ROLE_OPP_MID) {
      // OPP_MID returned 0 from eb_enumerate_actions when rack is_pass=0
      // (single-branch case). Force best-equity exchange so the cycle
      // continues without playing tiles. is_pass=1 falls through to the
      // existing pass_cycle force-pass block below (which handles it).
      char canonical[RACK_SIZE + 2] = {0};
      {
        const LetterDistribution *ld = game_get_ld(game);
        const uint16_t dist_size = rack_get_dist_size(player_rack);
        int n = 0;
        for (uint16_t i = 1; i < dist_size && n < RACK_SIZE; i++) {
          const int c = rack_get_letter(player_rack, i);
          for (int k = 0; k < c && n < RACK_SIZE; k++) {
            canonical[n++] = ld->ld_ml_to_hl[i][0];
          }
        }
        const int nblanks = rack_get_letter(player_rack, 0);
        for (int k = 0; k < nblanks && n < RACK_SIZE; k++) {
          canonical[n++] = '?';
        }
        canonical[n] = '\0';
      }
      PassCycleTable *pct = game_runner->shared_data->pass_cycle_table;
      const bool is_pass =
          pass_cycle_lookup_is_pass(pct, canonical) == 1;
      if (!is_pass) {
        const MoveGenArgs gen_args = {
            .game = game,
            .move_list = autoplay_worker->move_lists[player_on_turn_index],
            .move_record_type = MOVE_RECORD_ALL,
            .move_sort_type = MOVE_SORT_EQUITY,
            .override_kwg = NULL,
            .eq_margin_movegen = 0,
            .target_equity = EQUITY_MAX_VALUE,
            .tiles_played_bv = NULL,
            .initial_tiles_bv = 0};
        generate_moves(&gen_args);
        MoveList *ml = autoplay_worker->move_lists[player_on_turn_index];
        const int n_moves = move_list_get_count(ml);
        move_list_sort_moves(ml);
        Move *best_exch = NULL;
        for (int m = 0; m < n_moves; m++) {
          Move *cand = move_list_get_move(ml, m);
          if (move_get_type(cand) == GAME_EVENT_EXCHANGE) {
            best_exch = cand;
            break;
          }
        }
        if (best_exch) {
          move = best_exch;
        } else {
          Move *spare = move_list_get_spare_move(
              autoplay_worker->move_lists[player_on_turn_index]);
          move_set_as_pass(spare);
          move = spare;
        }
      }
    }
    // OPP_FIRST, OPP_CLOSEST, TARGET, POST: handled by DFS via
    // eb_forced_move (set at the top of this function), or natural HastyBot
    // for POST. Nothing to do here.
  }
  // Pass-cycle mode (branch 0, empty board): each turn, check the player
  // on turn's CURRENT rack against the pool. is_pass=1 → force pass.
  // Otherwise leave the move to natural HastyBot play (which will exchange
  // for is_pass=0 racks — those were classified as exchange — and play
  // tiles for racks not in the pool). Applied symmetrically to both
  // players: after an exchange, the new rack is re-checked, so a player
  // who exchanges into a pass-favorable rack starts passing.
  // V-model decision hook (raised ahead of pass-cycle preemption): when
  // the V model is the decision-maker for this turn, it sees the full
  // movegen output INCLUDING pass — so we don't want the pass-cycle
  // classifier to preempt the call. The V model decides pass-vs-play
  // itself based on which has the highest predicted win%.
  //
  // Precomputed picks table tried FIRST (~200ns binary-search lookup),
  // inference fallback (movegen + per-move scoring) tried SECOND
  // (~tens of µs per call). Both gated identically.
  // MAGPIE_SELFPLAY_VMODEL_PLAYER (2026-12-01): in a model-vs-HastyBot pair the other seat
  // gets no model pick at all -- neither the turn models here nor the bag models below.
  const bool vmodel_seat =
      !(game_runner->shared_data->selfplay_vmodel &&
        game_runner->shared_data->selfplay_vmodel_player >= 0 &&
        game_get_player_on_turn_index(game) !=
            game_runner->shared_data->selfplay_vmodel_player);
  if (!move && vmodel_seat) {
    move = try_vmodel_picks_pick(autoplay_worker, game_runner);
  }
  if (!move && vmodel_seat) {
    move = vmodel_turn_memo_pick(autoplay_worker, game_runner);  // memo off -> the picker
  }
  // EB post-target turns once tiles are down (2026-10-22): the bag 8-91 models
  // (MAGPIE_VMODEL_BAGS) pick, with the same picker as the endgame chain's
  // playouts (incl. its exact six-pass pass-out rule). Before this every such
  // move was HastyBot. No model below 8 unseen -> NULL -> HastyBot endgame,
  // as in the fill. Own full-size list (eb_post_move_list), see its comment.
  // MAGPIE_SELFPLAY_VMODEL=1: the same hook drives regular self-play games.
  if (!move &&
      (game_runner->eb_active ||
       (game_runner->shared_data->selfplay_vmodel && vmodel_seat)) &&
      autoplay_worker->eb_post_move_list &&
      board_get_tiles_played(game_get_board(game)) != 0) {
    move = vmodel_endgame_pick_move(
        game, game_runner->shared_data->vmodels_by_bag,
        game_runner->shared_data->vmodel_static_leaves,
        autoplay_worker->worker_index, autoplay_worker->eb_post_move_list);
  }
  if (!move && game_runner->pass_cycle_active &&
      game_runner->pass_cycle_branch == 0 &&
      board_get_tiles_played(game_get_board(game)) == 0) {
    char canonical[RACK_SIZE + 2] = {0};
    {
      const LetterDistribution *ld = game_get_ld(game);
      const uint16_t dist_size = rack_get_dist_size(player_rack);
      int n = 0;
      // Letters first (skip ML 0 = blank).
      for (uint16_t i = 1; i < dist_size && n < RACK_SIZE; i++) {
        const int c = rack_get_letter(player_rack, i);
        for (int k = 0; k < c && n < RACK_SIZE; k++) {
          canonical[n++] = ld->ld_ml_to_hl[i][0];
        }
      }
      // Blanks last.
      const int nblanks = rack_get_letter(player_rack, 0);
      for (int k = 0; k < nblanks && n < RACK_SIZE; k++) {
        canonical[n++] = '?';
      }
      canonical[n] = '\0';
    }
    PassCycleTable *pct = game_runner->shared_data->pass_cycle_table;
    if (pass_cycle_lookup_is_pass(pct, canonical) == 1) {
      Move *spare = move_list_get_spare_move(
          autoplay_worker->move_lists[player_on_turn_index]);
      move_set_as_pass(spare);
      move = spare;
    }
  }
  // (Legacy T1/T2 explicit force-kind block removed — replaced by the
  // role-driven force block above which uses eb_classify_turn instead of
  // iter_count-derived force_kind bits.)
  // MAGPIE_EB_NATURAL (N6): no legacy force-table move anywhere in the game.
  if (!move && !autoplay_worker->eb_natural) {
    move = try_forced_move(autoplay_worker, game_runner);
  }
  if (!move) {
    move = game_runner_get_best_move(autoplay_worker, game_runner);
  }
  const SimArgs *sim_args_for_player =
      (game_get_player_on_turn_index(game_runner->game) == 0)
          ? &autoplay_worker->args.p1_sim_args
          : &autoplay_worker->args.p2_sim_args;

  if (game_runner->turn_number == 0 &&
      move_get_type(move) == GAME_EVENT_TILE_PLACEMENT_MOVE) {
    game_runner->opening_tiles = move_get_tiles_played(move);
    game_runner->opening_equity = equity_to_double(move_get_equity(move));
  }

  if (lg_shared_data) {
    rack_list_add_rack(lg_shared_data->rack_list, player_rack,
                       equity_to_double(move_get_equity(move)));
  }

  // PAT training: the move just chosen is the next ply for every
  // observation still open in this game. It counts against the observing
  // player when the opponent made it and for them when they made it
  // themselves; an observation that has now seen all its plies is complete
  // and goes to the regression. A pass or exchange scores zero, which is a
  // legitimate "nothing happened" ply.
  PATGenSharedData *pat_gen_shared_data =
      game_runner->shared_data->pat_gen_shared_data;
  if (pat_gen_shared_data) {
    const double move_score = equity_to_double(move_get_score(move));
    for (int obs_index = 0; obs_index < PAT_MAX_LABEL_PLIES; obs_index++) {
      PATPendingObservation *observation = &game_runner->pat_obs[obs_index];
      if (!observation->valid) {
        continue;
      }
      // Plies alternate, and ply 0 of an observation is always the
      // opponent's reply to the move that opened it.
      observation->label +=
          (observation->plies_seen % 2 == 0) ? move_score : -move_score;
      observation->plies_seen++;
      if (observation->plies_seen >= pat_gen_shared_data->label_plies) {
        // Whole game pairs are held out (both games of a pair share a
        // game number), so the held-out rows are never from a game the
        // fit saw.
        PATRegression *target =
            (pat_gen_pair_is_validation(game_runner->game_number))
                ? &pat_gen_shared_data
                       ->heldout_regressions[autoplay_worker->worker_index]
                : &pat_gen_shared_data
                       ->regressions[autoplay_worker->worker_index];
        pat_regression_add_observation_double(target, observation->features,
                                              observation->label);
        observation->valid = false;
      }
    }
  }
  const int pat_pre_move_bag_count =
      pat_gen_shared_data ? bag_get_letters(game_get_bag(game)) : 0;
  get_leave_for_move(move, game, &rare_rack_or_move_leave);
  // Skip recording pre-force turns when a force table is active: those turns
  // are "tainted" (the game was always going to include a force), and the
  // gen 2 spec excludes them from training data.
  const bool skip_recording =
      game_runner->shared_data->force_table != NULL &&
      !game_runner->force_triggered;
  // Only when a simulation actually ran this turn: sim_results holds
  // whatever the last simulation produced, so passing it on a static player's
  // turn, on a turn a solver decided, or on a simmer's turn with one legal
  // play -- which is recorded as the static analysis of that play -- would
  // attribute another turn's analysis to this one.
  const bool simmed_this_turn = autoplay_worker->turn_was_simmed;
  // And it inferred first exactly when game_runner_get_sim_move turned
  // inference on for the sim: the player infers, and the opponent has a
  // previous move that was not a pass to infer from. The inference runs
  // inside the simulation, so a turn that did not simulate did not infer.
  const bool inferred_this_turn =
      simmed_this_turn && sim_args_for_player->use_inference &&
      game_runner->turn_number > 0 &&
      move_get_type(&game_runner->previous_move) != GAME_EVENT_PASS;
  // The move list holds the candidates this turn; it is reused next turn, so a
  // recorder that keeps them must copy.
  if (!skip_recording) {
    autoplay_results_add_move(
        autoplay_worker->autoplay_results, game_runner->game, move,
        // previous_move is only meaningful once a turn has actually been
        // played; game_runner->previous_move is stale/uninitialized before that.
        game_runner->turn_number > 0 ? &game_runner->previous_move : NULL,
        &rare_rack_or_move_leave,
        autoplay_worker
            ->move_lists[game_get_player_on_turn_index(game_runner->game)],
        simmed_this_turn ? autoplay_worker->sim_results : NULL,
        inferred_this_turn ? autoplay_worker->inference_results : NULL,
        autoplay_worker->turn_was_solved
            ? autoplay_solver_get_analysis(autoplay_worker->solver_ctx)
            : NULL,
        (int)game_runner->game_number, game_runner->pair_game_number,
        game_runner->turn_number,
        autoplay_worker->args.position_play_caps[game_get_player_on_turn_index(
            game_runner->game)]);
  }

  // Print board with move about to be played if requested
  if (autoplay_worker->args.print_boards) {
    StringBuilder *output = string_builder_create();
    if (game_runner->pair_game_number == 0) {
      string_builder_add_formatted_string(
          output, "\n=== Game %llu, Turn %d ===\n",
          (unsigned long long)game_runner->game_number + 1,
          game_runner->turn_number + 1);
    } else {
      string_builder_add_formatted_string(
          output, "\n=== Game Pair %llu, Game %d, Turn %d ===\n",
          (unsigned long long)game_runner->game_number + 1,
          game_runner->pair_game_number, game_runner->turn_number + 1);
    }
    string_builder_add_game(
        game, NULL, autoplay_worker->args.game_string_options, NULL, output);
    string_builder_add_move(output, game_get_board(game), move,
                            game_get_ld(game), true);
    string_builder_add_string(output, "\n");
    const SimArgs *sim_args = (player_on_turn_index == 0)
                                  ? &autoplay_worker->args.p1_sim_args
                                  : &autoplay_worker->args.p2_sim_args;
    if (autoplay_worker->turn_was_simmed &&
        !autoplay_worker->args.use_play_chooser[player_on_turn_index]) {
      char *sim_str = sim_results_get_string(
          game, autoplay_worker->sim_results, sim_args->max_num_display_plays,
          sim_args->max_num_display_plies, -1, -1, NULL, 0, false, false,
          /*show_bu=*/false, NULL);
      string_builder_add_string(output, sim_str);
      free(sim_str);
      if (sim_args->use_inference && game_runner->turn_number > 0 &&
          move_get_type(&game_runner->previous_move) != GAME_EVENT_PASS) {
        string_builder_add_inference(
            output, autoplay_worker->inference_results, game_get_ld(game),
            sim_args->inference_args.leave_list_capacity, false);
      }
    }
    thread_control_print(autoplay_worker->args.thread_control,
                         string_builder_peek(output));
    string_builder_destroy(output);
  }

  // Pass-cycle history: capture (rack, move) for the first 6 turns. Only
  // 6-pass-end games get recorded, so anything past turn 5 is irrelevant.
  if (game_runner->pass_cycle_active && game_runner->pass_cycle_n_moves < 6) {
    char *slot =
        game_runner->pass_cycle_history[game_runner->pass_cycle_n_moves];
    char rack_buf[RACK_SIZE + 2] = {0};
    int rb = 0;
    const LetterDistribution *ld = game_get_ld(game);
    const uint16_t dist_size = rack_get_dist_size(player_rack);
    for (uint16_t i = 0; i < dist_size && rb < RACK_SIZE; i++) {
      const int n = rack_get_letter(player_rack, i);
      for (int k = 0; k < n && rb < RACK_SIZE; k++) {
        rack_buf[rb++] = ld->ld_ml_to_hl[i][0];
      }
    }
    rack_buf[rb] = '\0';
    const game_event_t mt = move_get_type(move);
    if (mt == GAME_EVENT_EXCHANGE) {
      char tiles[RACK_SIZE + 2] = {0};
      const int nt = move_get_tiles_played(move);
      for (int i = 0; i < nt && i < RACK_SIZE; i++) {
        const MachineLetter ml = move_get_tile(move, i);
        tiles[i] = ld->ld_ml_to_hl[ml][0];
      }
      snprintf(slot, 24, "%s:X%s", rack_buf, tiles);
    } else if (mt == GAME_EVENT_PASS) {
      snprintf(slot, 24, "%s:P", rack_buf);
    } else {
      // Tile placement on what should still be an empty board: shouldn't
      // happen in 6-pass paths, but encode defensively.
      snprintf(slot, 24, "%s:T", rack_buf);
    }
    game_runner->pass_cycle_n_moves++;
  }

  // Empty-board recorder snapshot (slice 1): one row per cycle-alive
  // empty-board decision faced by the player on turn. eventual_outcome and
  // eventual_margin are filled in at game-end and rows emitted there.
  // Cycle-alive = no tile placed yet (board still empty before this move).
  if (game_runner->eb_active && game_runner->eb_n_snaps < 6 &&
      board_get_tiles_played(game_get_board(game)) == 0) {
    const int slot = game_runner->eb_n_snaps;
    game_runner->eb_snaps[slot].turn_on_empty_board = slot + 1;
    game_runner->eb_snaps[slot].player_on_turn = player_on_turn_index;

    // Canonical rack: A..Z then blanks.
    char *rb = game_runner->eb_snaps[slot].rack;
    int rn = 0;
    const LetterDistribution *ld_eb = game_get_ld(game);
    const uint16_t ds_eb = rack_get_dist_size(player_rack);
    for (uint16_t i = 1; i < ds_eb && rn < RACK_SIZE; i++) {
      const int c = rack_get_letter(player_rack, i);
      for (int k = 0; k < c && rn < RACK_SIZE; k++) {
        rb[rn++] = ld_eb->ld_ml_to_hl[i][0];
      }
    }
    const int nblanks_eb = rack_get_letter(player_rack, 0);
    for (int k = 0; k < nblanks_eb && rn < RACK_SIZE; k++) {
      rb[rn++] = '?';
    }
    rb[rn] = '\0';

    // Leave (post-action rack) — derived per kind:
    //   pass: leave = rack (no change)
    //   exch: leave = rack minus exchanged tiles
    //   play: leave = rack minus played tiles (computed via
    //         get_leave_for_move so blank-as-letter / play-through tiles
    //         are handled correctly)
    Rack tmp_leave;
    rack_set_dist_size(&tmp_leave, ds_eb);
    rack_reset(&tmp_leave);
    if (move_get_type(move) == GAME_EVENT_PASS) {
      rack_copy(&tmp_leave, player_rack);
    } else {
      get_leave_for_move(move, game, &tmp_leave);
    }
    char *lb = game_runner->eb_snaps[slot].leave;
    int ln = 0;
    for (uint16_t i = 1; i < ds_eb && ln < RACK_SIZE; i++) {
      const int c = rack_get_letter(&tmp_leave, i);
      for (int k = 0; k < c && ln < RACK_SIZE; k++) {
        lb[ln++] = ld_eb->ld_ml_to_hl[i][0];
      }
    }
    const int leave_blanks = rack_get_letter(&tmp_leave, 0);
    for (int k = 0; k < leave_blanks && ln < RACK_SIZE; k++) {
      lb[ln++] = '?';
    }
    lb[ln] = '\0';

    // opp_history = other player's actions accumulated so far this cycle.
    const char *oh = (player_on_turn_index == 0)
                         ? game_runner->eb_actions_p1
                         : game_runner->eb_actions_p0;
    snprintf(game_runner->eb_snaps[slot].opp_history,
             sizeof(game_runner->eb_snaps[slot].opp_history), "%s", oh);

    // Action kind/repr/size from the chosen move.
    const game_event_t mt_eb = move_get_type(move);
    if (mt_eb == GAME_EVENT_PASS) {
      game_runner->eb_snaps[slot].action_kind = 0;
      game_runner->eb_snaps[slot].action_repr[0] = '\0';
      game_runner->eb_snaps[slot].action_size = 0;
    } else if (mt_eb == GAME_EVENT_EXCHANGE) {
      game_runner->eb_snaps[slot].action_kind = 1;
      char *ar = game_runner->eb_snaps[slot].action_repr;
      const int nt = move_get_tiles_played(move);
      int an = 0;
      const int cap = (int)sizeof(game_runner->eb_snaps[slot].action_repr) - 1;
      for (int i = 0; i < nt && an < cap; i++) {
        const MachineLetter ml = move_get_tile(move, i);
        ar[an++] = ld_eb->ld_ml_to_hl[ml][0];
      }
      ar[an] = '\0';
      game_runner->eb_snaps[slot].action_size = nt;
    } else {
      // Tile placement: cycle-break decision. action_repr left empty for
      // slice 1 (action_kind+size+post-state suffice for the sub-model).
      game_runner->eb_snaps[slot].action_kind = 2;
      game_runner->eb_snaps[slot].action_repr[0] = '\0';
      game_runner->eb_snaps[slot].action_size = move_get_tiles_played(move);
    }
    game_runner->eb_snaps[slot].natural_slot = game_runner->eb_natural_slot;
    game_runner->eb_snaps[slot].move_score =
        (mt_eb == GAME_EVENT_TILE_PLACEMENT_MOVE)
            ? equity_to_int(move_get_score(move))
            : 0;
    game_runner->eb_n_snaps++;

    // BAG_TILE force-cell matching. Runs only when this snap IS the target
    // turn (only one snap per game gets emitted/credited). The pre-move
    // rack composition is the match key; all matched cells are credited
    // count-based at game-end via eb_emit_leaf.
    game_runner->eb_snap_bag_count[slot] = 0;
    ForceTable *ft_bag = game_runner->shared_data->force_table;
    const int target_turn_check = game_runner->shared_data->eb_target_turn;
    if (ft_bag != NULL && (slot + 1) == target_turn_check) {
      const int bag_count_snap =
          bag_get_letters(game_get_bag(game)) + (RACK_SIZE);
      // Leave length and exchange flag derived from snap fields.
      const int leave_len = (int)strlen(game_runner->eb_snaps[slot].leave);
      const int is_exch_snap =
          (game_runner->eb_snaps[slot].action_kind == 1) ? 1 : 0;
      // Diff at this snap: matches the aggregator's "diff = pre_action_diff
      // + move_score" convention (post-action, from on-turn player's
      // perspective). For passes/exchanges score==0, so eff_diff == pre.
      const int s0_snap =
          equity_to_int(player_get_score(game_get_player(game, 0)));
      const int s1_snap =
          equity_to_int(player_get_score(game_get_player(game, 1)));
      const int my_snap = (player_on_turn_index == 0) ? s0_snap : s1_snap;
      const int opp_snap = (player_on_turn_index == 0) ? s1_snap : s0_snap;
      const int pre_diff = my_snap - opp_snap;
      // Leave-type classification (only matters at L >= 3).
      Rack tmp_leave_for_type;
      rack_set_dist_size(&tmp_leave_for_type, ds_eb);
      rack_reset(&tmp_leave_for_type);
      if (move_get_type(move) == GAME_EVENT_PASS) {
        rack_copy(&tmp_leave_for_type, player_rack);
      } else {
        get_leave_for_move(move, game, &tmp_leave_for_type);
      }
      const LeaveType ltype_snap =
          (leave_len >= 3 && is_exch_snap == 0)
              ? force_classify_leave(&tmp_leave_for_type, ld_eb)
              : LEAVE_TYPE_ALL;
      const int snap_score = game_runner->eb_snaps[slot].move_score;
      const int eff_diff_snap = pre_diff + snap_score;
      // Iterate the shape bucket's slots; collect BAG_TILE matches.
      int bucket_count = 0;
      ForceTargetSlot *slots = force_table_lookup_slots_by_shape(
          ft_bag, bag_count_snap, leave_len, is_exch_snap, &bucket_count);
      if (slots != NULL && bucket_count > 0) {
        uint8_t bag_n = 0;
        for (int t = 0; t < bucket_count &&
             bag_n < MAX_PENDING_BAG_TARGETS; t++) {
          ForceTargetSlot *s = &slots[t];
          if (s->deficit <= 0 ||
              (int)s->kind != FORCE_TARGET_BAG_TILE) {
            continue;
          }
          const MachineLetter bt_snap = s->cold->subleave_mls[0];
          const int unseen_snap =
              bag_get_letter(game_get_bag(game), bt_snap) +
              player_get_rack(game_get_player(game, 1 - player_on_turn_index))
                  ->array[bt_snap];
          if (force_target_matches_bag(s->cold, unseen_snap, leave_len,
                                       ltype_snap, is_exch_snap, eff_diff_snap,
                                       ld_eb)) {
            game_runner->eb_snap_bag_targets[slot][bag_n++] = s->cold;
          }
        }
        game_runner->eb_snap_bag_count[slot] = bag_n;
      }
    }

    // Append this action to player_on_turn's per-cycle action history.
    char *hist = (player_on_turn_index == 0) ? game_runner->eb_actions_p0
                                             : game_runner->eb_actions_p1;
    int *off = (player_on_turn_index == 0) ? &game_runner->eb_actions_p0_off
                                           : &game_runner->eb_actions_p1_off;
    const char *prefix = (*off == 0) ? "" : "|";
    const int rem = 96 - *off;
    if (rem > 0) {
      int wrote = 0;
      if (mt_eb == GAME_EVENT_PASS) {
        wrote = snprintf(hist + *off, (size_t)rem, "%sP", prefix);
      } else if (mt_eb == GAME_EVENT_EXCHANGE) {
        wrote = snprintf(hist + *off, (size_t)rem, "%sX%s", prefix,
                         game_runner->eb_snaps[slot].action_repr);
      } else {
        wrote = snprintf(hist + *off, (size_t)rem, "%sT%d", prefix,
                         game_runner->eb_snaps[slot].action_size);
      }
      if (wrote > 0 && wrote < rem) *off += wrote;
    }
  }

  // Pass-cycle early-exit: once a tile is placed, the game can no longer
  // qualify for 6-pass-cycle recording (which requires tiles_played==0).
  // Same once we've seen 6 zero-score turns without the engine ending the
  // game (rare but means the cycle won't trigger here).
  if (game_runner->pass_cycle_active &&
      move_get_type(move) == GAME_EVENT_TILE_PLACEMENT_MOVE) {
    game_runner->pass_cycle_abandoned = true;
  }

  // Trajectory recorder: stage the pre-move position in this worker's
  // per-game buffer (commits on normal game end; 6-pass terminus discarded).
  // Active only when MAGPIE_TRAJECTORY_RECORDER=<dir> is set at startup.
  eb_stage_trajectory_row(game_runner, game, move, player_on_turn_index);

  play_move(move, game, NULL);

  if ((game_runner->ob_game_active || autoplay_worker->eb_natural) &&
      game_runner->ob_first_play_turn < 0 &&
      move_get_type(move) == GAME_EVENT_TILE_PLACEMENT_MOVE) {
    game_runner->ob_first_play_turn = game_runner->turn_number;
    if (autoplay_worker->ob_abort_on_play) {
      game_runner->ob_abandoned = true;
    }
    // MAGPIE_EB_NATURAL: a play BEFORE the target turn (turn_number is 0-based:
    // target T = turn_number T-1) means this natural game never reaches an empty
    // board at T -> abandon (no rows). A play at/after the target is the data.
    if (autoplay_worker->eb_natural &&
        game_runner->turn_number < game_runner->shared_data->eb_target_turn - 1) {
      game_runner->ob_abandoned = true;
      atomic_fetch_add_explicit(&g_eb_nat_abandoned[game_runner->turn_number], 1,
                                memory_order_relaxed);
    }
  }

  // After 6 turns: if the game didn't end via consecutive-zeros on this move,
  // it never will be a recorded 6-pass-cycle game.
  if (game_runner->pass_cycle_active && game_runner->pass_cycle_n_moves >= 6 &&
      !game_over(game)) {
    game_runner->pass_cycle_abandoned = true;
  }
  // PAT training: open the next observation from the post-move
  // board. Gated on the pre-move bag matching the deployment gate for the
  // defense term, and skipped when the move ended the game (its
  // observation could never be labeled).
  if (pat_gen_shared_data && pat_pre_move_bag_count > 0 && !game_over(game)) {
    for (int obs_index = 0; obs_index < PAT_MAX_LABEL_PLIES; obs_index++) {
      PATPendingObservation *observation = &game_runner->pat_obs[obs_index];
      if (observation->valid) {
        continue;
      }
      // The features come from the post-move board, so the rack excluded
      // from the unseen pool is the move's leave: the played tiles are
      // already off the pool as board tiles, and dist - board_post - leave
      // is exactly what move evaluation computes at decision time as
      // dist - board_pre - rack_pre. The row is the one the live weights'
      // combination rule makes linear, so that fitting and evaluating
      // agree; with gamma 1 it is the plain sum.
      pat_extract_features_combined(
          board_get_readonly_lanes(game_get_board(game), 0), game_get_ld(game),
          &rare_rack_or_move_leave, pat_gen_shared_data->pat,
          rack_get_total_letters(
              player_get_rack(game_get_player(game, 1 - player_on_turn_index))),
          observation->features);
      observation->plies_seen = 0;
      observation->label = 0.0;
      observation->valid = true;
      break;
    }
  }

  if (game_runner->game_one_move_behind && game_runner->turn_number > 0) {
    play_move(&game_runner->previous_move, game_runner->game_one_move_behind,
              NULL);
  }
  move_copy(&game_runner->previous_move, move);
  game_runner->turn_number++;
  return move;
}

static void game_runner_assess_overtime(AutoplayWorker *autoplay_worker,
                                        GameRunner *game_runner) {
  const AutoplayArgs *args = &autoplay_worker->args;
  game_timer_end_turn(&game_runner->game_timer);
  for (int player_index = 0; player_index < 2; player_index++) {
    if (!args->use_play_chooser[player_index]) {
      continue;
    }
    game_runner->timing.active[player_index] = true;
    game_runner->timing.seconds_used[player_index] =
        game_timer_get_seconds_used(&game_runner->game_timer, player_index);
    game_runner->timing.overtime_seconds[player_index] =
        game_timer_get_overtime_seconds(&game_runner->game_timer, player_index);
    const int penalty_points = autoplay_overtime_penalty_points(
        game_runner->timing.overtime_seconds[player_index],
        args->overtime_penalty_points, args->overtime_period_seconds);
    game_runner->timing.penalty_points[player_index] = penalty_points;
    player_add_to_score(game_get_player(game_runner->game, player_index),
                        -int_to_equity(penalty_points));
  }
}

void print_current_status(AutoplayWorker *autoplay_worker,
                          AutoplayIterCompletedOutput *iter_completed_output,
                          const GameRunner *game_runner) {
  StringBuilder *status_sb = string_builder_create();
  AutoplaySharedData *shared_data = autoplay_worker->shared_data;
  string_builder_add_formatted_string(
      status_sb, "Played %" PRIu64 " games in %.3f seconds.",
      iter_completed_output->iter_count_completed,
      iter_completed_output->time_elapsed);
  const LeavegenSharedData *lg_shared_data = shared_data->leavegen_shared_data;
  if (lg_shared_data) {
    string_builder_add_formatted_string(
        status_sb,
        " Played %" PRIu64 " games in generation %d with %d rack under target "
        "count.\n",
        iter_completed_output->iter_count_completed -
            lg_shared_data->gen_start_games,
        lg_shared_data->gens_completed + 1,
        rack_list_get_racks_below_target_count(lg_shared_data->rack_list));
  } else if (shared_data->force_table) {
    string_builder_add_formatted_string(
        status_sb, " Force-table remaining deficit: %ld.",
        (long)force_table_total_remaining(shared_data->force_table));
    // Per-tick diagnostic counters for the multi-credit regression.
    // Snapshot + reset so each line shows in-interval activity (matches
    // the wall-clock-per-interval style of the games-per-tick line).
    ForceCounters fc;
    force_table_get_counters(&fc);
    force_table_reset_counters();

    // Phase 4 auto-switch: if broad efficiency drops below threshold,
    // flip eb_late_stage on. One-shot — once on, never off. Requires
    // play_index loaded (late-stage picker needs it).
    if (shared_data->play_index &&
        shared_data->eb_auto_late_threshold > 0.0 &&
        shared_data->print_interval > 0 &&
        !atomic_load_explicit(&shared_data->eb_late_stage,
                              memory_order_relaxed)) {
      const double window_games = (double)shared_data->print_interval;
      const double broad_eff = (double)fc.decrements_landed / window_games;
      if (broad_eff < shared_data->eb_auto_late_threshold) {
        atomic_store_explicit(&shared_data->eb_late_stage, true,
                              memory_order_release);
        fprintf(stderr,
                "eb_auto_late_switch: TRIGGERED at game %llu — "
                "broad_eff=%.4f credits/game < %.4f threshold; "
                "switching to cell-driven targeted picker\n",
                (unsigned long long)iter_completed_output->iter_count_completed,
                broad_eff,
                shared_data->eb_auto_late_threshold);
      }
    }
    const uint64_t leaves =
        atomic_exchange_explicit(&g_eb_leaves_emitted, 0,
                                 memory_order_relaxed);
    if (g_tm_on) {  // MAGPIE_VMODEL_TURN_MEMO (cumulative)
      fprintf(stderr, "vmodel turn memo: hits %llu misses %llu entries %llu refused %llu\n",
              (unsigned long long)atomic_load_explicit(&g_tm_hits, memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&g_tm_misses, memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&g_tm_inserts, memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&g_tm_refused, memory_order_relaxed));
    }
    {  // MAGPIE_EB_NATURAL progress (cumulative; not reset)
      uint64_t ab[6], ab_tot = 0;
      for (int i = 0; i < 6; i++) {
        ab[i] = atomic_load_explicit(&g_eb_nat_abandoned[i], memory_order_relaxed);
        ab_tot += ab[i];
      }
      const uint64_t reached =
          atomic_load_explicit(&g_eb_nat_reached, memory_order_relaxed);
      if (reached + ab_tot > 0) {
        fprintf(stderr,
                "eb_natural: reached target %llu, abandoned %llu (first play at "
                "T1 %llu T2 %llu T3 %llu T4 %llu T5 %llu), racks ok %llu skipped %llu, "
                "credits refused (set full) %llu\n",
                (unsigned long long)reached, (unsigned long long)ab_tot,
                (unsigned long long)ab[0], (unsigned long long)ab[1],
                (unsigned long long)ab[2], (unsigned long long)ab[3],
                (unsigned long long)ab[4],
                (unsigned long long)atomic_load_explicit(&g_eb_nat_racks_ok,
                                                         memory_order_relaxed),
                (unsigned long long)atomic_load_explicit(&g_eb_nat_racks_skipped,
                                                         memory_order_relaxed),
                (unsigned long long)atomic_load_explicit(&g_eb_nat_cred_full,
                                                         memory_order_relaxed));
      }
    }
    const uint64_t annot =
        atomic_exchange_explicit(&g_eb_annotate_cells_added, 0,
                                 memory_order_relaxed);
    const uint64_t prop =
        atomic_exchange_explicit(&g_eb_dfs_cells_propagated, 0,
                                 memory_order_relaxed);
    const uint64_t emitc =
        atomic_exchange_explicit(&g_eb_emit_cells_credited, 0,
                                 memory_order_relaxed);
    uint64_t s_cred[6], s_bump[6];
    force_table_get_stratum_by_len(s_cred, s_bump);
    force_table_reset_stratum_by_len();
    uint64_t s_annot[6];
    uint64_t s_seen[6];
    for (int i = 0; i < 6; i++) {
      s_annot[i] = atomic_exchange_explicit(&g_eb_annot_stratum_by_len[i], 0,
                                            memory_order_relaxed);
      s_seen[i] = atomic_exchange_explicit(&g_eb_stratum_seen_by_len[i], 0,
                                           memory_order_relaxed);
    }
    const uint64_t post_turns = atomic_exchange_explicit(
        &g_eb_post_turns_total, 0, memory_order_relaxed);
    const uint64_t dfs_movegens = atomic_exchange_explicit(
        &g_eb_dfs_movegen_calls, 0, memory_order_relaxed);
    const uint64_t dfs_copies = atomic_exchange_explicit(
        &g_eb_dfs_game_copies, 0, memory_order_relaxed);
    const uint64_t target_fanout_total = atomic_exchange_explicit(
        &g_eb_target_fanout_total, 0, memory_order_relaxed);
    const uint64_t target_fanout_count = atomic_exchange_explicit(
        &g_eb_target_fanout_count, 0, memory_order_relaxed);
    const uint64_t force_decs = atomic_exchange_explicit(
        &g_eb_force_decrement_calls, 0, memory_order_relaxed);
    const uint64_t exch_gen = atomic_exchange_explicit(
        &g_eb_exch_gen, 0, memory_order_relaxed);
    const uint64_t exch_genbk = atomic_exchange_explicit(
        &g_eb_exch_genbk, 0, memory_order_relaxed);
    const uint64_t exch_slot = atomic_exchange_explicit(
        &g_eb_exch_slot, 0, memory_order_relaxed);
    const uint64_t exch_slotbk = atomic_exchange_explicit(
        &g_eb_exch_slotbk, 0, memory_order_relaxed);
    const uint64_t exch_gated = atomic_exchange_explicit(
        &g_eb_exch_gated, 0, memory_order_relaxed);
    string_builder_add_formatted_string(
        status_sb,
        " counters: leaves=%llu annot=%llu prop=%llu emitc=%llu "
        "credits=%llu landed=%llu zero=%llu stratum_nb=%llu retries=%llu "
        "strat_cred_L0-5=%llu,%llu,%llu,%llu,%llu,%llu "
        "strat_bump_L0-5=%llu,%llu,%llu,%llu,%llu,%llu "
        "strat_annot_L0-5=%llu,%llu,%llu,%llu,%llu,%llu "
        "strat_seen_L0-5=%llu,%llu,%llu,%llu,%llu,%llu "
        "l3p_outer=%llu l3p_typehit=%llu l3p_typepass=%llu "
        "l3p_iter[STRAT,TILE,PAIR]=%llu,%llu,%llu "
        "l3p_match[STRAT,TILE,PAIR]=%llu,%llu,%llu "
        "perfcnt: post_turns=%llu movegens=%llu copies=%llu "
        "tgt_fanout=%llu/%llu force_decs=%llu "
        "exch[gen=%llu genbk=%llu slot=%llu slotbk=%llu gated=%llu].\n",
        (unsigned long long)leaves,
        (unsigned long long)annot,
        (unsigned long long)prop,
        (unsigned long long)emitc,
        (unsigned long long)fc.credit_calls,
        (unsigned long long)fc.decrements_landed,
        (unsigned long long)fc.noops_already_zero,
        (unsigned long long)fc.stratum_no_bump,
        (unsigned long long)fc.cas_retries,
        (unsigned long long)s_cred[0], (unsigned long long)s_cred[1],
        (unsigned long long)s_cred[2], (unsigned long long)s_cred[3],
        (unsigned long long)s_cred[4], (unsigned long long)s_cred[5],
        (unsigned long long)s_bump[0], (unsigned long long)s_bump[1],
        (unsigned long long)s_bump[2], (unsigned long long)s_bump[3],
        (unsigned long long)s_bump[4], (unsigned long long)s_bump[5],
        (unsigned long long)s_annot[0], (unsigned long long)s_annot[1],
        (unsigned long long)s_annot[2], (unsigned long long)s_annot[3],
        (unsigned long long)s_annot[4], (unsigned long long)s_annot[5],
        (unsigned long long)s_seen[0], (unsigned long long)s_seen[1],
        (unsigned long long)s_seen[2], (unsigned long long)s_seen[3],
        (unsigned long long)s_seen[4], (unsigned long long)s_seen[5],
        (unsigned long long)atomic_exchange_explicit(
            &g_eb_l3plus_outer_loop, 0, memory_order_relaxed),
        (unsigned long long)atomic_exchange_explicit(
            &g_eb_l3plus_type_check_hit, 0, memory_order_relaxed),
        (unsigned long long)atomic_exchange_explicit(
            &g_eb_l3plus_type_check_passed, 0, memory_order_relaxed),
        (unsigned long long)atomic_exchange_explicit(
            &g_eb_l3p_gate_iter_by_prio[0], 0, memory_order_relaxed),
        (unsigned long long)atomic_exchange_explicit(
            &g_eb_l3p_gate_iter_by_prio[1], 0, memory_order_relaxed),
        (unsigned long long)atomic_exchange_explicit(
            &g_eb_l3p_gate_iter_by_prio[2], 0, memory_order_relaxed),
        (unsigned long long)atomic_exchange_explicit(
            &g_eb_l3p_gate_match_by_prio[0], 0, memory_order_relaxed),
        (unsigned long long)atomic_exchange_explicit(
            &g_eb_l3p_gate_match_by_prio[1], 0, memory_order_relaxed),
        (unsigned long long)atomic_exchange_explicit(
            &g_eb_l3p_gate_match_by_prio[2], 0, memory_order_relaxed),
        (unsigned long long)post_turns,
        (unsigned long long)dfs_movegens,
        (unsigned long long)dfs_copies,
        (unsigned long long)target_fanout_total,
        (unsigned long long)target_fanout_count,
        (unsigned long long)force_decs,
        (unsigned long long)exch_gen,
        (unsigned long long)exch_genbk,
        (unsigned long long)exch_slot,
        (unsigned long long)exch_slotbk,
        (unsigned long long)exch_gated);
  } else {
    // The game just completed, so a run can be followed game by game
    // (a game pair's two games share a seed).
    const Game *game = game_runner->game;
    string_builder_add_formatted_string(
        status_sb, " Last game: seed %llu p1 %d p2 %d\n",
        (unsigned long long)game_runner->seed,
        equity_to_int(player_get_score(game_get_player(game, 0))),
        equity_to_int(player_get_score(game_get_player(game, 1))));
  }
  thread_control_print(autoplay_worker->args.thread_control,
                       string_builder_peek(status_sb));
  string_builder_destroy(status_sb);

  // SIGUSR1-triggered mid-run dump: `kill -USR1 <pid>` sets a flag; this
  // tick consumes it and writes a numbered snapshot next to the configured
  // MAGPIE_FORCE_TABLE_DUMP path. Numbered .snapN suffix avoids overwriting
  // the final exit dump.
  if (shared_data->force_table &&
      force_table_consume_dump_request()) {
    static _Atomic int dump_seq = 0;
    const char *base = getenv("MAGPIE_FORCE_TABLE_DUMP");
    if (base && base[0] != '\0') {
      int n = atomic_fetch_add_explicit(&dump_seq, 1, memory_order_relaxed);
      char path[1024];
      snprintf(path, sizeof(path), "%s.snap%d", base, n);
      force_table_dump_remaining(shared_data->force_table, path,
                                 shared_data->ld);
      fprintf(stderr, "force_table: dumped snapshot to %s\n", path);
    }
  }
}

void autoplay_add_game(AutoplayWorker *autoplay_worker,
                       const GameRunner *game_runner,
                       const GameRunner *pair_runner, bool divergent) {
  autoplay_results_add_game_with_pair(
      autoplay_worker->autoplay_results, game_runner->game,
      game_runner->turn_number, divergent, game_runner->seed,
      &game_runner->timing, pair_runner ? pair_runner->game : NULL,
      game_runner->opening_tiles, game_runner->opening_equity);
  if (autoplay_worker->ob_game_out_fd >= 0) {
    const Game *g = game_runner->game;
    const int s0 = equity_to_int(player_get_score(game_get_player(g, 0)));
    const int s1 = equity_to_int(player_get_score(game_get_player(g, 1)));
    char line[200];
    int n;
    if (game_runner->ob_game_active) {
      // pool mode: + pool rack, first tile-placement turn (-1 none), end reason
      n = snprintf(line, sizeof(line), "%llu,%llu,%d,%d,%d,%d,%s,%d,%d\n",
                   (unsigned long long)game_runner->game_number,
                   (unsigned long long)game_runner->seed, s0, s1,
                   s0 > s1 ? 2 : (s0 == s1 ? 1 : 0), game_runner->turn_number,
                   game_runner->ob_game_rack, game_runner->ob_first_play_turn,
                   (int)game_get_game_end_reason(g));
    } else {
      n = snprintf(line, sizeof(line), "%llu,%llu,%d,%d,%d,%d\n",
                   (unsigned long long)game_runner->game_number,
                   (unsigned long long)game_runner->seed, s0, s1,
                   s0 > s1 ? 2 : (s0 == s1 ? 1 : 0), game_runner->turn_number);
    }
    if (write(autoplay_worker->ob_game_out_fd, line, (size_t)n) != n) {
      log_fatal("forced opening: short write to MAGPIE_OB_GAME_OUT");
    }
  }
  // Credit the force table for this game's final outcome. For stratum-kind
  // targets this is the moment the deficit actually decrements (and only
  // when the outcome bumps min(wins, losses) at the force-turn diff).
  // Skip if EB-cycle force-table mode is active: per-emit credit in
  // eb_emit_leaf already handled deficits at the target turn.
  ForceTable *ft = autoplay_worker->shared_data->force_table;
  if (ft != NULL && game_runner->pending_force_target != NULL &&
      !autoplay_worker->shared_data->eb_branch_active) {
    const Game *game = game_runner->game;
    const int p_idx = game_runner->pending_force_player_index;
    const int my_final =
        equity_to_int(player_get_score(game_get_player(game, p_idx)));
    const int opp_final =
        equity_to_int(player_get_score(game_get_player(game, 1 - p_idx)));
    const bool is_tie = (my_final == opp_final);
    const bool is_win = (my_final > opp_final);
    force_table_credit_game(ft, game_runner->pending_force_target,
                            game_runner->pending_force_diff, is_win, is_tie);
  }
  AutoplayIterCompletedOutput iter_completed_output;
  autoplay_complete_iter(autoplay_worker->shared_data, &iter_completed_output);
  if (iter_completed_output.print_info) {
    print_current_status(autoplay_worker, &iter_completed_output, game_runner);
  }
}

// Encode a player's current rack as ASCII chars (e.g. "AEINRST", "?ABDIJ").
// out must have room for RACK_SIZE+1 bytes; the LD's first ld_ml_to_hl byte
// is used per machine letter (English Scrabble = single ASCII char per tile).
// Stringify a player's rack into `out`. Sorted alphabetic, blanks
// (machine letter 0) appear first as '?'. Up to RACK_SIZE chars + null.
static void stringify_bag_into(const Game *game, char *out, int max_len) {
  const LetterDistribution *ld = game_get_ld(game);
  const Bag *bag = game_get_bag(game);
  const uint16_t dist_size = ld_get_size(ld);
  int n = 0;
  for (uint16_t i = 0; i < dist_size && n < max_len - 1; i++) {
    const int c = bag_get_letter(bag, i);
    for (int k = 0; k < c && n < max_len - 1; k++) {
      out[n++] = ld->ld_ml_to_hl[i][0];
    }
  }
  out[n] = '\0';
}

static void pass_cycle_stringify_rack(const Game *game, int player_index,
                                      char *out) {
  const LetterDistribution *ld = game_get_ld(game);
  const Rack *rack = player_get_rack(game_get_player(game, player_index));
  const uint16_t dist_size = rack_get_dist_size(rack);
  int n = 0;
  for (uint16_t i = 0; i < dist_size && n < RACK_SIZE; i++) {
    const int c = rack_get_letter(rack, i);
    for (int k = 0; k < c && n < RACK_SIZE; k++) {
      out[n++] = ld->ld_ml_to_hl[i][0];
    }
  }
  out[n] = '\0';
}

// ---- Slice 2: K-way fork DFS over the empty-board cycle subtree ----
//
// At a fork point (cycle-alive empty-board turn, bot's current rack is
// is_pass=1, turn ∈ {3,4,5}), the DFS enumerates K=3 actions {pass,
// best-exchange, best-play}, plays each with full state save/restore, and
// recurses to game-end. Each leaf branch emits its captured eb_snaps with
// the leaf's eventual_outcome.
//
// Subset fan-out at turn 5 (no plays) and turn 6 is deferred to slice 2b.

// Returns canonical rack string for player on turn into out (>= RACK_SIZE+2).
static void eb_canonical_rack(const Game *game, int player_index, char *out) {
  const LetterDistribution *ld = game_get_ld(game);
  const Rack *rack = player_get_rack(game_get_player(game, player_index));
  const uint16_t dist_size = rack_get_dist_size(rack);
  int n = 0;
  for (uint16_t i = 1; i < dist_size && n < RACK_SIZE; i++) {
    const int c = rack_get_letter(rack, i);
    for (int k = 0; k < c && n < RACK_SIZE; k++) {
      out[n++] = ld->ld_ml_to_hl[i][0];
    }
  }
  const int nblanks = rack_get_letter(rack, 0);
  for (int k = 0; k < nblanks && n < RACK_SIZE; k++) {
    out[n++] = '?';
  }
  out[n] = '\0';
}

// Render a Rack's tile multiset to a canonical sorted-letters-then-blanks
// string (matches eb_canonical_rack format). Used for fan-out dedup on
// (action_type, score, leave).
static void eb_render_leave(const Rack *leave, const LetterDistribution *ld,
                            char *out, size_t cap) {
  const uint16_t dist_size = rack_get_dist_size(leave);
  size_t n = 0;
  for (uint16_t i = 1; i < dist_size && n + 1 < cap; i++) {
    const int c = rack_get_letter(leave, i);
    for (int k = 0; k < c && n + 1 < cap; k++) {
      out[n++] = ld->ld_ml_to_hl[i][0];
    }
  }
  const int nblanks = rack_get_letter(leave, 0);
  for (int k = 0; k < nblanks && n + 1 < cap; k++) {
    out[n++] = '?';
  }
  out[n] = '\0';
}

// Save/restore wrapper for eb_active per-runner state that lives outside
// game state (snap stack offsets and per-player action history buffers).
typedef struct EbMetaSave {
  int n_snaps;
  int actions_p0_off;
  int actions_p1_off;
  char actions_p0[96];
  char actions_p1[96];
  bool pass_cycle_abandoned;
  int pass_cycle_n_moves;
  int turn_number;
  int divergence_turn;
  int last_divergence_turn;
  int n_divergences;
} EbMetaSave;

static void eb_meta_save(const GameRunner *gr, EbMetaSave *s) {
  s->n_snaps = gr->eb_n_snaps;
  s->actions_p0_off = gr->eb_actions_p0_off;
  s->actions_p1_off = gr->eb_actions_p1_off;
  memcpy(s->actions_p0, gr->eb_actions_p0, sizeof(s->actions_p0));
  memcpy(s->actions_p1, gr->eb_actions_p1, sizeof(s->actions_p1));
  s->pass_cycle_abandoned = gr->pass_cycle_abandoned;
  s->pass_cycle_n_moves = gr->pass_cycle_n_moves;
  s->turn_number = gr->turn_number;
  s->divergence_turn = gr->eb_divergence_turn;
  s->last_divergence_turn = gr->eb_last_divergence_turn;
  s->n_divergences = gr->eb_n_divergences;
}

static void eb_meta_restore(GameRunner *gr, const EbMetaSave *s) {
  gr->eb_n_snaps = s->n_snaps;
  gr->eb_actions_p0_off = s->actions_p0_off;
  gr->eb_actions_p1_off = s->actions_p1_off;
  memcpy(gr->eb_actions_p0, s->actions_p0, sizeof(s->actions_p0));
  memcpy(gr->eb_actions_p1, s->actions_p1, sizeof(s->actions_p1));
  gr->pass_cycle_abandoned = s->pass_cycle_abandoned;
  gr->pass_cycle_n_moves = s->pass_cycle_n_moves;
  gr->turn_number = s->turn_number;
  gr->eb_divergence_turn = s->divergence_turn;
  gr->eb_last_divergence_turn = s->last_divergence_turn;
  gr->eb_n_divergences = s->n_divergences;
}

// After natural slots are populated, query the force_table for active
// targets and append matching moves as ADDITIONAL DFS slots. Each appended
// slot has its eb_force_target_for_slot[] set so the per-emit decrement
// in eb_emit_leaf can credit the target's deficit.
//
// Per move we attach AT MOST ONE target (first match by priority); each
// game's DFS thus contributes one credit per chosen forced slot. Multiple
// active targets may match the same move — only one is credited (and the
// other targets must wait for a different game). This avoids over-counting.
//
// The per-emit credit only fires for snaps EMITTED by the natural-post-Tk
// filter; forced slots at turn k always emit their k-row (last_div=k <= k),
// so each forced slot in a leaf's path produces exactly one credit.
__attribute__((unused))
static int eb_append_force_target_slots(AutoplayWorker *w, GameRunner *gr,
                                         MoveList *ml, int n_moves,
                                         int max_slot) {
  ForceTable *ft = w->shared_data->force_table;
  if (!ft || !w->force_leaves || n_moves == 0) return max_slot;
  Game *game = gr->game;
  // Force-table cell diff ranges are computed from the bag=93 opener
  // aggregate (cur_diff_pre = 0; recorded diff = score). At T6 of K-way
  // branched paths where T2-T5 included non-pass plays, the board has
  // tiles and cur_diff != 0, so eff_diff = cur_diff + score never falls
  // in the cell's narrow range. Only fire force-table at the all-pass
  // (board-empty) leaf so the cell ranges align with the opener convention.
  if (board_get_tiles_played(game_get_board(game)) > 0) {
    return max_slot;
  }
  const int bag_count = bag_get_letters(game_get_bag(game)) + (RACK_SIZE);
  int target_count = 0;
  ForceTarget **targets = force_table_lookup(ft, bag_count, &target_count);
  if (target_count == 0) return max_slot;
  bool any_active = false;
  for (int i = 0; i < target_count; i++) {
    if (targets[i]->deficit > 0) { any_active = true; break; }
  }
  if (!any_active) return max_slot;
  (void)targets;

  // Rack-level early reject: compute the player's rack bitmap once and
  // check whether ANY active target's required-leave bitmap is a subset
  // of the rack. If no target is reachable from this rack, the per-move
  // get_leave_for_move scan is pure waste.
  const int p_idx_pre =
      game_get_player_on_turn_index(game);
  const Rack *p_rack =
      player_get_rack(game_get_player(game, p_idx_pre));
  uint32_t rack_bm = 0;
  for (uint16_t i = 0; i < p_rack->dist_size && i < 32; i++) {
    if (p_rack->array[i] > 0) rack_bm |= ((uint32_t)1) << i;
  }
  bool any_reachable = false;
  for (int b_len = 0; b_len < 8 && !any_reachable; b_len++) {
    for (int b_ex = 0; b_ex < 2 && !any_reachable; b_ex++) {
      int bc = 0;
      ForceTargetSlot *bsl = force_table_lookup_slots_by_shape(
          ft, bag_count, b_len, b_ex, &bc);
      uint32_t *bbm = force_table_lookup_bitmaps_by_shape(
          ft, bag_count, b_len, b_ex);
      if (!bsl || !bbm) continue;
      for (int t = 0; t < bc; t++) {
        if (bsl[t].deficit <= 0) continue;
        if ((rack_bm & bbm[t]) == bbm[t]) { any_reachable = true; break; }
      }
    }
  }
  if (!any_reachable) return max_slot;

  // Compute leaves + bitmaps for every move (mirrors try_forced_move).
  const LetterDistribution *ld = game_get_ld(game);
  const uint16_t ld_size = ld_get_size(ld);
  Rack *leaves = w->force_leaves;
  if (n_moves > w->force_leaves_capacity) n_moves = w->force_leaves_capacity;
  uint32_t *leave_bitmaps = w->force_leave_bitmaps;
  for (int m = 0; m < n_moves; m++) {
    rack_set_dist_size(&leaves[m], ld_size);
    Move *move = move_list_get_move(ml, m);
    get_leave_for_move(move, game, &leaves[m]);
    uint32_t bm = 0;
    for (uint16_t i = 0; i < leaves[m].dist_size && i < 32; i++) {
      if (leaves[m].array[i] > 0) bm |= ((uint32_t)1) << i;
    }
    leave_bitmaps[m] = bm;
  }

  const int p_idx = game_get_player_on_turn_index(game);
  const int my_score =
      equity_to_int(player_get_score(game_get_player(game, p_idx)));
  const int opp_score =
      equity_to_int(player_get_score(game_get_player(game, 1 - p_idx)));
  const int cur_diff = my_score - opp_score;

  // Match in PAIR-then-TILE-then-STRATUM priority order ACROSS all moves
  // (mirrors try_forced_move's outer-loop priority). This guarantees rare-
  // pair targets get first dibs on the limited slot budget; common stratum
  // matches don't crowd them out by virtue of appearing earlier in the
  // equity-sorted move list.
  int slot = max_slot + 1;
  // Per-move scratch buffers for the priority-first-then-move loop. Sized
  // to the same cap as force_leaves; capped here just defensively so the
  // stack doesn't blow up if the caller ever exceeds the cap.
  enum { PRIORITY_LOOP_CAP = 32768 };
  if (n_moves > PRIORITY_LOOP_CAP) n_moves = PRIORITY_LOOP_CAP;
  static _Thread_local bool used_move[PRIORITY_LOOP_CAP];
  static _Thread_local int8_t move_type_cache[PRIORITY_LOOP_CAP];
  for (int i = 0; i < n_moves; i++) {
    used_move[i] = false;
    move_type_cache[i] = -1;
  }

  // Outer loop: iterate priorities so the slot order still favors
  // PAIR-matching moves first, then TILE, then STRATUM. The per-priority
  // scan only checks for ANY match at that priority — once a move is
  // assigned to a slot, a second scan collects ALL matches (across all
  // priorities) into the slot's multi-target list for game-end credit.
  for (int priority = FORCE_TARGET_PAIR;
       priority >= FORCE_TARGET_STRATUM && slot < EB_MAX_ACTIONS; priority--) {
    for (int m = 0; m < n_moves && slot < EB_MAX_ACTIONS; m++) {
      if (used_move[m]) continue;
      Move *move = move_list_get_move(ml, m);
      const int score = equity_to_int(move_get_score(move));
      const bool is_exch = (score == 0);
      const int leave_len = (int)leaves[m].number_of_letters;
      if (leave_len < 0 || leave_len >= 8) continue;
      int bucket_count = 0;
      ForceTargetSlot *bucket_slots = force_table_lookup_slots_by_shape(
          ft, bag_count, leave_len, is_exch ? 1 : 0, &bucket_count);
      uint32_t *bitmaps = force_table_lookup_bitmaps_by_shape(
          ft, bag_count, leave_len, is_exch ? 1 : 0);
      if (bucket_count == 0 || bitmaps == NULL) continue;
      const uint32_t leave_bm = leave_bitmaps[m];
      const int eff_diff = cur_diff + score;
      // Inline closure: does slot[t] match the move at the requested kind?
      // (Returns true only when fs->kind matches the kind argument; for
      // the gating scan pass kind=priority; for the collect-all pass
      // pass kind=-1 to accept any kind.)
      bool gate_matched = false;
      for (int t = 0; t < bucket_count; t++) {
        const uint32_t req = bitmaps[t];
        if ((leave_bm & req) != req) continue;
        ForceTargetSlot *fs = &bucket_slots[t];
        if (fs->deficit <= 0 || (int)fs->kind != priority) continue;
        if (eff_diff < fs->diff_min || eff_diff > fs->diff_max) continue;
        if (fs->subleave_count == 2 &&
            fs->subleave_mls[0] == fs->subleave_mls[1] &&
            leaves[m].array[fs->subleave_mls[0]] < 2) continue;
        if (fs->leave_type != LEAVE_TYPE_ALL) {  // typed cell (L5/L6 only)
          if (move_type_cache[m] < 0) {
            move_type_cache[m] = (int8_t)force_classify_leave(&leaves[m], ld);
          }
          if ((LeaveType)move_type_cache[m] != (LeaveType)fs->leave_type)
            continue;
        }
        gate_matched = true;
        break;
      }
      if (!gate_matched) continue;
      // Collect ALL matches for this move (across PAIR/TILE/STRATUM kinds)
      // into the slot's target list. Same predicate set, just no per-kind
      // filter. Cap at EB_MAX_LEAVE_TARGETS_PER_MOVE; in practice a single
      // play matches at most ~15-25 leave cells (tiles + pairs in leave +
      // optional stratum cell).
      uint8_t n_matches = 0;
      for (int t = 0;
           t < bucket_count && n_matches < EB_MAX_LEAVE_TARGETS_PER_MOVE;
           t++) {
        const uint32_t req = bitmaps[t];
        if ((leave_bm & req) != req) continue;
        ForceTargetSlot *fs = &bucket_slots[t];
        if (fs->deficit <= 0) continue;
        if ((int)fs->kind != FORCE_TARGET_PAIR &&
            (int)fs->kind != FORCE_TARGET_TILE &&
            (int)fs->kind != FORCE_TARGET_STRATUM) {
          continue;  // skip BAG_TILE — handled separately at snap-capture
        }
        if (eff_diff < fs->diff_min || eff_diff > fs->diff_max) continue;
        if (fs->subleave_count == 2 &&
            fs->subleave_mls[0] == fs->subleave_mls[1] &&
            leaves[m].array[fs->subleave_mls[0]] < 2) continue;
        if (fs->leave_type != LEAVE_TYPE_ALL) {  // typed cell (L5/L6 only)
          if (move_type_cache[m] < 0) {
            move_type_cache[m] = (int8_t)force_classify_leave(&leaves[m], ld);
          }
          if ((LeaveType)move_type_cache[m] != (LeaveType)fs->leave_type)
            continue;
        }
        gr->eb_force_targets_for_slot[slot][n_matches++] = fs->cold;
      }
      gr->eb_force_target_count_for_slot[slot] = n_matches;
      move_copy(gr->eb_action_buf[slot], move);
      gr->eb_action_present[slot] = true;
      used_move[m] = true;
      slot++;
    }
  }
  return slot - 1;
}

// Enumerate the action set for the current decision into gr->eb_action_buf.
// Populated slots are flagged in gr->eb_action_present; returns the highest
// populated slot index + 1 (so callers iterate 0..N-1 and check the flag),
// or 0 if not branchable.
//
// Annotate already-populated subset_mode slots with their matching
// force-target so eb_emit_leaf can credit the deficit. Mirrors the
// PAIR-then-TILE-then-STRATUM priority order of eb_append_force_target_slots
// but operates on slots (not on the full move list), since subset_mode
// already enumerated every distinct (action_type, score, leave) action.
// Each slot is matched at most once; later slots aren't displaced.
static void eb_annotate_force_targets_to_slots(AutoplayWorker *w,
                                               GameRunner *gr, int max_slot) {
  ForceTable *ft = w->shared_data->force_table;
  if (!ft) return;
  Game *game = gr->game;
  // Same all-pass-leaf restriction as eb_append_force_target_slots: cell
  // diff ranges are bag=93 opener-derived, only valid when board is empty.
  if (board_get_tiles_played(game_get_board(game)) > 0) return;
  const int bag_count = bag_get_letters(game_get_bag(game)) + (RACK_SIZE);
  int target_count = 0;
  ForceTarget **targets = force_table_lookup(ft, bag_count, &target_count);
  if (target_count == 0) return;
  bool any_active = false;
  for (int i = 0; i < target_count; i++) {
    if (targets[i]->deficit > 0) { any_active = true; break; }
  }
  if (!any_active) return;
  (void)targets;

  const LetterDistribution *ld = game_get_ld(game);
  Rack leave;
  rack_set_dist_size(&leave, ld_get_size(ld));

  const int p_idx = game_get_player_on_turn_index(game);
  const int my_score =
      equity_to_int(player_get_score(game_get_player(game, p_idx)));
  const int opp_score =
      equity_to_int(player_get_score(game_get_player(game, 1 - p_idx)));
  const int cur_diff = my_score - opp_score;

  bool used_slot[EB_MAX_ACTIONS] = {false};
  for (int priority = FORCE_TARGET_PAIR;
       priority >= FORCE_TARGET_STRATUM; priority--) {
    for (int s = 1; s <= max_slot; s++) {
      if (used_slot[s] || !gr->eb_action_present[s]) continue;
      Move *mv = gr->eb_action_buf[s];
      const game_event_t mt = move_get_type(mv);
      if (mt != GAME_EVENT_TILE_PLACEMENT_MOVE && mt != GAME_EVENT_EXCHANGE) {
        continue;  // pass slot — never a force-target match
      }
      rack_reset(&leave);
      get_leave_for_move(mv, game, &leave);
      const int leave_len = (int)leave.number_of_letters;
      if (leave_len < 0 || leave_len >= 8) continue;
      const int score = equity_to_int(move_get_score(mv));
      const bool is_exch = (mt == GAME_EVENT_EXCHANGE);
      uint32_t leave_bm = 0;
      for (uint16_t i = 0; i < leave.dist_size && i < 32; i++) {
        if (leave.array[i] > 0) leave_bm |= ((uint32_t)1) << i;
      }
      int bucket_count = 0;
      ForceTargetSlot *bucket_slots = force_table_lookup_slots_by_shape(
          ft, bag_count, leave_len, is_exch ? 1 : 0, &bucket_count);
      uint32_t *bitmaps = force_table_lookup_bitmaps_by_shape(
          ft, bag_count, leave_len, is_exch ? 1 : 0);
      if (bucket_count == 0 || bitmaps == NULL) continue;
      // Gating scan: does this slot match ANY target at the current priority?
      bool gate_matched = false;
      const int eff_diff = cur_diff + score;
      // BUG: must be plain int, not LeaveType. clang treats LeaveType as
      // unsigned for the `< 0` comparison, so `(LeaveType)-1 < 0` is
      // false and force_classify_leave is never called — leaves
      // cached_leave_type at its sentinel, which then fails the type
      // check against every cell's leave_type, silently rejecting ALL
      // length>=3 force-table cells.
      int cached_leave_type = -1;
      if (leave_len >= 3 && priority >= 0 && priority <= 3) {
        atomic_fetch_add_explicit(&g_eb_l3p_gate_iter_by_prio[priority], 1,
                                   memory_order_relaxed);
      }
      for (int t = 0; t < bucket_count; t++) {
        const uint32_t req = bitmaps[t];
        if ((leave_bm & req) != req) continue;
        ForceTargetSlot *fs = &bucket_slots[t];
        if (fs->deficit <= 0 || (int)fs->kind != priority) continue;
        if (eff_diff < fs->diff_min || eff_diff > fs->diff_max) continue;
        if (fs->subleave_count == 2 &&
            fs->subleave_mls[0] == fs->subleave_mls[1] &&
            leave.array[fs->subleave_mls[0]] < 2) continue;
        if (fs->leave_type != LEAVE_TYPE_ALL) {  // typed cell (L5/L6 only)
          if (cached_leave_type < 0)
            cached_leave_type = force_classify_leave(&leave, ld);
          if ((LeaveType)cached_leave_type != (LeaveType)fs->leave_type)
            continue;
        }
        gate_matched = true;
        break;
      }
      if (gate_matched && leave_len >= 3 && priority >= 0 && priority <= 3) {
        atomic_fetch_add_explicit(&g_eb_l3p_gate_match_by_prio[priority], 1,
                                   memory_order_relaxed);
      }
      if (!gate_matched) continue;
      // Collect ALL matches for this slot's move (across all leave kinds)
      // for game-end credit. Mirrors eb_append_force_target_slots's
      // multi-credit collection.
      uint8_t n_matches = 0;
      for (int t = 0;
           t < bucket_count && n_matches < EB_MAX_LEAVE_TARGETS_PER_MOVE;
           t++) {
        const uint32_t req = bitmaps[t];
        if ((leave_bm & req) != req) continue;
        ForceTargetSlot *fs = &bucket_slots[t];
        // Diagnostic: count every STRATUM slot SEEN at this position,
        // before any further predicate filtering.
        if ((int)fs->kind == FORCE_TARGET_STRATUM) {
          int ll = fs->leave_length;
          if (ll < 0) ll = 0;
          if (ll > 5) ll = 5;
          atomic_fetch_add_explicit(&g_eb_stratum_seen_by_len[ll], 1,
                                     memory_order_relaxed);
        }
        if (fs->deficit <= 0) continue;
        if ((int)fs->kind != FORCE_TARGET_PAIR &&
            (int)fs->kind != FORCE_TARGET_TILE &&
            (int)fs->kind != FORCE_TARGET_STRATUM) continue;
        if (eff_diff < fs->diff_min || eff_diff > fs->diff_max) continue;
        if (fs->subleave_count == 2 &&
            fs->subleave_mls[0] == fs->subleave_mls[1] &&
            leave.array[fs->subleave_mls[0]] < 2) continue;
        if (fs->leave_type != LEAVE_TYPE_ALL) {  // typed cell (L5/L6 only)
          atomic_fetch_add_explicit(&g_eb_l3plus_type_check_hit, 1,
                                     memory_order_relaxed);
          if (cached_leave_type < 0)
            cached_leave_type = force_classify_leave(&leave, ld);
          if ((LeaveType)cached_leave_type != (LeaveType)fs->leave_type)
            continue;
          atomic_fetch_add_explicit(&g_eb_l3plus_type_check_passed, 1,
                                     memory_order_relaxed);
        }
        gr->eb_force_targets_for_slot[s][n_matches++] = fs->cold;
        atomic_fetch_add_explicit(&g_eb_annotate_cells_added, 1,
                                   memory_order_relaxed);
        if ((int)fs->kind == FORCE_TARGET_STRATUM) {
          int ll = fs->leave_length;
          if (ll < 0) ll = 0;
          if (ll > 5) ll = 5;
          atomic_fetch_add_explicit(&g_eb_annot_stratum_by_len[ll], 1,
                                     memory_order_relaxed);
        }
      }
      gr->eb_force_target_count_for_slot[s] = n_matches;
      used_slot[s] = true;
    }
  }
}

// Modes:
//  - turn 1: never branched
//  - turn 2: branched only on bag-random P2 half (mix_random mode)
//  - turn 3-5: always branched
//  - turn 5 (no legal plays): subset fan-out — pass (if is_pass) +
//            every distinct exch subset
//  - turn 6: always branched, full subset fan-out — pass (if is_pass) +
//            every distinct (action_type, score, leave) action (pass +
//            exch subsets + plays)
//
// Pass is included only when the current player's rack is is_pass=1; for
// non-pass racks pass is never a meaningful action and gets omitted to
// halve compute.
//
// Slot layout is STABLE across runs and across is_pass/non-is_pass racks:
//   K=3 mode:    slot 0 = pass, slot 1 = best-exch, slot 2 = best-play
//   subset mode: slot 0 = pass, slots 1..M = exch subsets,
//                slots M+1..N = distinct play (score, leave) signatures
// Empty slots (pass omitted, or no legal play, etc.) keep their index and
// the iterator skips them via the present-flag — branch_id encoding stays
// reproducible regardless of which actions a particular position offers.
static int eb_enumerate_actions(AutoplayWorker *w, GameRunner *gr) {
  // Clear presence flags first so any early return leaves a sane state.
  for (int i = 0; i < EB_MAX_ACTIONS; i++) {
    gr->eb_action_present[i] = false;
    gr->eb_force_target_count_for_slot[i] = 0;
  }
  gr->eb_natural_slot = -1;

  if (!gr->eb_active || gr->eb_n_snaps >= 6) return 0;
  if (board_get_tiles_played(game_get_board(gr->game)) > 0) return 0;
  const int turn = gr->eb_n_snaps + 1;
  const int target_turn = w->shared_data->eb_target_turn;
  const EbTurnRole role = eb_classify_turn(target_turn, turn);
  // REC_PRE and POST never fork — natural-play path drives the move (force
  // pass for REC_PRE via the role-driven force block; HastyBot for POST).
  if (role == EB_ROLE_REC_PRE || role == EB_ROLE_POST) return 0;
  // MAGPIE_EB_NATURAL: no fork before the target -- the opponent plays its own
  // policy (no forced pass / static-equity exchange branches).
  if (w->eb_natural && role != EB_ROLE_TARGET) return 0;

  const int p_idx = game_get_player_on_turn_index(gr->game);
  char canon[RACK_SIZE + 2] = {0};
  eb_canonical_rack(gr->game, p_idx, canon);
  const bool is_pass_rack =
      pass_cycle_lookup_is_pass(w->shared_data->pass_cycle_table, canon) == 1;

  MoveList *ml = w->eb_move_list;
  const MoveGenArgs gen_args = {
      .game = gr->game,
      .move_list = ml,
      .move_record_type = MOVE_RECORD_ALL,
      .move_sort_type = MOVE_SORT_EQUITY,
      .override_kwg = NULL,
      .eq_margin_movegen = 0,
      .target_equity = EQUITY_MAX_VALUE,
      .tiles_played_bv = NULL,
      .initial_tiles_bv = 0};
  atomic_fetch_add_explicit(&g_eb_dfs_movegen_calls, 1,
                            memory_order_relaxed);
  generate_moves(&gen_args);
  const int n_moves = move_list_get_count(ml);
  move_list_sort_moves(ml);

  const LetterDistribution *ld = game_get_ld(gr->game);
  const uint16_t ld_size = ld_get_size(ld);
  int max_slot = -1;
  int play_slot = -1;  // populated slot index of the best-play action

  // Blank-exchange trace stage 1: count exchange moves straight from
  // generate_moves, and how many throw a blank (thrown tile == ml 0).
  if (role == EB_ROLE_TARGET) {
    for (int m = 0; m < n_moves; m++) {
      const Move *mv = move_list_get_move(ml, m);
      if (move_get_type(mv) != GAME_EVENT_EXCHANGE) continue;
      atomic_fetch_add_explicit(&g_eb_exch_gen, 1, memory_order_relaxed);
      const int tl = move_get_tiles_length(mv);
      for (int i = 0; i < tl; i++) {
        if (move_get_tile(mv, i) == BLANK_MACHINE_LETTER) {
          atomic_fetch_add_explicit(&g_eb_exch_genbk, 1, memory_order_relaxed);
          break;
        }
      }
    }
  }

  if (role == EB_ROLE_TARGET) {
    // Full fan-out: pass + every distinct (action_type, score, leave) action.
    // Blank-letter equivalents (MANE/SANE/CANE — same score and leave,
    // different blank assignment) collapse to one slot. Empirical max across
    // all 3.2M valid racks is 294 slots (1 pass + 127 exch + 166 play).
    bool has_play = false;
    for (int m = 0; m < n_moves; m++) {
      if (move_get_type(move_list_get_move(ml, m)) ==
          GAME_EVENT_TILE_PLACEMENT_MOVE) {
        has_play = true;
        break;
      }
    }
    move_set_as_pass(gr->eb_action_buf[0]);
    gr->eb_action_present[0] = true;
    max_slot = 0;
    Rack tmp_leave;
    rack_set_dist_size(&tmp_leave, ld_size);
    enum { SIG_LEN = 16 };
    static _Thread_local char slot_sig[EB_MAX_ACTIONS][SIG_LEN];
    int n_sigs = 0;
    int slot = 1;

    // Targeted-play fanout: build a set of sigs that the play_index
    // says are deficit-rich for this rack at the current threshold.
    // Plays whose sig is in this set are added to the fanout in
    // addition to all exchanges + the top-equity play. Plays not in
    // the set (and not top-equity) are skipped — that's the savings.
    enum { MAX_TARGETED = 32 };
    static _Thread_local char targeted_sig[MAX_TARGETED][SIG_LEN];
    int n_targeted = 0;
    bool targeted_filter_active = false;
    if (w->shared_data->play_index != NULL && gr->eb_target_rack_id >= 0) {
      const PlayIndex *pi = w->shared_data->play_index;
      const ForceTable *ft = w->shared_data->force_table;
      // Linear threshold decay: 0.01 at completion=0, 0.0 at completion=1.
      double thr = 0.01;
      if (ft && w->shared_data->initial_total_deficit > 0) {
        const int64_t cur = force_table_total_remaining(ft);
        double comp = 1.0 - ((double)cur /
                             (double)w->shared_data->initial_total_deficit);
        if (comp < 0.0) comp = 0.0;
        if (comp > 1.0) comp = 1.0;
        thr = 0.01 * (1.0 - comp);
      }
      uint32_t pids[MAX_TARGETED];
      int npicked = play_index_pick_targeted_plays(
          pi, (uint32_t)gr->eb_target_rack_id, thr, MAX_TARGETED, pids);
      for (int t = 0; t < npicked && n_targeted < MAX_TARGETED; t++) {
        PlayRecord pr;
        if (!play_index_get_play(pi, pids[t], &pr)) continue;
        if (pr.action_kind != 2) continue;  // play moves only
        char leave_buf[RACK_SIZE + 2] = {0};
        int ll = (pr.leave_len < RACK_SIZE) ? pr.leave_len : RACK_SIZE;
        memcpy(leave_buf, pr.leave_str, ll);
        snprintf(targeted_sig[n_targeted], SIG_LEN, "P%d|%s",
                 pr.score, leave_buf);
        n_targeted++;
      }
      // Force-include the play picked by play_index_pick_starved_rack.
      // pick_targeted_plays uses score_play's sum-of-cell_priority
      // ranking, which at N=100 can drop a play covering a high-target
      // stuck cell (low priority differential under the [0.5, 1.0]
      // floor) below plays covering many small-deficit cells. Inserting
      // the picked sig directly guarantees the scheduler's intent
      // reaches the fanout. Pass/exchange targets are already in the
      // fanout unconditionally, so we only handle action_kind==2.
      if (gr->eb_target_play_id >= 0 && n_targeted < MAX_TARGETED) {
        PlayRecord pr;
        if (play_index_get_play(pi, (uint32_t)gr->eb_target_play_id,
                                &pr) && pr.action_kind == 2) {
          char leave_buf[RACK_SIZE + 2] = {0};
          int ll = (pr.leave_len < RACK_SIZE) ? pr.leave_len : RACK_SIZE;
          memcpy(leave_buf, pr.leave_str, ll);
          char tsig[SIG_LEN];
          snprintf(tsig, SIG_LEN, "P%d|%s", pr.score, leave_buf);
          bool dup = false;
          for (int t = 0; t < n_targeted; t++) {
            if (strcmp(targeted_sig[t], tsig) == 0) { dup = true; break; }
          }
          if (!dup) {
            memcpy(targeted_sig[n_targeted++], tsig, SIG_LEN);
          }
        }
      }
      targeted_filter_active = true;
    }

    for (int phase = 0; phase < 2 && slot < EB_MAX_ACTIONS; phase++) {
      const game_event_t kind = (phase == 0)
          ? GAME_EVENT_EXCHANGE
          : GAME_EVENT_TILE_PLACEMENT_MOVE;
      if (kind == GAME_EVENT_TILE_PLACEMENT_MOVE && !has_play) continue;
      bool first_play_added = false;
      for (int m = 0; m < n_moves && slot < EB_MAX_ACTIONS; m++) {
        Move *cand = move_list_get_move(ml, m);
        if (move_get_type(cand) != kind) continue;
        rack_reset(&tmp_leave);
        get_leave_for_move(cand, gr->game, &tmp_leave);
        char leave_str[RACK_SIZE + 2];
        eb_render_leave(&tmp_leave, ld, leave_str, sizeof(leave_str));
        const int score = equity_to_int(move_get_score(cand));
        char sig[SIG_LEN];
        const char tc = (kind == GAME_EVENT_EXCHANGE) ? 'X' : 'P';
        snprintf(sig, sizeof(sig), "%c%d|%s", tc, score, leave_str);
        bool dup = false;
        for (int k = 0; k < n_sigs; k++) {
          if (strcmp(slot_sig[k], sig) == 0) { dup = true; break; }
        }
        // Blank-exchange trace stage 3: when a blank-throwing exchange
        // is about to be dropped as a dup, dump its thrown tiles +
        // rendered leave + sig so we can see what it collided with.
        // Capped to the first ~30 occurrences process-wide.
        if (dup && kind == GAME_EVENT_EXCHANGE) {
          int candbk = 0;
          const int ctl = move_get_tiles_length(cand);
          for (int i = 0; i < ctl; i++) {
            if (move_get_tile(cand, i) == BLANK_MACHINE_LETTER) { candbk = 1; break; }
          }
          if (candbk) {
            static _Atomic int g_eb_exch_dup_logged = 0;
            int seen = atomic_fetch_add_explicit(&g_eb_exch_dup_logged, 1,
                                                 memory_order_relaxed);
            if (seen < 30) {
              char thrown[32] = {0};
              int tn = 0;
              for (int i = 0; i < ctl && tn < 30; i++) {
                const MachineLetter t = move_get_tile(cand, i);
                thrown[tn++] = (t == BLANK_MACHINE_LETTER)
                                   ? '?' : (char)('A' + t - 1);
              }
              char rackbuf[RACK_SIZE + 2] = {0};
              eb_canonical_rack(gr->game, p_idx, rackbuf);
              fprintf(stderr,
                      "EXCHDUP: rack=%s thrown=[%s] leave='%s' sig='%s' "
                      "collides-with-existing-slot\n",
                      rackbuf, thrown, leave_str, sig);
            }
          }
        }
        if (dup) continue;
        // For TILE_PLACEMENT plays under the play_index targeted filter:
        // include only the first distinct play (top-equity) PLUS plays
        // whose sig matches the targeted set. Skip everything else.
        if (kind == GAME_EVENT_TILE_PLACEMENT_MOVE &&
            targeted_filter_active && first_play_added) {
          bool match = false;
          for (int k = 0; k < n_targeted; k++) {
            if (strcmp(targeted_sig[k], sig) == 0) { match = true; break; }
          }
          if (!match) continue;
        }
        memcpy(slot_sig[n_sigs++], sig, SIG_LEN);
        move_copy(gr->eb_action_buf[slot], cand);
        gr->eb_action_present[slot] = true;
        // Blank-exchange trace stage 2: count exchange slots that
        // survived dedup, and how many throw a blank.
        if (kind == GAME_EVENT_EXCHANGE) {
          atomic_fetch_add_explicit(&g_eb_exch_slot, 1, memory_order_relaxed);
          const int tl = move_get_tiles_length(cand);
          for (int i = 0; i < tl; i++) {
            if (move_get_tile(cand, i) == BLANK_MACHINE_LETTER) {
              atomic_fetch_add_explicit(&g_eb_exch_slotbk, 1,
                                        memory_order_relaxed);
              break;
            }
          }
        }
        if (kind == GAME_EVENT_TILE_PLACEMENT_MOVE) {
          if (play_slot < 0) play_slot = slot;
          first_play_added = true;
        }
        if (slot > max_slot) max_slot = slot;
        slot++;
      }
    }
  } else {
    // OPP_FIRST / OPP_CLOSEST → 2 slots always: pass + best-equity-exch.
    // OPP_MID → if is_pass: same 2 slots; else 0 slots (natural play forces
    //          best-equity-exch via the role-driven force block).
    if (role == EB_ROLE_OPP_MID && !is_pass_rack) return 0;
    Move *best_exch = NULL;
    for (int m = 0; m < n_moves; m++) {
      Move *cand = move_list_get_move(ml, m);
      if (move_get_type(cand) == GAME_EVENT_EXCHANGE) {
        best_exch = cand;
        break;
      }
    }
    if (best_exch == NULL) return 0;  // Can't fork with no exchange option.
    move_set_as_pass(gr->eb_action_buf[0]);
    gr->eb_action_present[0] = true;
    move_copy(gr->eb_action_buf[1], best_exch);
    gr->eb_action_present[1] = true;
    max_slot = 1;
  }

  // Natural-slot scan — only meaningful at the TARGET turn (where the
  // divergence filter and snap recording need it). For OPP_* turns we don't
  // record, so natural_slot stays -1.
  if (role == EB_ROLE_TARGET && max_slot >= 0) {
    if (is_pass_rack) {
      gr->eb_natural_slot = 0;
    } else {
      for (int m = 0; m < n_moves && gr->eb_natural_slot < 0; m++) {
        Move *cand = move_list_get_move(ml, m);
        const game_event_t mt = move_get_type(cand);
        if (mt == GAME_EVENT_TILE_PLACEMENT_MOVE) {
          if (play_slot >= 0) gr->eb_natural_slot = play_slot;
          break;
        }
        if (mt == GAME_EVENT_EXCHANGE) {
          const int nt_cand = move_get_tiles_played(cand);
          for (int s = 1; s <= max_slot; s++) {
            if (!gr->eb_action_present[s]) continue;
            Move *slot_mv = gr->eb_action_buf[s];
            if (move_get_type(slot_mv) != GAME_EVENT_EXCHANGE) continue;
            if (move_get_tiles_played(slot_mv) != nt_cand) continue;
            uint8_t cnt_a[MAX_ALPHABET_SIZE] = {0};
            uint8_t cnt_b[MAX_ALPHABET_SIZE] = {0};
            for (int i = 0; i < nt_cand; i++) {
              cnt_a[move_get_tile(cand, i)]++;
              cnt_b[move_get_tile(slot_mv, i)]++;
            }
            if (memcmp(cnt_a, cnt_b, sizeof(cnt_a)) == 0) {
              gr->eb_natural_slot = s;
              break;
            }
          }
        }
      }
    }
  }

  // Force-table annotation: at TARGET, match populated slots to active
  // force-targets so eb_emit_leaf can credit deficits. Force-table fires
  // implicitly at the target turn whenever a force_table is loaded.
  if (role == EB_ROLE_TARGET && w->shared_data->force_table != NULL) {
    eb_annotate_force_targets_to_slots(w, gr, max_slot);
  }

  // Exchange gate (2026-10-22, MAGPIE_EB_EXCH_GATE, default ON; "0" = off):
  // like plays, an exchange is branched only while it still feeds a cell the
  // force table needs (its stratum, or a kept tile / pair at that keep length,
  // any of them with deficit). The best-equity exchange (first exchange slot:
  // ml is equity-sorted and exchanges fill first) and the natural move always
  // stay. Before this every distinct exchange of every rack was played out
  // (~590 of ~650 branches a game), long after the exchange cells were full:
  // bag 93 T6 v3 wrote 166 GB of exchange rows vs 1.7 GB of plays.
  if (role == EB_ROLE_TARGET && w->shared_data->force_table != NULL) {
    static int exch_gate = -1;   // benign race: every thread reads the same env
    if (exch_gate < 0) {
      const char *e = getenv("MAGPIE_EB_EXCH_GATE");
      exch_gate = (e && e[0] == '0') ? 0 : 1;
    }
    if (exch_gate) {
      bool best_exch_seen = false;
      for (int s = 1; s <= max_slot; s++) {
        if (!gr->eb_action_present[s] ||
            move_get_type(gr->eb_action_buf[s]) != GAME_EVENT_EXCHANGE)
          continue;
        if (!best_exch_seen) {
          best_exch_seen = true;
          continue;
        }
        if (s == gr->eb_natural_slot ||
            gr->eb_force_target_count_for_slot[s] > 0)
          continue;
        gr->eb_action_present[s] = false;
        atomic_fetch_add_explicit(&g_eb_exch_gated, 1, memory_order_relaxed);
      }
    }
  }

  // Need at least 2 populated slots for the fork to be meaningful.
  int populated = 0;
  for (int i = 0; i <= max_slot; i++) {
    if (gr->eb_action_present[i]) populated++;
  }
  if (role == EB_ROLE_TARGET) {
    atomic_fetch_add_explicit(&g_eb_target_fanout_total, (uint64_t)populated,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&g_eb_target_fanout_count, 1,
                              memory_order_relaxed);
  }
  return populated >= 2 ? max_slot + 1 : 0;
}

// Emit captured eb_snaps for this leaf branch with its eventual_outcome.
// MAGPIE_EB_NATURAL (N8): true the FIRST time (cell, oc) is credited at the
// current natural position (oc: 0 loss, 1 tie, 2 win, 3 count-only cell), so a
// cell's W / L counts distinct natural positions whatever K and the fan-out.
// The set is emptied in eb_nat_target. Half full -> refuse (counted).
static bool eb_nat_credit_once(GameRunner *gr, const void *cell, int oc) {
  if (gr->eb_nat_cred_n >= EB_NAT_CRED_SLOTS / 2) {
    atomic_fetch_add_explicit(&g_eb_nat_cred_full, 1, memory_order_relaxed);
    return false;
  }
  const uintptr_t key = (uintptr_t)cell | (uintptr_t)(oc & 3);
  size_t i = (size_t)(((uint64_t)key * 0x9e3779b97f4a7c15ULL) >> 50) &
             (EB_NAT_CRED_SLOTS - 1);
  while (gr->eb_nat_cred_key[i] != 0) {
    if (gr->eb_nat_cred_key[i] == key) return false;
    i = (i + 1) & (EB_NAT_CRED_SLOTS - 1);
  }
  gr->eb_nat_cred_key[i] = key;
  gr->eb_nat_cred_used[gr->eb_nat_cred_n++] = (int)i;
  return true;
}

static void eb_emit_leaf(AutoplayWorker *w, GameRunner *gr, uint64_t branch_id) {
  EmptyBoardRecorder *ebr = w->shared_data->empty_board_recorder;
  EmptyBoardStrataRecorder *ebs = w->shared_data->empty_board_strata_recorder;
  if ((!ebr && !ebs) || gr->eb_n_snaps == 0) return;
  atomic_fetch_add_explicit(&g_eb_leaves_emitted, 1, memory_order_relaxed);
  // Single-target-turn recording: emit one row at the target snap only.
  // Pre-target snaps are pass-cycle plumbing; post-target turns play
  // naturally with no fork (so the natural-post-Tk filter is trivially
  // satisfied for the target snap).
  const int target_turn = w->shared_data->eb_target_turn;
  const int idx = target_turn - 1;
  if (idx < 0 || idx >= gr->eb_n_snaps) return;
  const int s0 =
      equity_to_int(player_get_score(game_get_player(gr->game, 0)));
  const int s1 =
      equity_to_int(player_get_score(game_get_player(gr->game, 1)));
  const int p = gr->eb_snaps[idx].player_on_turn;
  const int my = (p == 0) ? s0 : s1;
  const int opp = (p == 0) ? s1 : s0;
  const int outcome = my > opp ? 2 : (my == opp ? 1 : 0);
  empty_board_recorder_write(
      ebr, gr->game_number, branch_id,
      gr->eb_snaps[idx].turn_on_empty_board, gr->eb_snaps[idx].rack,
      gr->eb_snaps[idx].opp_history, gr->eb_snaps[idx].action_kind,
      gr->eb_snaps[idx].action_repr, gr->eb_snaps[idx].action_size,
      gr->eb_snaps[idx].leave, outcome, gr->eb_p2_rack_source,
      gr->eb_snaps[idx].natural_slot);
  empty_board_strata_write(
      ebs, gr->game_number,
      branch_id, gr->eb_snaps[idx].turn_on_empty_board, gr->eb_snaps[idx].rack,
      gr->eb_snaps[idx].opp_history, gr->eb_snaps[idx].action_kind,
      gr->eb_snaps[idx].action_repr, gr->eb_snaps[idx].action_size,
      gr->eb_snaps[idx].leave, outcome, gr->eb_p2_rack_source,
      gr->eb_snaps[idx].natural_slot, gr->eb_snaps[idx].move_score,
      gr->eb_divergence_turn, gr->eb_p1_rack_source,
      gr->eb_p1_force_kind, gr->eb_p2_force_kind);

  if (w->eb_final_out_fd >= 0) {
    // pair_id,branch_id,turn,kind,mover_final_rack,opp_final_rack,mover_score,
    // opp_score,end_reason -- racks canonical like the snap (A..Z then '?').
    char fr[2][RACK_SIZE + 1];
    const LetterDistribution *ld_f = game_get_ld(gr->game);
    for (int s = 0; s < 2; s++) {
      const Rack *rk = player_get_rack(game_get_player(gr->game, s == 0 ? p : 1 - p));
      int rn = 0;
      const uint16_t ds = rack_get_dist_size(rk);
      for (uint16_t i = 1; i < ds && rn < RACK_SIZE; i++) {
        for (int k = 0; k < rack_get_letter(rk, i) && rn < RACK_SIZE; k++) {
          fr[s][rn++] = ld_f->ld_ml_to_hl[i][0];
        }
      }
      for (int k = 0; k < rack_get_letter(rk, 0) && rn < RACK_SIZE; k++) {
        fr[s][rn++] = '?';
      }
      fr[s][rn] = '\0';
    }
    char line[200];
    // MAGPIE_EB_NATURAL appends: k (mover rack index at this natural position),
    // injection category (-1 natural rack), opponent's rack at the target.
    const int n =
        w->eb_natural
            ? snprintf(line, sizeof(line), "%llu,%llu,%d,%d,%s,%s,%d,%d,%d,%d,%d,%s\n",
                       (unsigned long long)gr->game_number,
                       (unsigned long long)branch_id,
                       gr->eb_snaps[idx].turn_on_empty_board,
                       gr->eb_snaps[idx].action_kind, fr[0], fr[1], my, opp,
                       (int)game_get_game_end_reason(gr->game), gr->eb_nat_k,
                       gr->eb_nat_cat, gr->eb_nat_opp_rack)
            : snprintf(line, sizeof(line), "%llu,%llu,%d,%d,%s,%s,%d,%d,%d\n",
                       (unsigned long long)gr->game_number,
                       (unsigned long long)branch_id,
                       gr->eb_snaps[idx].turn_on_empty_board,
                       gr->eb_snaps[idx].action_kind, fr[0], fr[1], my, opp,
                       (int)game_get_game_end_reason(gr->game));
    if (n > 0 && n < (int)sizeof(line) &&
        write(w->eb_final_out_fd, line, (size_t)n) != n) {
      log_fatal("MAGPIE_EB_FINAL_OUT write failed");
    }
  }

  // Force-target credit at the target snap. Multi-credit: a single play
  // can match many leave cells (tile + pair + stratum kinds at the same
  // (stratum, diff)) — credit ALL of them, not just one. Mirrors the
  // multi-credit pattern already used for BAG_TILE cells below.
  if (w->shared_data->force_table != NULL &&
      gr->eb_snap_force_target_count[target_turn] > 0) {
    const int p_idx = gr->eb_snaps[idx].player_on_turn;
    const int my_final =
        equity_to_int(player_get_score(game_get_player(gr->game, p_idx)));
    const int opp_final =
        equity_to_int(
            player_get_score(game_get_player(gr->game, 1 - p_idx)));
    const bool is_tie = (my_final == opp_final);
    const bool is_win = (my_final > opp_final);
    const uint8_t cnt = gr->eb_snap_force_target_count[target_turn];
    for (uint8_t k = 0; k < cnt; k++) {
      ForceTarget *ft_target = gr->eb_snap_force_targets[target_turn][k];
      if (ft_target != NULL &&
          (!w->eb_natural ||
           eb_nat_credit_once(gr, ft_target, is_win ? 2 : (is_tie ? 1 : 0)))) {
        atomic_fetch_add_explicit(&g_eb_emit_cells_credited, 1,
                                   memory_order_relaxed);
        atomic_fetch_add_explicit(&g_eb_force_decrement_calls, 1,
                                   memory_order_relaxed);
        force_table_credit_game(
            w->shared_data->force_table, ft_target,
            gr->eb_snaps[idx].move_score, is_win, is_tie);
      }
    }
  }

  // BAG_TILE credit: each cell matched at snap-capture time gets one
  // count-based decrement (force_table_credit_game routes BAG_TILE
  // through the non-STRATUM branch automatically).
  if (w->shared_data->force_table != NULL && gr->eb_snap_bag_count[idx] > 0) {
    for (int b = 0; b < gr->eb_snap_bag_count[idx]; b++) {
      ForceTarget *bt = gr->eb_snap_bag_targets[idx][b];
      if (bt != NULL && (!w->eb_natural || eb_nat_credit_once(gr, bt, 3))) {
        // is_win/is_tie irrelevant for count-based credit; pass false/false.
        force_table_credit_game(w->shared_data->force_table, bt,
                                gr->eb_snaps[idx].move_score, false, false);
      }
    }
  }
}

// Snapshot the on-turn player's rack as a canonical string (sorted A-Z,
// blanks last). Used to restore the rack on inject failure.
static void snapshot_player_rack(const Game *game, int p, char *out) {
  Rack *cur = player_get_rack(game_get_player((Game *)game, p));
  const LetterDistribution *ld = game_get_ld((Game *)game);
  const uint16_t dist_size = rack_get_dist_size(cur);
  int n = 0;
  for (uint16_t i = 1; i < dist_size && n < RACK_SIZE; i++) {
    const int c = rack_get_letter(cur, i);
    for (int k = 0; k < c && n < RACK_SIZE; k++) {
      out[n++] = ld->ld_ml_to_hl[i][0];
    }
  }
  const int nblanks = rack_get_letter(cur, 0);
  for (int k = 0; k < nblanks && n < RACK_SIZE; k++) {
    out[n++] = '?';
  }
  out[n] = '\0';
}

// Swap the on-turn player's rack to `target_rack` by returning their
// current 7 tiles to the bag and drawing the target. On failure (target
// not drawable from current bag state) restores the snapshot. Returns
// true iff target was successfully drawn.
static bool swap_player_rack(Game *game, int p, const char *target_rack) {
  char snapshot[RACK_SIZE + 2] = {0};
  snapshot_player_rack(game, p, snapshot);
  return_rack_to_bag(game, p);
  if (target_rack != NULL &&
      draw_rack_string_from_bag(game, p, target_rack) > 0) {
    return true;
  }
  // Restore — bag still holds the snapshot tiles (we just returned them).
  if (draw_rack_string_from_bag(game, p, snapshot) <= 0) {
    draw_to_full_rack(game, p);
  }
  return false;
}

// Leave-preserving opponent redraw for the rack injection. The default oppswap
// dumps the opponent's ENTIRE rack and redraws 7 random tiles, destroying the
// opponent's strategic leave and inflating mover win% (task #24). This instead
// returns only the tiles the opponent DREW last turn (current_rack - opp_leave)
// to the bag, keeping the strategic leave on-rack; the caller then injects the
// mover and calls draw_to_full_rack to redraw exactly that drawn count. Returns
// true iff the leave was kept; false (rack untouched) when opp_leave is
// empty/unparseable or not a submultiset of the current rack (bingo-out, join
// miss, tile mismatch), so the caller falls back to a full return_rack_to_bag.
static bool return_drawn_keep_leave(Game *game, int opp_idx,
                                    const char *opp_leave) {
  if (!opp_leave || !opp_leave[0]) {
    return false;
  }
  const LetterDistribution *ld = game_get_ld(game);
  Rack leave_rack;
  rack_set_dist_size_and_reset(&leave_rack, ld_get_size(ld));
  if (rack_set_to_string(ld, &leave_rack, opp_leave) <= 0) {
    return false;
  }
  Rack *opp_rack = player_get_rack(game_get_player(game, opp_idx));
  const uint16_t dist_size = rack_get_dist_size(opp_rack);
  for (uint16_t ml = 0; ml < dist_size; ml++) {
    if (rack_get_letter(&leave_rack, ml) > rack_get_letter(opp_rack, ml)) {
      return false;  // leave is not a submultiset of the current rack
    }
  }
  Bag *bag = game_get_bag(game);
  const int draw_index = game_get_player_draw_index(game, opp_idx);
  for (uint16_t ml = 0; ml < dist_size; ml++) {
    const int drawn = (int)rack_get_letter(opp_rack, ml) -
                      (int)rack_get_letter(&leave_rack, ml);
    for (int j = 0; j < drawn; j++) {
      rack_take_letter(opp_rack, ml);
      bag_add_letter(bag, ml, draw_index);
    }
  }
  return true;
}

// Inject a rack from a single explicit category. Returns true iff a
// rack was successfully drawn. Used by both the legacy single-pick
// injector and the 5-way fork at TARGET (one branch per category).
// cat: 0=pass, 1=exch, 2=bingo, 3=rare, 4=play.
static bool inject_target_turn_rack_for_category(
    AutoplayWorker *w, GameRunner *gr, int cat, uint64_t seed) {
  const int p = game_get_player_on_turn_index(gr->game);
  if (p != w->shared_data->rare_target_player) return false;
  const char *target = NULL;
  if (cat == 0 && w->shared_data->pass_pool != NULL) {
    pass_cycle_sample_p1(w->shared_data->pass_pool, seed, &target);
  } else if (cat == 1 && w->shared_data->exch_pool != NULL) {
    pass_cycle_sample_p1(w->shared_data->exch_pool, seed, &target);
  } else if (cat == 2 && w->shared_data->bingo_pool != NULL) {
    pass_cycle_sample_p1(w->shared_data->bingo_pool, seed, &target);
  } else if (cat == 3) {
    if (w->shared_data->play_index != NULL) {
      uint32_t rid = 0;
      // Linear K growth: 64 at completion=0 → 1024 at completion=1.
      // Bigger heap late in the run → broader candidate pool, drains
      // long-tail stuck cells the top-64 would have starved.
      int top_k = 64;
      if (w->shared_data->force_table &&
          w->shared_data->initial_total_deficit > 0) {
        const int64_t cur =
            force_table_total_remaining(w->shared_data->force_table);
        double comp = 1.0 - ((double)cur /
                             (double)w->shared_data->initial_total_deficit);
        if (comp < 0.0) comp = 0.0;
        if (comp > 1.0) comp = 1.0;
        top_k = (int)(64.0 + (1024.0 - 64.0) * comp);
      }
      if (w->shared_data->outcome_priors != NULL) {
        target = play_index_sample_rack_outcome_aware(
            w->shared_data->play_index,
            w->shared_data->outcome_priors,
            w->shared_data->outcome_priors_lambda,
            seed, top_k, &rid);
      } else {
        target = play_index_sample_rack_deficit_aware(
            w->shared_data->play_index, seed, top_k, &rid);
      }
      if (target) gr->eb_target_rack_id = (int64_t)rid;
    } else if (w->shared_data->rare_rack_cells != NULL) {
      const int idx = rare_pool_sample_deficit_aware(
          w->shared_data->rare_rack_cells, seed);
      if (idx >= 0) {
        target = rare_pool_get_rack(w->shared_data->rare_rack_cells, idx);
      }
    }
  } else if (cat == 4 && w->shared_data->play_pool != NULL) {
    pass_cycle_sample_p1(w->shared_data->play_pool, seed, &target);
  }
  if (target == NULL) return false;
  return swap_player_rack(gr->game, p, target);
}

// At the start of the target turn, pick a rack source weighted by an
// adaptively-ramped `rare_frac`:
//   completion = 1 - current_deficit / initial_deficit
//   rare_frac  = MIN + (MAX - MIN) * completion^2
// where MIN/MAX come from MAGPIE_EB_RARE_FRAC_{MIN,MAX} (defaults 0.20,
// 0.60). The four non-rare categories share equally in (1 - rare_frac).
// Missing pools leave the natural rack for their slice.
// Only fires when the on-turn player matches rare_target_player.
// Returns 1 = a rack was swapped in, 0 = the swap FAILED (swap_player_rack restored
// the previous rack -- MAGPIE_EB_NATURAL skips such a k), -1 = no injection (wrong
// player, or no pool for the drawn category: the natural rack stays, a valid row).
// Category -> gr->eb_nat_cat (-1 when no injection).
static int inject_target_turn_rack_by_category(
    AutoplayWorker *w, GameRunner *gr, uint64_t seed) {
  // Reset per-call so stale values from the previous game don't leak
  // into the consumer at eb_enumerate_actions. The late-stage path
  // below sets play_id when it succeeds; other paths leave it at -1.
  // (2026-11-29) Same for rack_id: only the play-index paths set it.
  gr->eb_target_play_id = -1;
  gr->eb_target_rack_id = -1;
  gr->eb_nat_cat = -1;
  const int p = game_get_player_on_turn_index(gr->game);
  if (p != w->shared_data->rare_target_player) return -1;

  // Phase 4: late-stage targeted mode bypasses the category sampler
  // entirely. Pick a starved cell, then a rack reaching it, and capture
  // the specific play_id covering that cell so eb_enumerate_actions can
  // force-include it in the fanout (otherwise sum-aggregated score_play
  // can drop the targeted play under bias toward many-small-cell plays).
  if (atomic_load_explicit(&w->shared_data->eb_late_stage,
                           memory_order_relaxed) &&
      w->shared_data->play_index) {
    uint32_t rid = 0;
    uint32_t pid = 0;
    const char *target = play_index_pick_starved_rack(
        w->shared_data->play_index, seed, &rid, &pid);
    if (target) {
      gr->eb_target_rack_id = (int64_t)rid;
      gr->eb_target_play_id = (int64_t)pid;
      gr->eb_nat_cat = 3;
      if (swap_player_rack(gr->game, p, target)) return 1;
      gr->eb_target_rack_id = -1;  // failed swap: the targeted filter must not apply
      gr->eb_target_play_id = -1;
      return 0;
    }
    return -1;
  }

  // Compute current rare_frac via the adaptive ramp. Reading the deficit
  // is O(num_targets) and runs once per recorded T6 game (~1/game) — a
  // few microseconds per call, negligible vs the rest of the turn.
  double rare_frac = w->shared_data->rare_frac_min;
  if (w->shared_data->rare_frac_max > w->shared_data->rare_frac_min &&
      w->shared_data->initial_total_deficit > 0 &&
      w->shared_data->force_table != NULL) {
    const int64_t cur =
        force_table_total_remaining(w->shared_data->force_table);
    double completion =
        1.0 - ((double)cur / (double)w->shared_data->initial_total_deficit);
    if (completion < 0.0) completion = 0.0;
    if (completion > 1.0) completion = 1.0;
    rare_frac = w->shared_data->rare_frac_min +
                (w->shared_data->rare_frac_max -
                 w->shared_data->rare_frac_min) * completion * completion;
  }

  // Two-stage decision:
  //   1) draw r ∈ [0, 1). If r < rare_frac → cat = 3 (rare).
  //   2) otherwise pick uniformly among {0=pass, 1=exch, 2=bingo, 4=play}.
  // 0=pass, 1=exch, 2=bingo, 3=rare, 4=play.
  const uint64_t h = seed * 0x9e3779b97f4a7c15ULL + 0x123456789abcdef0ULL;
  const double r = ((double)(h >> 11)) / (double)(1ULL << 53);
  int cat;
  if (r < rare_frac) {
    cat = 3;
  } else {
    // Map r ∈ [rare_frac, 1) to one of 4 non-rare categories.
    const uint64_t h2 = h * 0xbf58476d1ce4e5b9ULL;
    cat = (int)((h2 >> 33) % 4ULL);
    if (cat >= 3) cat++;  // skip slot 3 (rare)
  }

  const char *target = NULL;
  if (cat == 0 && w->shared_data->pass_pool != NULL) {
    pass_cycle_sample_p1(w->shared_data->pass_pool, seed, &target);
  } else if (cat == 1 && w->shared_data->exch_pool != NULL) {
    pass_cycle_sample_p1(w->shared_data->exch_pool, seed, &target);
  } else if (cat == 2 && w->shared_data->bingo_pool != NULL) {
    pass_cycle_sample_p1(w->shared_data->bingo_pool, seed, &target);
  } else if (cat == 3) {
    if (w->shared_data->play_index != NULL) {
      uint32_t rid = 0;
      // Linear K growth: 64 at completion=0 → 1024 at completion=1.
      // Bigger heap late in the run → broader candidate pool, drains
      // long-tail stuck cells the top-64 would have starved.
      int top_k = 64;
      if (w->shared_data->force_table &&
          w->shared_data->initial_total_deficit > 0) {
        const int64_t cur =
            force_table_total_remaining(w->shared_data->force_table);
        double comp = 1.0 - ((double)cur /
                             (double)w->shared_data->initial_total_deficit);
        if (comp < 0.0) comp = 0.0;
        if (comp > 1.0) comp = 1.0;
        top_k = (int)(64.0 + (1024.0 - 64.0) * comp);
      }
      if (w->shared_data->outcome_priors != NULL) {
        target = play_index_sample_rack_outcome_aware(
            w->shared_data->play_index,
            w->shared_data->outcome_priors,
            w->shared_data->outcome_priors_lambda,
            seed, top_k, &rid);
      } else {
        target = play_index_sample_rack_deficit_aware(
            w->shared_data->play_index, seed, top_k, &rid);
      }
      if (target) gr->eb_target_rack_id = (int64_t)rid;
    } else if (w->shared_data->rare_rack_cells != NULL) {
      const int idx = rare_pool_sample_deficit_aware(
          w->shared_data->rare_rack_cells, seed);
      if (idx >= 0) {
        target = rare_pool_get_rack(w->shared_data->rare_rack_cells, idx);
      }
    }
  } else if (cat == 4 && w->shared_data->play_pool != NULL) {
    pass_cycle_sample_p1(w->shared_data->play_pool, seed, &target);
  }
  if (target == NULL) {  // pool unset → leave natural rack
    gr->eb_target_rack_id = -1;
    return -1;
  }
  gr->eb_nat_cat = cat;
  if (swap_player_rack(gr->game, p, target)) return 1;
  gr->eb_target_rack_id = -1;  // failed swap: the targeted filter must not apply
  return 0;
}

static void play_eb_dfs(AutoplayWorker *w, GameRunner *gr, uint64_t branch_id);

// MAGPIE_EB_NATURAL (N5): a natural game has reached the target turn on an empty
// board. Keep this natural position; inject K mover racks one after another (bag
// only), each followed by the usual target fan-out. A k whose swap fails is
// SKIPPED (no rows); the natural rack (no pool for the drawn category) is used at
// most once per position. Rows carry branch_id = k * 1024 + slot + 1 (N7).
static void eb_nat_target(AutoplayWorker *w, GameRunner *gr) {
  atomic_fetch_add_explicit(&g_eb_nat_reached, 1, memory_order_relaxed);
  const int mover = game_get_player_on_turn_index(gr->game);
  pass_cycle_stringify_rack(gr->game, 1 - mover, gr->eb_nat_opp_rack);
  for (int i = 0; i < gr->eb_nat_cred_n; i++) {  // new position: empty credit set
    gr->eb_nat_cred_key[gr->eb_nat_cred_used[i]] = 0;
  }
  gr->eb_nat_cred_n = 0;
  Game *saved = game_duplicate(gr->game);
  EbMetaSave meta;
  eb_meta_save(gr, &meta);
  bool natural_done = false;
  for (int k = 0; k < w->eb_natural_k; k++) {
    if (k > 0) {
      game_copy(gr->game, saved);
      eb_meta_restore(gr, &meta);
    }
    gr->eb_nat_k = k;
    const int st = inject_target_turn_rack_by_category(
        w, gr, gr->seed ^ ((uint64_t)(k + 1) * 0x9e3779b97f4a7c15ULL));
    if (st == 0 || (st < 0 && natural_done)) {
      if (st == 0) {
        atomic_fetch_add_explicit(&g_eb_nat_racks_skipped, 1, memory_order_relaxed);
      }
      continue;
    }
    if (st < 0) natural_done = true;
    atomic_fetch_add_explicit(&g_eb_nat_racks_ok, 1, memory_order_relaxed);
    gr->eb_nat_injected = true;
    play_eb_dfs(w, gr, (uint64_t)k);
    gr->eb_nat_injected = false;
  }
  game_copy(gr->game, saved);
  eb_meta_restore(gr, &meta);
  game_destroy(saved);
}

// Recursive DFS. Plays moves until a fork point or game-end. At a fork
// point, enumerates K actions, recursively explores each, then returns.
// At game-end, emits the leaf branch's records.
//
// branch_id encoding: each fork left-shifts by 8 bits and OR's in
// (slot_index + 1). Up to 8 forks fit in uint64; in practice the cycle
// caps at 6 turns so depth is at most 4-6.
static void play_eb_dfs(AutoplayWorker *w, GameRunner *gr,
                        uint64_t branch_id) {
  while (!game_runner_is_game_over(gr)) {
    // Target-turn source-mix injection: at the start of the target turn
    // (eb_n_snaps == target_turn - 1, board still empty) pick a rack source
    // uniformly from {pass, exch, bingo, rare, play} and inject a rack from
    // the chosen source. Skips if no pools loaded or on-turn player isn't the
    // rare_target_player.
    // Phase 0 capture: P1's rack and bag at T6 entry, before any rack
    // injection. Once-per-game (only fires when on-turn matches the
    // recording player so each game emits exactly one row). After
    // capture we mark the game over so we don't waste cycles playing
    // out post-T6 (Phase 0 only needs the snapshot).
    if (gr->eb_active &&
        gr->eb_n_snaps == w->shared_data->eb_target_turn - 1 &&
        board_get_tiles_played(game_get_board(gr->game)) == 0 &&
        w->shared_data->pre_t6_capture_file != NULL &&
        game_get_player_on_turn_index(gr->game) ==
            w->shared_data->rare_target_player) {
      const int p1_idx = 1 - w->shared_data->rare_target_player;
      char p1_rack_buf[RACK_SIZE + 2] = {0};
      char bag_buf[256] = {0};
      pass_cycle_stringify_rack(gr->game, p1_idx, p1_rack_buf);
      stringify_bag_into(gr->game, bag_buf, sizeof(bag_buf));
      cpthread_mutex_lock(&w->shared_data->pre_t6_capture_mutex);
      fprintf(w->shared_data->pre_t6_capture_file, "%s,%s\n",
              p1_rack_buf, bag_buf);
      cpthread_mutex_unlock(&w->shared_data->pre_t6_capture_mutex);
      // End the game immediately — Phase 0 doesn't need the playout.
      game_set_game_end_reason(gr->game, GAME_END_REASON_STANDARD);
      return;
    }

    if (w->eb_natural && gr->eb_active && !gr->eb_nat_injected &&
        gr->eb_n_snaps == w->shared_data->eb_target_turn - 1 &&
        board_get_tiles_played(game_get_board(gr->game)) == 0) {
      eb_nat_target(w, gr);
      return;
    }
    if (!w->eb_natural && gr->eb_active &&
        gr->eb_n_snaps == w->shared_data->eb_target_turn - 1 &&
        board_get_tiles_played(game_get_board(gr->game)) == 0 &&
        (w->shared_data->pass_pool != NULL ||
         w->shared_data->exch_pool != NULL ||
         w->shared_data->bingo_pool != NULL ||
         w->shared_data->play_pool != NULL ||
         w->shared_data->rare_rack_cells != NULL ||
         w->shared_data->play_index != NULL)) {
      // 5-way category sampler at TARGET turn. Slot 3 (rare) uses
      // play_index when loaded (deficit-targeted), else rare_rack_cells.
      // When only play_index is set, all 4 other slots fall through to
      // the natural rack (since their pool fields are NULL) — equivalent
      // to 100% play_index injection.
      inject_target_turn_rack_by_category(w, gr, gr->seed ^ branch_id);
    }
    const int n_actions = eb_enumerate_actions(w, gr);
    if (n_actions == 0) {
      // Not a fork point — play one move using normal selection.
      // Clear any stale leave-target snap count for the about-to-be-played
      // turn. If we don't, a previous fork iteration's count carries over
      // and eb_emit_leaf credits stale ForceTarget* slots that may already
      // have deficit==0 (force_table_decrement_target no-ops, but the call
      // overhead is real and the credit math is wrong).
      const int natural_turn = gr->eb_n_snaps + 1;
      if (natural_turn >= 1 && natural_turn <= 6) {
        gr->eb_snap_force_target_count[natural_turn] = 0;
      }
      if (natural_turn > w->shared_data->eb_target_turn) {
        atomic_fetch_add_explicit(&g_eb_post_turns_total, 1,
                                  memory_order_relaxed);
      }
      game_runner_play_move(w, gr);
      continue;
    }

    // Snapshot enumerated actions to stack BEFORE recursing — eb_action_buf
    // is per-runner and inner forks during recursion will overwrite it.
    // n_actions is max_slot+1; iterate stable slot indices and skip absent.
    Move local_actions[EB_MAX_ACTIONS];
    bool local_present[EB_MAX_ACTIONS];
    ForceTarget *local_force_targets[EB_MAX_ACTIONS]
                                    [EB_MAX_LEAVE_TARGETS_PER_MOVE];
    uint8_t local_force_target_count[EB_MAX_ACTIONS];
    for (int s = 0; s < n_actions; s++) {
      local_present[s] = gr->eb_action_present[s];
      local_force_target_count[s] = gr->eb_force_target_count_for_slot[s];
      for (uint8_t k = 0; k < local_force_target_count[s]; k++) {
        local_force_targets[s][k] = gr->eb_force_targets_for_slot[s][k];
      }
      if (local_present[s]) {
        move_copy(&local_actions[s], gr->eb_action_buf[s]);
      }
    }
    // Snapshot natural_slot too — inner recursive enumerate calls overwrite
    // gr->eb_natural_slot, and the capture in each sibling iteration's
    // play_move needs THIS fork's natural slot (not whatever the inner
    // recursion left behind).
    const int fork_natural_slot = gr->eb_natural_slot;
    EbMetaSave saved_meta;
    eb_meta_save(gr, &saved_meta);
    // Per-recursion-level game checkpoint. A single shared per-runner buffer
    // would be overwritten by inner forks' game_copy and corrupt the outer
    // fork's restore, leaving the game in a foreign player's mid-iteration
    // state.
    Game *saved_game = game_duplicate(gr->game);
    atomic_fetch_add_explicit(&g_eb_dfs_game_copies, 1,
                              memory_order_relaxed);

    const int fork_turn = saved_meta.n_snaps + 1;  // turn about to be played
    for (int s = 0; s < n_actions; s++) {
      if (!local_present[s]) continue;
      gr->eb_forced_move = &local_actions[s];
      gr->eb_natural_slot = fork_natural_slot;
      // eb_divergence_turn: FIRST non-natural turn (-1 if pure natural).
      // eb_last_divergence_turn: LAST non-natural turn (-1 if pure natural).
      // eb_emit_leaf uses last_divergence_turn to filter: emit snap at Tk
      // only if last_divergence_turn <= Tk (no divergence after Tk), i.e.
      // the post-Tk playout was fully natural.
      gr->eb_divergence_turn = saved_meta.divergence_turn;
      gr->eb_last_divergence_turn = saved_meta.last_divergence_turn;
      gr->eb_n_divergences = saved_meta.n_divergences;
      if (s != fork_natural_slot) {
        if (gr->eb_divergence_turn == -1) {
          gr->eb_divergence_turn = fork_turn;
        }
        gr->eb_last_divergence_turn = fork_turn;
        gr->eb_n_divergences++;
      }
      // Track force-targets attached to this slot at this turn (empty
      // count if natural). eb_emit_leaf consults this per-snap to credit
      // every matched leave cell.
      if (fork_turn >= 1 && fork_turn <= 6) {
        const uint8_t cnt = local_force_target_count[s];
        gr->eb_snap_force_target_count[fork_turn] = cnt;
        for (uint8_t k = 0; k < cnt; k++) {
          gr->eb_snap_force_targets[fork_turn][k] = local_force_targets[s][k];
          atomic_fetch_add_explicit(&g_eb_dfs_cells_propagated, 1,
                                     memory_order_relaxed);
        }
      }
      game_runner_play_move(w, gr);
      gr->eb_forced_move = NULL;
      // Encode the SLOT INDEX (not iteration index) so the action at each
      // fork-depth is recoverable regardless of which slots happened to be
      // populated for that position.
      // MAGPIE_EB_NATURAL: one fork level (the target) under rack k = branch_id:
      // id = k * 1024 + slot + 1 (EB_MAX_ACTIONS 320 < 1024; the legacy << 8 below
      // overflows into the parent byte for slots >= 255).
      play_eb_dfs(w, gr, w->eb_natural ? branch_id * 1024 + (uint64_t)(s + 1)
                                       : (branch_id << 8) | (uint64_t)(s + 1));
      game_copy(gr->game, saved_game);
      atomic_fetch_add_explicit(&g_eb_dfs_game_copies, 1,
                                memory_order_relaxed);
      eb_meta_restore(gr, &saved_meta);
    }
    game_destroy(saved_game);
    return;
  }
  eb_emit_leaf(w, gr, branch_id);
}

void play_autoplay_game_or_game_pair(AutoplayWorker *autoplay_worker,
                                     GameRunner *game_runner1,
                                     GameRunner *game_runner2,
                                     const AutoplayIterOutput *iter_output) {
  const int starting_player_index = (int)(iter_output->iter_count % 2);

  // EB single-target-turn dispatch: single-runner mode, each pair explores
  // a small fork tree (forks at OPP_FIRST/OPP_CLOSEST/OPP_MID(is_pass) and
  // full fan-out at TARGET) and emits one record per leaf at the target.
  if (autoplay_worker->shared_data->eb_branch_active &&
      (autoplay_worker->shared_data->pass_cycle_table != NULL ||
       autoplay_worker->eb_natural)) {
    // Pin starter to P1 (index 0) so the on-turn player at the target turn
    // always matches the auto-derived rare_target_player. With alternating
    // starter, half of pairs would have wrong-parity on-turn at target and
    // miss the inject. eb_p1_force_kind drives the STARTER's rack class —
    // with starter pinned, this is global P1.
    //
    // Opponent at OPP_FIRST gets a 50/50 pool sample (is_pass=1 vs is_pass=0)
    // alternating per pair via iter_count bit 0. Recording player's
    // pre-target rack is replaced at TARGET inject, so its force_kind is
    // immaterial — pin to 0.
    const int target = autoplay_worker->shared_data->eb_target_turn;
    const int opp_force_kind = (int)(iter_output->iter_count & 1ULL);
    game_runner1->eb_p1_rack_source = 0;
    game_runner1->eb_p2_rack_source = 0;
    if (target % 2 == 0) {
      // Even target → P2 records, P1 is opponent. Alternate P1's force_kind.
      game_runner1->eb_p1_force_kind = opp_force_kind;
      game_runner1->eb_p2_force_kind = 0;
    } else {
      // Odd target → P1 records, P2 is opponent. Alternate P2's force_kind.
      // (target=1 has no opp pre-target turns; opp_force_kind is unused but
      // the assignment is harmless.)
      game_runner1->eb_p1_force_kind = 0;
      game_runner1->eb_p2_force_kind = opp_force_kind;
    }
    game_runner_start(autoplay_worker, game_runner1, iter_output,
                      /*starter=*/0, 0);
    play_eb_dfs(autoplay_worker, game_runner1, 0);
    autoplay_add_game(autoplay_worker, game_runner1, NULL, false);
    return;
  }

  // Opening-pass paired mode: both runners use the SAME starting player so
  // the forced rack and force-pass logic apply to the same player slot in
  // both games. The branch (pass vs play) differentiates them via
  // pair_game_number.
  const bool opening_pass_paired =
      autoplay_worker->shared_data->opening_pass_table != NULL &&
      game_runner2 != NULL;
  const bool pass_cycle_paired =
      autoplay_worker->shared_data->pass_cycle_table != NULL &&
      game_runner2 != NULL;
  const int runner2_starter = (opening_pass_paired || pass_cycle_paired)
                                  ? starting_player_index
                                  : 1 - starting_player_index;
  game_runner_start(autoplay_worker, game_runner1, iter_output,
                    starting_player_index, game_runner2 ? 1 : 0);
  if (game_runner2) {
    game_runner_start(autoplay_worker, game_runner2, iter_output,
                      runner2_starter, 2);
  }
  bool games_are_divergent = false;
  // MAGPIE_TRAJECTORY_MIN_BAG: a game below the recording floor ends here.
  bool truncated[2] = {false, false};
  // Positions recorded this turn are held until the comparison below says
  // whether it is the pair's first divergence, and only that turn's are kept.
  AutoplayResults *results = autoplay_worker->autoplay_results;
  const bool keep_first_divergence =
      game_runner2 && autoplay_results_keeps_first_divergences(results);
  while (true) {
    // Each game's move, as that game's runner kept it after playing it.
    // Not the pointer game_runner_play_move returns: a solved turn returns
    // the worker's one solver buffer, which the other game's solve
    // overwrites, so two solved turns compared as one move however
    // differently they were played.
    const Move *move1 = NULL;
    bool game1_is_over = game_runner_is_game_over(game_runner1);
    if (!game1_is_over && traj_below_floor(game_runner1)) {
      game1_is_over = true;
      truncated[0] = true;
    }
    if (!game1_is_over) {
      game_runner_play_move(autoplay_worker, game_runner1);
      move1 = &game_runner1->previous_move;
    }

    const Move *move2 = NULL;
    bool game2_is_over = true;
    if (game_runner2) {
      game2_is_over = game_runner_is_game_over(game_runner2);
      if (!game2_is_over && traj_below_floor(game_runner2)) {
        game2_is_over = true;
        truncated[1] = true;
      }
      if (!game2_is_over) {
        game_runner_play_move(autoplay_worker, game_runner2);
        move2 = &game_runner2->previous_move;
      }
    }

    if (game1_is_over && game2_is_over) {
      break;
    }

    // It is guaranteed that at least one move is not null
    // at this point.
    if (!games_are_divergent &&
        (!move1 || !move2 ||
         compare_moves_without_equity(move1, move2, true) != -1)) {
      games_are_divergent = true;
      if (keep_first_divergence) {
        autoplay_results_commit_positions(results);
      }
    }
    if (keep_first_divergence) {
      autoplay_results_discard_positions(results);
    }
  }
  game_runner_assess_overtime(autoplay_worker, game_runner1);
  if (game_runner2) {
    game_runner_assess_overtime(autoplay_worker, game_runner2);
  }
  // Trajectory recorder: commit each game's buffered rows iff it ended
  // normally (GAME_END_REASON_STANDARD). Games ending via consecutive-
  // zeros (6-pass terminus) produce pathological positions; discard.
  {
    TrajectoryRecorder *traj_r_end =
        autoplay_worker->shared_data->trajectory_recorder;
    if (traj_r_end) {
      GameRunner *grs[2] = {game_runner1, game_runner2};
      for (int gi = 0; gi < 2; gi++) {
        GameRunner *gr = grs[gi];
        if (!gr || !gr->trajectory_buf) continue;
        if (truncated[gi]) {
          // Stopped below MAGPIE_TRAJECTORY_MIN_BAG: positions only, no outcome.
          trajectory_game_buffer_commit_unfinished(traj_r_end, gr->trajectory_buf);
        } else if (game_get_game_end_reason(gr->game) == GAME_END_REASON_STANDARD ||
                   (game_get_game_end_reason(gr->game) ==
                        GAME_END_REASON_CONSECUTIVE_ZEROS &&
                    getenv("MAGPIE_TRAJECTORY_KEEP_ZEROS") &&
                    getenv("MAGPIE_TRAJECTORY_KEEP_ZEROS")[0] == '1')) {
          // Final scores reflect end-of-game tile-bag penalty adjustment
          // (magpie applies this internally on STANDARD termination).
          // MAGPIE_TRAJECTORY_KEEP_ZEROS=1 (2026-11-04, diagnostics): also keep games
          // that ended on scoreless turns (normally discarded) to study those endings.
          const int final_p1 = equity_to_int(
              player_get_score(game_get_player(gr->game, 0)));
          const int final_p2 = equity_to_int(
              player_get_score(game_get_player(gr->game, 1)));
          trajectory_game_buffer_commit(traj_r_end, gr->trajectory_buf,
                                         final_p1, final_p2);
        } else {
          trajectory_game_buffer_discard(gr->trajectory_buf);
        }
      }
    }
  }
  if (autoplay_worker->args.print_boards) {
    StringBuilder *output = string_builder_create();
    if (game_runner1->pair_game_number == 0) {
      string_builder_add_formatted_string(
          output, "\n=== Game %llu (Final) ===\n",
          (unsigned long long)game_runner1->game_number + 1);
    } else {
      string_builder_add_formatted_string(
          output, "\n=== Game Pair %llu, Game %d (Final) ===\n",
          (unsigned long long)game_runner1->game_number + 1,
          game_runner1->pair_game_number);
    }
    string_builder_add_game(game_runner1->game, NULL,
                            autoplay_worker->args.game_string_options, NULL,
                            output);
    if (game_runner2) {
      string_builder_add_formatted_string(
          output, "\n=== Game Pair %llu, Game %d (Final) ===\n",
          (unsigned long long)game_runner2->game_number + 1,
          game_runner2->pair_game_number);
      string_builder_add_game(game_runner2->game, NULL,
                              autoplay_worker->args.game_string_options, NULL,
                              output);
    }
    thread_control_print(autoplay_worker->args.thread_control,
                         string_builder_peek(output));
    string_builder_destroy(output);
  }
  autoplay_add_game(autoplay_worker, game_runner1, NULL, games_are_divergent);
  if (game_runner2) {
    // We do not check for min leave counts here because leave gen
    // does not use game pairs and therefore does not have a second
    // game runner. The second game carries the pair's combined spread.
    autoplay_add_game(autoplay_worker, game_runner2, game_runner1,
                      games_are_divergent);
    // Both games of the pair are final here, which is the only point at which
    // the pair's own outcome exists. Recorded whether or not the two games
    // diverged: an identically-played pair is a 1-1 tie and belongs in the
    // distribution, since dropping it would condition the sample on its
    // outcome.
    autoplay_results_add_game_pair(autoplay_worker->autoplay_results,
                                   game_runner1->game, game_runner2->game);
  }

  // Opening-pass mode: record per-game outcomes and (if paired) the
  // paired-difference statistics for the forced-rack player's perspective.
  OpeningPassTable *op_table =
      autoplay_worker->shared_data->opening_pass_table;
  if (op_table && game_runner1->opening_pass_rack_idx >= 0) {
    const int rack_idx = game_runner1->opening_pass_rack_idx;
    const int p1 = game_runner1->opening_pass_player_index;
    const int s1_my = equity_to_int(
        player_get_score(game_get_player(game_runner1->game, p1)));
    const int s1_opp = equity_to_int(
        player_get_score(game_get_player(game_runner1->game, 1 - p1)));
    const int outcome1 =
        s1_my > s1_opp ? 2 : (s1_my == s1_opp ? 1 : 0);
    opening_pass_record(op_table, rack_idx,
                        game_runner1->opening_pass_branch, outcome1);

    if (game_runner2 && game_runner2->opening_pass_rack_idx == rack_idx) {
      const int p2 = game_runner2->opening_pass_player_index;
      const int s2_my = equity_to_int(
          player_get_score(game_get_player(game_runner2->game, p2)));
      const int s2_opp = equity_to_int(
          player_get_score(game_get_player(game_runner2->game, 1 - p2)));
      const int outcome2 =
          s2_my > s2_opp ? 2 : (s2_my == s2_opp ? 1 : 0);
      opening_pass_record(op_table, rack_idx,
                          game_runner2->opening_pass_branch, outcome2);
      // Pair outcome (pass=branch 0, play=branch 1)
      const int pass_outcome = (game_runner1->opening_pass_branch == 0)
                                   ? outcome1
                                   : outcome2;
      const int play_outcome = (game_runner1->opening_pass_branch == 0)
                                   ? outcome2
                                   : outcome1;
      opening_pass_record_pair(op_table, rack_idx, pass_outcome,
                               play_outcome);
    }
  }

  // Pass-cycle mode: only record games where the 6-pass cycle fired from
  // the OPENING (turns 1-6, board still empty). Late-game lockups where
  // the cycle fires after tiles were placed don't belong to the
  // pass-strategy dataset (those are different positions).
  PassCycleTable *pct = autoplay_worker->shared_data->pass_cycle_table;
  if (pct && game_runner1->pass_cycle_active) {
    const bool g1_six_pass =
        game_get_game_end_reason(game_runner1->game) ==
            GAME_END_REASON_CONSECUTIVE_ZEROS &&
        board_get_tiles_played(game_get_board(game_runner1->game)) == 0;
    if (g1_six_pass) {
      const int bp1 = game_runner1->pass_cycle_bot_player;
      const int ms1 = equity_to_int(
          player_get_score(game_get_player(game_runner1->game, bp1)));
      const int os1 = equity_to_int(
          player_get_score(game_get_player(game_runner1->game, 1 - bp1)));
      const int outcome1 = ms1 > os1 ? 2 : (ms1 == os1 ? 1 : 0);
      char hist1[160] = {0};
      int off1 = 0;
      for (int i = 0; i < game_runner1->pass_cycle_n_moves; i++) {
        off1 += snprintf(hist1 + off1, sizeof(hist1) - (size_t)off1,
                         i == 0 ? "%s" : "|%s",
                         game_runner1->pass_cycle_history[i]);
      }
      char p1_final[16] = {0}, p2_final[16] = {0};
      pass_cycle_stringify_rack(game_runner1->game, bp1, p1_final);
      pass_cycle_stringify_rack(game_runner1->game, 1 - bp1, p2_final);
      pass_cycle_record(pct, game_runner1->game_number,
                        game_runner1->pass_cycle_bot_rack_str,
                        game_runner1->pass_cycle_opp_rack_str,
                        p1_final, p2_final,
                        game_runner1->pass_cycle_branch, outcome1,
                        game_runner1->turn_number, hist1);
    }
    if (game_runner2 && game_runner2->pass_cycle_active) {
      const bool g2_six_pass =
          game_get_game_end_reason(game_runner2->game) ==
              GAME_END_REASON_CONSECUTIVE_ZEROS &&
          board_get_tiles_played(game_get_board(game_runner2->game)) == 0;
      if (g2_six_pass) {
        const int bp2 = game_runner2->pass_cycle_bot_player;
        const int ms2 = equity_to_int(
            player_get_score(game_get_player(game_runner2->game, bp2)));
        const int os2 = equity_to_int(
            player_get_score(game_get_player(game_runner2->game, 1 - bp2)));
        const int outcome2 = ms2 > os2 ? 2 : (ms2 == os2 ? 1 : 0);
        char hist2[160] = {0};
        int off2 = 0;
        for (int i = 0; i < game_runner2->pass_cycle_n_moves; i++) {
          off2 += snprintf(hist2 + off2, sizeof(hist2) - (size_t)off2,
                           i == 0 ? "%s" : "|%s",
                           game_runner2->pass_cycle_history[i]);
        }
        char p1_final2[16] = {0}, p2_final2[16] = {0};
        pass_cycle_stringify_rack(game_runner2->game, bp2, p1_final2);
        pass_cycle_stringify_rack(game_runner2->game, 1 - bp2, p2_final2);
        pass_cycle_record(pct, game_runner2->game_number,
                          game_runner2->pass_cycle_bot_rack_str,
                          game_runner2->pass_cycle_opp_rack_str,
                          p1_final2, p2_final2,
                          game_runner2->pass_cycle_branch, outcome2,
                          game_runner2->turn_number, hist2);
      }
    }
  }

  // Empty-board recorder (slice 1): emit one row per captured snapshot with
  // eventual_outcome from that snap's player_on_turn perspective. Records are
  // emitted regardless of how the game ended — the value-function dataset
  // wants every (state, action, outcome) triple, not just cycle-end games.
  EmptyBoardRecorder *ebr = autoplay_worker->shared_data->empty_board_recorder;
  if (ebr) {
    GameRunner *runners[2] = {game_runner1, game_runner2};
    for (int gi = 0; gi < 2; gi++) {
      GameRunner *gr = runners[gi];
      if (!gr || !gr->eb_active || gr->eb_n_snaps == 0) continue;
      const int s0 = equity_to_int(
          player_get_score(game_get_player(gr->game, 0)));
      const int s1 = equity_to_int(
          player_get_score(game_get_player(gr->game, 1)));
      for (int i = 0; i < gr->eb_n_snaps; i++) {
        const int p = gr->eb_snaps[i].player_on_turn;
        const int my = (p == 0) ? s0 : s1;
        const int opp = (p == 0) ? s1 : s0;
        const int outcome = my > opp ? 2 : (my == opp ? 1 : 0);
        empty_board_recorder_write(
            ebr, gr->game_number, (uint64_t)gr->pass_cycle_branch,
            gr->eb_snaps[i].turn_on_empty_board, gr->eb_snaps[i].rack,
            gr->eb_snaps[i].opp_history, gr->eb_snaps[i].action_kind,
            gr->eb_snaps[i].action_repr, gr->eb_snaps[i].action_size,
            gr->eb_snaps[i].leave, outcome, 0, -1);
        empty_board_strata_write(
            autoplay_worker->shared_data->empty_board_strata_recorder,
            gr->game_number, (uint64_t)gr->pass_cycle_branch,
            gr->eb_snaps[i].turn_on_empty_board, gr->eb_snaps[i].rack,
            gr->eb_snaps[i].opp_history, gr->eb_snaps[i].action_kind,
            gr->eb_snaps[i].action_repr, gr->eb_snaps[i].action_size,
            gr->eb_snaps[i].leave, outcome, 0, -1,
            gr->eb_snaps[i].move_score, -1, 0, 0, 0);
      }
    }
  }
}

bool target_min_leave_count_reached(AutoplayWorker *autoplay_worker) {
  const LeavegenSharedData *leavegen_shared_data =
      autoplay_worker->shared_data->leavegen_shared_data;
  return leavegen_shared_data && rack_list_get_racks_below_target_count(
                                     leavegen_shared_data->rack_list) == 0;
}

void autoplay_single_generation(AutoplayWorker *autoplay_worker,
                                GameRunner *game_runner1,
                                GameRunner *game_runner2) {
  ThreadControl *thread_control = autoplay_worker->args.thread_control;
  AutoplayIterOutput iter_output;
  while (
      // Check if autoplay was exited by the user.
      thread_control_get_status(thread_control) !=
          THREAD_CONTROL_STATUS_USER_INTERRUPT &&
      // Check if the maximum iteration has been reached.
      !autoplay_get_next_iter_output(autoplay_worker->shared_data,
                                     &iter_output) &&
      // Check if the target minimum leave count has been reached.
      // This will never be true for the default autoplay mode.
      !target_min_leave_count_reached(autoplay_worker)) {
    play_autoplay_game_or_game_pair(autoplay_worker, game_runner1, game_runner2,
                                    &iter_output);
  }
}

void autoplay_leave_gen(AutoplayWorker *autoplay_worker,
                        GameRunner *game_runner) {
  AutoplaySharedData *shared_data = autoplay_worker->shared_data;
  LeavegenSharedData *lg_shared_data = shared_data->leavegen_shared_data;
  for (int i = 0; i < lg_shared_data->num_gens; i++) {
    autoplay_single_generation(autoplay_worker, game_runner, NULL);
    checkpoint_wait(lg_shared_data->postgen_checkpoint, shared_data);
    if (thread_control_get_status(shared_data->thread_control) ==
        THREAD_CONTROL_STATUS_USER_INTERRUPT) {
      break;
    }
  }
}

void autoplay_pat_gen(AutoplayWorker *autoplay_worker,
                      GameRunner *game_runner) {
  AutoplaySharedData *shared_data = autoplay_worker->shared_data;
  PATGenSharedData *pat_gen_shared_data = shared_data->pat_gen_shared_data;
  for (int gen_index = 0; gen_index < pat_gen_shared_data->num_gens;
       gen_index++) {
    autoplay_single_generation(autoplay_worker, game_runner, NULL);
    checkpoint_wait(pat_gen_shared_data->postgen_checkpoint, shared_data);
    if (thread_control_get_status(shared_data->thread_control) ==
        THREAD_CONTROL_STATUS_USER_INTERRUPT) {
      break;
    }
  }
}

// - The sim args for autoplay share the same inference results, since only one
//   inference will be running at a time per autoplay worker.
// - The game of the sim args needs to be set explicitly before each move, since
//   there is only one pair of p1 and p2 sim args but potentially 2 games if
//   using game pairs.
void init_sim_args_for_player(AutoplayWorker *autoplay_worker,
                              int player_index) {
  SimArgs *sim_args = (player_index == 0) ? &autoplay_worker->args.p1_sim_args
                                          : &autoplay_worker->args.p2_sim_args;
  sim_args->bai_options.parent_worker_thread_index =
      autoplay_worker->worker_index;
  sim_args->inference_args.parent_worker_thread_index =
      autoplay_worker->worker_index;
  sim_args->inference_results = autoplay_worker->inference_results;
}

// Phase 2 baseline worker loop. Runs T6-from-scratch task batches:
// for each task, set both racks, force the target's first move, play
// out the rest with HastyBot, accumulate per-batch (W, L, T) outcome.
// One result row per task.
//
// Naming convention: in the offline/baseline frame, "target" = offline
// player 0 = the rack we're characterizing (= live P2 at T6).
// "opp" = offline player 1 = the opponent rack from pre_t6_pool (=
// live P1 at T6).
static void t6_baseline_run_worker(AutoplayWorker *worker, GameRunner *gr) {
  T6BaselineState *state = worker->shared_data->t6_baseline;
  ThreadControl *thread_control = worker->args.thread_control;
  T6BaselineTask task;
  uint64_t game_seed = (uint64_t)worker->worker_index * 0x9e3779b97f4a7c15ULL;
  while (
      thread_control_get_status(thread_control) !=
          THREAD_CONTROL_STATUS_USER_INTERRUPT &&
      t6_baseline_get_next_task(state, &task)) {
    int n_W = 0, n_L = 0, n_T = 0;
    int n_games_run = 0;
    int64_t target_score_sum = 0, opp_score_sum = 0;
    // Per-task move metadata (leave, blanks_used, score) — derived
    // from the first successful parse + play, then reused for the
    // result record.
    char leave_str[RACK_SIZE + 2] = {0};
    int blanks_used = 0;
    int task_score = 0;
    bool meta_captured = false;
    for (int g = 0; g < task.n_games; g++) {
      game_reset(gr->game);
      // Reset GameRunner fields normally cleared by game_runner_start (we
      // bypass that path). Without these, turn_number / pass_cycle_* /
      // eb_* state from a previous task can poison this game.
      gr->turn_number = 0;
      gr->force_draw = false;
      gr->force_triggered = false;
      gr->pending_force_target = NULL;
      gr->pending_force_diff = 0;
      gr->pending_force_player_index = 0;
      gr->pass_cycle_active = false;
      gr->pass_cycle_abandoned = false;
      gr->pass_cycle_n_moves = 0;
      gr->eb_active = false;
      gr->eb_forced_move = NULL;
      gr->eb_n_snaps = 0;
      gr->eb_actions_p0[0] = '\0';
      gr->eb_actions_p0_off = 0;
      gr->eb_actions_p1[0] = '\0';
      gr->eb_actions_p1_off = 0;
      if (!swap_player_rack(gr->game, 0, task.target_rack)) continue;
      // Retry opp_rack sampling: pool racks may share scarce tiles with
      // the target (e.g. target with 2 Ys leaves none in the bag for opp).
      // Resample until swap_player_rack succeeds; cap at 64 attempts to
      // guard against pathological cases where almost no pool rack fits.
      bool opp_set = false;
      for (int retry = 0; retry < 64; retry++) {
        game_seed += 0x9e3779b97f4a7c15ULL;
        const char *opp_rack = t6_baseline_sample_opp(state, game_seed);
        if (!opp_rack) break;
        if (swap_player_rack(gr->game, 1, opp_rack)) { opp_set = true; break; }
      }
      if (!opp_set) continue;
      ErrorStack *es = error_stack_create();
      ValidatedMoves *vms = validated_moves_create(
          gr->game, 0, task.action_repr, true, true, es);
      if (!error_stack_is_empty(es) ||
          validated_moves_get_number_of_moves(vms) == 0) {
        validated_moves_destroy(vms);
        error_stack_destroy(es);
        continue;
      }
      const Move *forced = validated_moves_get_move(vms, 0);
      // Capture per-task metadata once.
      if (!meta_captured) {
        const LetterDistribution *ld = game_get_ld(gr->game);
        const uint16_t ld_size = ld_get_size(ld);
        Rack tmp_leave;
        rack_set_dist_size(&tmp_leave, ld_size);
        rack_reset(&tmp_leave);
        get_leave_for_move(forced, gr->game, &tmp_leave);
        eb_render_leave(&tmp_leave, ld, leave_str, sizeof(leave_str));
        // Count blanks played: tiles where get_is_blanked is true (=
        // blank-as-letter), plus exact BLANK_MACHINE_LETTER tiles.
        const int n_tiles = move_get_tiles_length(forced);
        int b = 0;
        for (int t = 0; t < n_tiles; t++) {
          MachineLetter ml = move_get_tile(forced, t);
          if (ml == PLAYED_THROUGH_MARKER) continue;
          if (ml == BLANK_MACHINE_LETTER || get_is_blanked(ml)) b++;
        }
        blanks_used = b;
        task_score = equity_to_int(move_get_score(forced));
        meta_captured = true;
      }
      gr->eb_forced_move = (Move *)forced;
      game_runner_play_move(worker, gr);
      gr->eb_forced_move = NULL;
      validated_moves_destroy(vms);
      error_stack_destroy(es);
      while (!game_runner_is_game_over(gr)) {
        game_runner_play_move(worker, gr);
      }
      const int s0 = equity_to_int(
          player_get_score(game_get_player(gr->game, 0)));
      const int s1 = equity_to_int(
          player_get_score(game_get_player(gr->game, 1)));
      target_score_sum += s0;
      opp_score_sum += s1;
      if (s0 > s1) n_W++;
      else if (s0 < s1) n_L++;
      else n_T++;
      n_games_run++;
    }
    t6_baseline_record_result(state, &task, leave_str, blanks_used,
                              task_score, n_games_run, n_W, n_L, n_T,
                              target_score_sum, opp_score_sum);
  }
}

// Position-pool worker (MAGPIE_POSITION_POOL): work-steal mid-game CGPs from
// the pool, load each, play the on-turn move (recorded via the trajectory
// recorder when MAGPIE_TRAJECTORY_RECORDER is also set), then play out POST
// with HastyBot (NOT recorded), and commit/discard the staged row by the
// game-end reason — mirroring the trajectory recorder's two-phase semantics.
// Pilot scope: natural (loaded) rack + best move, to validate the pipeline and
// the synthetic-vs-natural combinability check. Rack injection + counterfactual
// move enumeration are the next increment.
// Render the on-turn player's post-move leave to a canonical string (A..Z
// then '?'). Used to build (kind,score,leave) dedup keys for the fan-out.
static void pp_render_leave(const Move *move, const Game *game, char *out,
                           size_t cap) {
  const int on = game_get_player_on_turn_index(game);
  const Rack *prack = player_get_rack(game_get_player(game, on));
  Rack lv;
  rack_set_dist_size(&lv, rack_get_dist_size(prack));
  rack_reset(&lv);
  if (move_get_type(move) == GAME_EVENT_PASS) {
    rack_copy(&lv, prack);
  } else {
    get_leave_for_move(move, game, &lv);
  }
  const LetterDistribution *ld = game_get_ld(game);
  int n = 0;
  const uint16_t ds = rack_get_dist_size(&lv);
  for (uint16_t i = 1; i < ds && n < (int)cap - 1; i++) {
    const int c = rack_get_letter(&lv, i);
    for (int k = 0; k < c && n < (int)cap - 1; k++) {
      out[n++] = ld->ld_ml_to_hl[i][0];
    }
  }
  const int nb = rack_get_letter(&lv, 0);
  for (int k = 0; k < nb && n < (int)cap - 1; k++) out[n++] = '?';
  out[n] = '\0';
}

#define PP_FANOUT_MAX 512  // max distinct (kind,score,leave) branches per rack
// MAGPIE_PP_FEATURE_FANOUT scans the WHOLE move list, not just the top-512: a
// rare-leave play (keep-??, keep BB) is low-equity and buried far below the
// rack's bingos, so the 512 cap hides it. NB "equity-sorted" is wrong and was
// wrong when written -- fan_ml is a max-HEAP (move_list_insert_spare_move
// up-heapifies; move_list_sort_moves is never called on this path), so only
// moves[0] is the best and index order is otherwise arbitrary. That is why the
// 512 window cut exchanges in a way that looked like an equity effect but was
// not: pre-exemption, blank racks recorded the throw-the-blank keep-6 exchange
// 96.8% of the time, where a uniform pick gives 6/7 = 85.7%.
//
// That first sentence was also false for PLAYS until 2026-09-16: the play
// registration and emission loops both stopped at index PP_FEAT_MAX, so on a
// long list only an arbitrary 8192-move slice was ever eligible. A double-blank
// rack generates far more than 8192 moves, most of them using a blank, so the
// keep-?? plays were mostly invisible -- `pair ??` feature cells came up short
// at bags 20-24 with 112K double-blank positions available, and were logged as
// supply-limited. Under feature fan-out the window is now the full list
// (MAGPIE_PP_FEAT_LEGACY_CAP=1 restores the old window, for A/B only).
// PP_FEAT_MAX (defined near the globals) still bounds the non-feature path.
// Max force cells credited per fan-out branch. Was 32, which a move can exceed:
// 1 stratum + 7 tile + 21 pair + up to 27 bag_tile + 1 leave = 57. The overflow
// was always bag_tile cells (they sort last) -- bag 40 catalogue sample: 2.5% of
// bag_tile matches silently dropped, so those cells undercounted their supply.
#define PP_FT_MAX 64
// Distinct force cells one position's exchange set can register against: a
// 6-tile leave alone gives 1 stratum + 6 leave_count + 15 leave_pair, and a
// full rack offers up to 127 exchanges. 4096 is slack over the observed union.
#define PP_XC_MAX 4096
// Exchange picks kept per position, bounded by the number of distinct
// exchanges a 7-tile rack can produce (2^7 - 1 = 127).
#define PP_XPICK_MAX 128
// MAGPIE_PP_RANK_TOPK upper bound (top-K plays by equity per position).
#define PP_RANK_MAX 16

// Match a fan-out move's force-table cells: leave cells (stratum/tile/pair via
// the tile-bitmap predicate) + bag_tile cells (via the pre-move-rack predicate).
// Collects targets that still have deficit into out[]; returns the count. 0 =>
// no deficient cell matches, so the fan-out gate skips this branch. Mirrors the
// EB matcher (eb_append_force_target_slots, autoplay.c) for the position pool.
// Six-pass tally diff for a PASS (K0_L7): the score margin after a forced
// six-pass ending, worst-case for the mover. = pre_diff - mover_rack_pts +
// opp_min_rack_pts, opp_min_rack = the RACK_SIZE lowest-value unseen tiles
// (bag + opponent rack). Mirrors v_model_features.sixpass_diff so the force
// table (built on the 6pass_d layout) matches a pass by its tally, not its
// lead. Bag-independent -> generalizes to bags 9+.
static int pp_sixpass_diff(const Game *game, int mover, int pre_diff) {
  const LetterDistribution *ld = game_get_ld(game);
  const Rack *mrk = player_get_rack(game_get_player(game, mover));
  const int mover_pts = equity_to_int(rack_get_score(ld, mrk));
  const Bag *b = game_get_bag(game);
  const Rack *opp = player_get_rack(game_get_player(game, 1 - mover));
  int ds = rack_get_dist_size(mrk);
  int vals[128];
  int nv = 0;
  for (int t = 0; t < ds && nv < 128; t++) {
    const int cnt = bag_get_letter(b, t) + rack_get_letter(opp, t);
    if (cnt <= 0) continue;
    const int v = equity_to_int(ld_get_score(ld, t));
    for (int k = 0; k < cnt && nv < 128; k++) vals[nv++] = v;
  }
  const int take = nv < RACK_SIZE ? nv : RACK_SIZE;
  int opp_min = 0;  // sum of the `take` smallest (partial selection sort)
  for (int i = 0; i < take; i++) {
    int mi = i;
    for (int j = i + 1; j < nv; j++)
      if (vals[j] < vals[mi]) mi = j;
    const int tmp = vals[i];
    vals[i] = vals[mi];
    vals[mi] = tmp;
    opp_min += vals[i];
  }
  return pre_diff - mover_pts + opp_min;
}

// The match predicate over one run of slots. Checks are pure filters, so their
// order only affects cost: the slot-local diff and bitmap tests run before the
// deficit read. `cold_deficit`: the slots are diff-index copies whose deficit
// field is never maintained, so read the target's own (authoritative) value.
static int pp_match_slots(const ForceTargetSlot *slots, const uint32_t *bitmaps,
                          int count, bool cold_deficit, Game *game, int on_idx,
                          const Rack *leave, uint32_t leave_bm, int leave_len,
                          int eff_diff, bool is_exch, ForceTarget **out,
                          int cap) {
  const LetterDistribution *ld = game_get_ld(game);
  int ltype = -1;
  int n = 0;
  for (int t = 0; t < count && n < cap; t++) {
    const ForceTargetSlot *fs = &slots[t];
    if (eff_diff < fs->diff_min || eff_diff > fs->diff_max) continue;
    const int k = (int)fs->kind;
    if (k == FORCE_TARGET_BAG_TILE) {
      if (cold_deficit ? atomic_load_explicit(&fs->cold->deficit,
                                              memory_order_relaxed) <= 0
                       : fs->deficit <= 0)
        continue;
      if (ltype < 0) ltype = (int)force_classify_leave(leave, ld);
      // Unseen count of the target's tile (physical bag + opp rack), matching
      // the V-model bag_eq feature — NOT the mover's rack count.
      const MachineLetter bt = fs->cold->subleave_mls[0];
      const int unseen_t =
          bag_get_letter(game_get_bag(game), bt) +
          player_get_rack(game_get_player(game, 1 - on_idx))->array[bt];
      if (force_target_matches_bag(fs->cold, unseen_t, leave_len,
                                   (LeaveType)ltype, is_exch, eff_diff, ld)) {
        out[n++] = fs->cold;
      }
      continue;
    }
    if (k != FORCE_TARGET_PAIR && k != FORCE_TARGET_TILE &&
        k != FORCE_TARGET_STRATUM && k != FORCE_TARGET_LEAVE) {
      continue;
    }
    if (bitmaps != NULL) {
      const uint32_t req = bitmaps[t];
      if ((leave_bm & req) != req) continue;
    }
    if (cold_deficit ? atomic_load_explicit(&fs->cold->deficit,
                                            memory_order_relaxed) <= 0
                     : fs->deficit <= 0)
      continue;
    if (k == FORCE_TARGET_LEAVE) {
      // Enumerated full-leave cell (L3/L4): the bitmap pre-filter only proves
      // the tiles are PRESENT; require an exact multiset match so "AAB" is not
      // credited by an "ABB" leave. The full subleave (up to FORCE_MAX_SUBLEAVE
      // tiles) lives on the cold struct — the hot slot only carries the <=2 MLs
      // the tile/pair same-tile check needs.
      if (!force_subleave_exact_match(fs->cold->subleave_mls,
                                      fs->cold->subleave_count, leave)) {
        continue;
      }
    } else if (fs->subleave_count == 2 &&
               fs->subleave_mls[0] == fs->subleave_mls[1] &&
               leave->array[fs->subleave_mls[0]] < 2) {
      continue;
    }
    // Type check only for genuinely type-split cells (L5/L6 plays here). Gate
    // on the CELL's type, not the leave length: an "all" cell (L0-L4, L7, and
    // exchanges) is never type-checked, so L3/L4 are treated like L1/L2. Keying
    // on length wrongly type-checked L3/L4/L7 "all" cells against a classified
    // leave, which never matched -> those plays were silently never recorded.
    if (fs->leave_type != LEAVE_TYPE_ALL) {
      if (ltype < 0) ltype = (int)force_classify_leave(leave, ld);
      if ((LeaveType)ltype != (LeaveType)fs->leave_type) continue;
    }
    out[n++] = fs->cold;
  }
  return n;
}

static int ppm_cmp_ptr(const void *a, const void *b) {
  const uintptr_t x = (uintptr_t)*(ForceTarget *const *)a;
  const uintptr_t y = (uintptr_t)*(ForceTarget *const *)b;
  return (x > y) - (x < y);
}

static int pp_match_force_cells(ForceTable *ft, Game *game, const Move *mv,
                                int on_idx, int eff_diff, bool is_exch,
                                ForceTarget **out, int cap) {
  const Rack *pre_rack = player_get_rack(game_get_player(game, on_idx));
  Rack leave;
  rack_set_dist_size(&leave, rack_get_dist_size(pre_rack));
  get_leave_for_move(mv, game, &leave);
  uint32_t leave_bm = 0;
  for (uint16_t i = 0; i < leave.dist_size && i < 32; i++) {
    if (leave.array[i] > 0) leave_bm |= ((uint32_t)1) << i;
  }
  const int leave_len = (int)leave.number_of_letters;
  if (leave_len < 0 || leave_len >= 8) return 0;
  const int bag_count = bag_get_letters(game_get_bag(game)) + (RACK_SIZE);
  // Default: the per-shape diff index (force_table_lookup_slots_by_diff), which
  // visits only the cells whose diff range holds eff_diff. The full shape scan
  // walked every diff bucket's cells -- up to 73K per move at bag 40 -- and was
  // 97% of the catalog stage. MAGPIE_PP_MATCH_INDEX=0 restores the scan;
  // MAGPIE_PP_MATCH_VERIFY=1 runs both and compares the matched cell sets.
  static _Thread_local int use_idx = -1, verify = 0;
  if (use_idx < 0) {
    const char *e = getenv("MAGPIE_PP_MATCH_INDEX");
    use_idx = (e && e[0] == '0') ? 0 : 1;
    const char *v = getenv("MAGPIE_PP_MATCH_VERIFY");
    verify = (v && v[0] == '1') ? 1 : 0;
  }
  ForceTargetSlot *scan_slots = NULL;
  uint32_t *scan_bm = NULL;
  int scan_count = 0;
  if (!use_idx || verify) {
    scan_slots = force_table_lookup_slots_by_shape(ft, bag_count, leave_len,
                                                   is_exch ? 1 : 0, &scan_count);
    scan_bm = force_table_lookup_bitmaps_by_shape(ft, bag_count, leave_len,
                                                  is_exch ? 1 : 0);
  }
  if (!use_idx) {
    if (scan_count == 0 || scan_slots == NULL) return 0;
    return pp_match_slots(scan_slots, scan_bm, scan_count, false, game, on_idx,
                          &leave, leave_bm, leave_len, eff_diff, is_exch, out,
                          cap);
  }
  ForceTargetSlot *idx_slots = NULL;
  uint32_t *idx_bm = NULL;
  const int idx_count = force_table_lookup_slots_by_diff(
      ft, bag_count, leave_len, is_exch ? 1 : 0, eff_diff, &idx_slots, &idx_bm);
  int n = 0;
  if (idx_count > 0) {
    n = pp_match_slots(idx_slots, idx_bm, idx_count, true, game, on_idx, &leave,
                       leave_bm, leave_len, eff_diff, is_exch, out, cap);
  }
  if (verify) {
    enum { VMAX = 4096 };
    static _Thread_local ForceTarget *va[VMAX], *vb[VMAX];
    const int na = idx_count > 0
                       ? pp_match_slots(idx_slots, idx_bm, idx_count, true, game,
                                        on_idx, &leave, leave_bm, leave_len,
                                        eff_diff, is_exch, va, VMAX)
                       : 0;
    const int nb = (scan_count > 0 && scan_slots)
                       ? pp_match_slots(scan_slots, scan_bm, scan_count, false,
                                        game, on_idx, &leave, leave_bm,
                                        leave_len, eff_diff, is_exch, vb, VMAX)
                       : 0;
    // va is in return order here: entries past `cap` are the ones dropped.
    for (int q = 0; q < na; q++) {
      const int kk = (int)va[q]->kind;
      if (kk < 0 || kk >= 5) continue;
      atomic_fetch_add_explicit(&g_ppm_v_kind_all[kk], 1, memory_order_relaxed);
      if (q >= cap)
        atomic_fetch_add_explicit(&g_ppm_v_kind_drop[kk], 1,
                                  memory_order_relaxed);
    }
    qsort(va, (size_t)na, sizeof(va[0]), ppm_cmp_ptr);
    qsort(vb, (size_t)nb, sizeof(vb[0]), ppm_cmp_ptr);
    atomic_fetch_add_explicit(&g_ppm_v_calls, 1, memory_order_relaxed);
    if (na != nb || memcmp(va, vb, sizeof(va[0]) * (size_t)na) != 0)
      atomic_fetch_add_explicit(&g_ppm_v_differ, 1, memory_order_relaxed);
    if (na > cap)
      atomic_fetch_add_explicit(&g_ppm_v_overcap, 1, memory_order_relaxed);
  }
  return n;
}

// Scoreline-cutoff experiment: shared per-(bag, leave_len) sample counter for
// MAGPIE_PP_EG_SPREAD_CAP — forces ~equal N per (unseen, tiles-played) play
// type by skipping cells already at the cap so workers keep scanning for the
// rare big-play/bingo cells. Indexed [bag(0..15)][leave_len(0..7)].
static _Atomic int g_spread_counts[16][8];
// MAGPIE_PP_EG_TAIL_MIN: run each cell until BOTH its loss tail (spread<tail_lo)
// and win tail (spread>tail_hi) have >= tail_min solved samples, then skip it —
// so the cutoff quantiles are pinned by a guaranteed tail sample count instead
// of a fixed total cap. Supply-limited cells (bingos) stop at pool exhaustion.
static _Atomic int g_tail_lo[16][8];
static _Atomic int g_tail_hi[16][8];
// MAGPIE_PP_EG_REFINE=<eg_cutoff_table.csv>: cutoff-refinement mode. For each
// pool position take the BEST play; if it empties the bag AND the resulting diff
// lands within +/-refine_w of that cell's ORIGINAL cutoff, solve the endgame and
// log (diff, win) — otherwise skip the solve entirely (the diff, known from
// movegen, already says the outcome is decided or mid-range). Runs each window
// until it has refine_min samples. g_refine_lo/hi = loss/win window counts.
static _Atomic int g_refine_lo[16][8];
static _Atomic int g_refine_hi[16][8];

static bool load_cutoff_table(const char *path, int loss[16][8], int win[16][8]) {
  for (int b = 0; b < 16; b++)
    for (int l = 0; l < 8; l++) { loss[b][l] = -100000; win[b][l] = 100000; }
  FILE *f = fopen(path, "r");
  if (!f) return false;
  char line[512];
  if (!fgets(line, sizeof(line), f)) { fclose(f); return false; }  // header
  int rows = 0;
  while (fgets(line, sizeof(line), f)) {
    int u, tp, ll, mv, n, l05, l1, w99, w995, mn, mx;
    if (sscanf(line, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", &u, &tp, &ll, &mv, &n,
               &l05, &l1, &w99, &w995, &mn, &mx) == 11 &&
        u >= 0 && u < 16 && ll >= 0 && ll < 8) {
      loss[u][ll] = l05;   // P0.5 loss cutoff = loss-window center
      win[u][ll] = w995;   // P99.5 win cutoff = win-window center
      rows++;
    }
  }
  fclose(f);
  return rows > 0;
}
// MAGPIE_PP_EG_REFINE_RESUME=<counts.csv (bag,leave_len,loss,win)>: prior run's
// per-cell window counts, added to this run's so a cell already at refine_min is
// skipped — lets a top-up pass fill only the unfilled (L0) cells, no re-solving.
static void load_resume_base(const char *path, int base[16][8][2]) {
  for (int b = 0; b < 16; b++)
    for (int l = 0; l < 8; l++) { base[b][l][0] = 0; base[b][l][1] = 0; }
  FILE *f = fopen(path, "r");
  if (!f) return;
  char line[256];
  if (!fgets(line, sizeof(line), f)) { fclose(f); return; }  // header
  int b, l, lo, hi;
  while (fgets(line, sizeof(line), f))
    if (sscanf(line, "%d,%d,%d,%d", &b, &l, &lo, &hi) == 4 &&
        b >= 0 && b < 16 && l >= 0 && l < 8) {
      base[b][l][0] = lo;
      base[b][l][1] = hi;
    }
  fclose(f);
}
// MAGPIE_PP_EG_CUTOFF=<band.csv (bag,leave_len,lo,hi)>: production solve/HastyBot
// router. A bag-emptying play whose eff_diff is INSIDE [lo, hi] is contested ->
// solve the endgame; OUTSIDE (near-certain) -> hand it to HastyBot, a real
// playout, never a sign(diff) label. Cells absent from the table default to
// [-100000, 100000] = always solve (safe: correct labels, just slower).
static bool load_cutoff_band(const char *path, int lo[16][8], int hi[16][8]) {
  for (int b = 0; b < 16; b++)
    for (int l = 0; l < 8; l++) { lo[b][l] = -100000; hi[b][l] = 100000; }
  FILE *f = fopen(path, "r");
  if (!f) return false;
  char line[256];
  if (!fgets(line, sizeof(line), f)) { fclose(f); return false; }  // header
  int b, l, lband, hband, rows = 0;
  while (fgets(line, sizeof(line), f))
    if (sscanf(line, "%d,%d,%d,%d", &b, &l, &lband, &hband) == 4 && b >= 0 &&
        b < 16 && l >= 0 && l < 8) {
      lo[b][l] = lband;
      hi[b][l] = hband;
      rows++;
    }
  fclose(f);
  return rows > 0;
}

// Natural-ratio crediting gate: a STRATUM cell's force-table target is a
// distinct-POSITION count, so the same position's fanned plays must credit
// it only once (the recorded win% would otherwise be weighted by fan count,
// which is outcome-correlated). Returns true if this (position, cell) should
// credit: always for feature kinds (count-based), first-play-only for
// stratum kinds. credited[]/n track this position's already-credited stratum
// ordinals; fail-open when full (over-credit is harmless, 256 never hits).
// Deterministic pseudo-random hash for outcome-blind play selection (fan-to-1).
static inline uint64_t pp_splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

static bool pp_credit_once(const ForceTable *ft, const ForceTarget *t,
                           int *credited, int *n) {
  if (t->kind != FORCE_TARGET_STRATUM) return true;
  const int ord = force_table_target_index(ft, t);
  for (int i = 0; i < *n; i++) {
    if (credited[i] == ord) return false;
  }
  if (*n < 256) credited[(*n)++] = ord;
  return true;
}

// Play `dg` out to game end and report the `mover`'s outcome. For the low-bag
// endgame phase (`endgame` true), when the bag empties solve the endgame
// (even-4, diff-gated) for the exact W/L instead of continuing HastyBot — the
// value-level shortcut (solve once, don't play the endgame out). Returns true
// if the game reached a committable end; sets *is_win/*is_tie (mover's view)
// and *f0/*f1 (final scores, sign-correct so the recorder's per-row outcome
// matches the label).
static bool pp_playout_outcome(EndgameCtx **es, EndgameResults *er,
                               ThreadControl *tc, Game *dg, MoveList *post_ml,
                               int worker_index, int mover, bool endgame,
                               int eg_plies, const double *eg_caps,
                               int eg_signstable_k, int eg_diffgate,
                               // first_win: search the narrow [-1,+1] window so
                               // the solve proves WIN/LOSS instead of computing
                               // the exact spread. The recorded label is
                               // sign(cur_diff + opt), which is exactly what
                               // that window answers, so the label is unchanged;
                               // measured 699/700 vs exact on real endgames and
                               // ~4x faster to settle. opt is then a BOUND, not
                               // a spread, so out_spread is sentinelled and the
                               // recorder drops those spread rows.
                               bool eg_first_win,
                               double eg_tt_frac,
                               double *eg_spent, double eg_pos_budget,
                               double eg_overflow_cap, bool *is_win,
                               bool *is_tie, int *f0, int *f1, int *out_spread,
                               VModel *const *vmodels_by_bag,
                               const StaticLeaves *vmodel_sl) {
  // Lazy one-time read of the forced-mover-pass relabel flag.
  int force_mover_pass = atomic_load_explicit(&g_pp_mover_force_pass,
                                              memory_order_relaxed);
  if (force_mover_pass < 0) {
    const char *e = getenv("MAGPIE_PP_MOVER_FORCE_PASS");
    force_mover_pass = (e && e[0] && e[0] != '0') ? 1 : 0;
    atomic_store_explicit(&g_pp_mover_force_pass, force_mover_pass,
                          memory_order_relaxed);
  }
  // Force-pass state: the mover stays committed to passing until the BAG IS
  // EMPTY — the strategic meaning of a late-game pass is "refuse to open the
  // bag" (e.g. holding a bingo + lead), and that commitment survives the
  // opponent making small plays that leave tiles in the bag. Only once the
  // opponent's plays have emptied the bag does the mover play out. If the
  // opponent passes too, the standoff runs to the six-pass end.
  bool mover_plays_out = false;
  // The mover's FIRST pass is the recorded move being labelled and is always
  // forced. From its SECOND pass on it may break out of a standoff it loses
  // (see below) -- so this tracks whether the recorded pass has been made.
  bool mover_passed_once = false;
  while (game_get_game_end_reason(dg) == GAME_END_REASON_NONE) {
    // Once the bag is EMPTY this is a real bag-empty endgame, so fall through
    // to the EXACT SOLVER below instead of playing it out.
    //
    // Previously this branch consumed every iteration with `continue` and never
    // reached the solver, so PASS labels were playout labels while every PLAY
    // label was exact. Playouts flip ~25% of bag-8 signs against exact solves
    // (~48% on near-even positions), so the two heads were trained on labels of
    // entirely different quality — a far bigger asymmetry than the standoff
    // rule, and the likelier reason the pass head under-scored fill-distributed
    // passes by 3.9 points (the fill's own pass rows go through the normal
    // endgame-POST path and ARE exact).
    //
    // A standoff reaching CONSECUTIVE_ZEROS without emptying the bag has no
    // endgame to solve; it still terminates naturally inside this branch.
    if (force_mover_pass &&
        !(endgame && bag_get_letters(game_get_bag(dg)) == 0)) {
      // Pass-relabel playout. The mover passes again until the bag is EMPTY
      // (opponent plays that leave tiles in the bag do NOT break the
      // commitment); once the bag empties, control leaves this branch and the
      // exact solve below produces the label (play_move still applies the
      // CONSECUTIVE_ZEROS rack penalty on a pure-standoff terminus).
      const int on = game_get_player_on_turn_index(dg);
      if (on == mover) {
        // BREAK OUT OF A LOSING STANDOFF. The opponent below passes back only
        // when the six-pass tally STRICTLY wins for it, so once it starts
        // passing, continuing to pass runs the game to CONSECUTIVE_ZEROS and
        // the mover loses. A real mover plays instead of passing into that.
        //
        // Without this the mover passed unconditionally, so every such row was
        // labelled a LOSS that a real mover would not have taken -- making the
        // pass look worse than it is. Measured before the fix: the pass head
        // trained on this collect under-predicted the fill's own pass rows by
        // 3.9 points (pass_score_check.py), enough to rank a winning pass below
        // a losing play.
        //
        // Timing: the mover's FIRST pass is the recorded move being labelled
        // and stays forced, so the earliest break-out is its second pass --
        // turn 3 of the cycle. Nothing scores between turns 3 and 5, so the
        // position (and hence the move played) is identical at either; 3 is
        // simply the earliest legal point.
        //
        // Test mirrors the opponent's, from the mover's side: the mover knows
        // its own rack exactly, and the opponent's rack is taken worst-case for
        // the mover (opponent holds the LOWEST-scoring tiles, so it subtracts
        // as little as possible). Ties break out too -- a tie is not a win.
        if (!mover_plays_out && mover_passed_once) {
          const LetterDistribution *ld = game_get_ld(dg);
          const int mov_s =
              equity_to_int(player_get_score(game_get_player(dg, mover)));
          const int opp_s =
              equity_to_int(player_get_score(game_get_player(dg, 1 - mover)));
          const int mov_rack = equity_to_int(
              rack_get_score(ld, player_get_rack(game_get_player(dg, mover))));
          const Bag *b = game_get_bag(dg);
          const Rack *ork = player_get_rack(game_get_player(dg, 1 - mover));
          int uns_sum = 0, uns_max = 0;
          const int ds = rack_get_dist_size(ork);
          for (int t = 0; t < ds; t++) {
            const int cnt = bag_get_letter(b, t) + rack_get_letter(ork, t);
            if (cnt <= 0) continue;
            const int v = equity_to_int(ld_get_score(ld, t));
            uns_sum += cnt * v;
            if (v > uns_max) uns_max = v;
          }
          const int opp_min_rack = uns_sum - uns_max;
          if ((mov_s - mov_rack) <= (opp_s - opp_min_rack)) mover_plays_out = true;
        }
        if (mover_plays_out) {
          const Move *pm = NULL;
          if (vmodels_by_bag)
            pm = vmodel_endgame_pick_move(dg, vmodels_by_bag, vmodel_sl,
                                          worker_index, post_ml);
          const int pm_from_model = (pm != NULL);
          if (!pm) pm = get_top_equity_move(dg, post_ml);
          pp_record_pick(dg, pm, pm_from_model);
          play_move(pm, dg, NULL);
        } else {
          Move *sp = move_list_get_spare_move(post_ml);
          move_set_as_pass(sp);
          play_move(sp, dg, NULL);
          mover_passed_once = true;
        }
        continue;
      }
      // Opponent: pass back iff it STRICTLY wins the six-pass rack-sum tally,
      // worst-case for it — the mover holds the lowest-scoring 7 of its 8
      // unseen tiles (sum(unseen) - the single highest unseen tile value, which
      // is assumed to sit in the bag). Ties -> play (worst case is already
      // conservative). Otherwise play the best move (bag model if loaded, else
      // HastyBot). A real opponent move releases the mover only once it has
      // EMPTIED the bag (see the mover-commitment note above).
      const LetterDistribution *ld = game_get_ld(dg);
      const int opp_s =
          equity_to_int(player_get_score(game_get_player(dg, on)));
      const int mov_s =
          equity_to_int(player_get_score(game_get_player(dg, mover)));
      const int opp_rack = equity_to_int(
          rack_get_score(ld, player_get_rack(game_get_player(dg, on))));
      const Bag *b = game_get_bag(dg);
      const Rack *mrk = player_get_rack(game_get_player(dg, mover));
      int uns_sum = 0, uns_max = 0;
      const int ds = rack_get_dist_size(mrk);
      for (int t = 0; t < ds; t++) {
        const int cnt = bag_get_letter(b, t) + rack_get_letter(mrk, t);
        if (cnt <= 0) continue;
        const int v = equity_to_int(ld_get_score(ld, t));
        uns_sum += cnt * v;
        if (v > uns_max) uns_max = v;
      }
      const int mover_min_rack = uns_sum - uns_max;
      if ((opp_s - opp_rack) > (mov_s - mover_min_rack)) {
        Move *sp = move_list_get_spare_move(post_ml);
        move_set_as_pass(sp);
        play_move(sp, dg, NULL);
      } else {
        const Move *pm = NULL;
        if (vmodels_by_bag)
          pm = vmodel_endgame_pick_move(dg, vmodels_by_bag, vmodel_sl,
                                        worker_index, post_ml);
        const int pm_from_model2 = (pm != NULL);
        if (!pm) pm = get_top_equity_move(dg, post_ml);
        pp_record_pick(dg, pm, pm_from_model2);
        const game_event_t opp_mt = move_get_type(pm);
        play_move(pm, dg, NULL);
        // The mover's pass commitment holds while tiles remain in the bag:
        // an opponent play that does NOT empty the bag leaves the mover
        // passing (e.g. 2 in the bag, mover holds a bingo + lead — opp
        // playing one tile must not bait the mover into opening the bag).
        // Checked AFTER play_move so the opponent's replenishment draw is
        // counted; only an emptied bag releases the mover to play out.
        if (opp_mt != GAME_EVENT_PASS &&
            bag_get_letters(game_get_bag(dg)) == 0)
          mover_plays_out = true;
      }
      continue;
    }
    if (endgame && bag_get_letters(game_get_bag(dg)) == 0) {
      const int on = game_get_player_on_turn_index(dg);
      const int on_s = equity_to_int(player_get_score(game_get_player(dg, on)));
      const int op_s =
          equity_to_int(player_get_score(game_get_player(dg, 1 - on)));
      const int cur_diff = on_s - op_s;  // on-turn perspective
      int opt = 0;
      bool solve_ok = false;
      (void)eg_diffgate;  // blowout sign-shortcut removed: solve-vs-HastyBot is
                          // routed upstream, so reaching here means we solve.
      {
        // Per-length wall cap: key on the opponent rack size (1..7) — endgame
        // cost scales with the unseen tiles the search must enumerate.
        int opp_len =
            rack_get_total_letters(player_get_rack(game_get_player(dg, 1 - on)));
        if (opp_len < 1) opp_len = 1;
        if (opp_len > 7) opp_len = 7;
        double cap = eg_caps[opp_len];
        // Over the per-position budget -> tighten to the overflow cap so a
        // heavy position can't tail the worker (still solver-derived sign).
        if (eg_pos_budget > 0 && eg_spent && *eg_spent >= eg_pos_budget &&
            eg_overflow_cap > 0 && eg_overflow_cap < cap) {
          cap = eg_overflow_cap;
        }
        const EndgameArgs ea = {
            .game = dg, .thread_control = tc, .plies = eg_plies,
            .tt_fraction_of_mem = eg_tt_frac,
            .initial_small_move_arena_size =
                DEFAULT_INITIAL_SMALL_MOVE_ARENA_SIZE,
            // Movegen scratch is now per-pthread (get_movegen() picks the
            // slot), so the old base_thread_index offset is obsolete —
            // concurrent solves can no longer collide on slot 0.
            .num_threads = 1,
            .num_top_moves = 1, .use_heuristics = true,
            .per_ply_callback = NULL, .per_ply_callback_data = NULL,
            .forced_pass_bypass = false, .soft_time_limit = cap,
            // endgame_solver_reset arms an absolute in-search deadline from
            // hard_time_limit, so the cap is enforced mid-depth and not just
            // between depths.
            .hard_time_limit = cap,
            .sign_stable_k = eg_signstable_k,
            .first_win = eg_first_win};
        ErrorStack *err = error_stack_create();
        Timer eg_timer;
        ctimer_start(&eg_timer);
        endgame_solve(es, &ea, er, err);
        if (eg_spent) *eg_spent += ctimer_elapsed_seconds(&eg_timer);
        // Only trust the result if the solver completed >=1 depth. An
        // interrupt before depth 1 (tight time cap) never calls
        // endgame_results_set_best_pvline, leaving depth==-1 and a stale
        // pv->score (uninitialized heap bytes, e.g. 741552685 = ASCII "-23,").
        // Recording that as a spread flips the outcome (win == eff_diff > opt).
        if (error_stack_is_empty(err) &&
            endgame_results_get_depth(er, ENDGAME_RESULT_BEST) >= 1) {
          const PVLine *pv = endgame_results_get_pvline(er, ENDGAME_RESULT_BEST);
          if (pv) {
            opt = pv->score;
            solve_ok = true;
          }
        }
        error_stack_destroy(err);
      }
      // Endgame SPREAD (on-turn optimal margin, diff-independent) for the
      // scoreline-cutoff experiment: win at any diff d == (d + opt > 0), so one
      // solve gives the whole win% curve. INT_MIN sentinel = gate-skipped (opt
      // not from a solve).
      if (out_spread) {
        // -1000000 sentinel = no solved spread (interrupted solve, no depth
        // completed); the recorder drops these rows. Under first_win opt is a
        // window bound rather than the optimal margin, so it is sentinelled
        // too -- the win/loss label below is still exact, but the scoreline
        // curve "win at any diff d == (d + opt > 0)" no longer holds.
        *out_spread = (solve_ok && !eg_first_win) ? opt : -1000000;
      }
      const int final_on = cur_diff + opt;  // on-turn final spread
      // Sign-correct synthetic finals (opt attributed to on-turn; recorder
      // only uses the sign of f_mover - f_opp for the per-row outcome).
      const int fon = on_s + opt, fop = op_s;
      *f0 = (on == 0) ? fon : fop;
      *f1 = (on == 1) ? fon : fop;
      const bool on_win = final_on > 0, on_tie = final_on == 0;
      *is_tie = on_tie;
      *is_win = (on == mover) ? on_win : (!on_win && !on_tie);
      // No valid solve (interrupted before depth 1) -> not committable; discard
      // rather than record a guessed outcome. Decided games never reach here —
      // they are routed to the HastyBot playout below (endgame == false).
      return solve_ok;
    }
    // Pre-endgame move: use the V-model for the current unseen bag if one is
    // loaded (the chain — replaces HastyBot below the bag being filled); else
    // HastyBot equity. Only fires while the bag has tiles; the 0-in-bag tail is
    // exact-solved above.
    const Move *pm = NULL;
    if (vmodels_by_bag) {
      pm = vmodel_endgame_pick_move(dg, vmodels_by_bag, vmodel_sl,
                                    worker_index, post_ml);
    }
    const int pm_from_model3 = (pm != NULL);
    if (!pm) pm = get_top_equity_move(dg, post_ml);
    pp_record_pick(dg, pm, pm_from_model3);
    play_move(pm, dg, NULL);
  }
  // Commit a natural terminus: a standard out OR the six-pass (CONSECUTIVE_
  // ZEROS) end — the latter is the forced-mover-pass relabel's target, where
  // play_move has already applied each side's rack penalty.
  const game_end_reason_t end_reason = game_get_game_end_reason(dg);
  if (end_reason != GAME_END_REASON_STANDARD &&
      end_reason != GAME_END_REASON_CONSECUTIVE_ZEROS)
    return false;
  atomic_fetch_add_explicit(end_reason == GAME_END_REASON_CONSECUTIVE_ZEROS
                                ? &g_term_sixpass : &g_term_standard,
                            1, memory_order_relaxed);
  const int mf = equity_to_int(player_get_score(game_get_player(dg, mover)));
  const int of = equity_to_int(player_get_score(game_get_player(dg, 1 - mover)));
  *f0 = equity_to_int(player_get_score(game_get_player(dg, 0)));
  *f1 = equity_to_int(player_get_score(game_get_player(dg, 1)));
  *is_tie = (mf == of);
  *is_win = (mf > of);
  if (out_spread) *out_spread = mf - of;  // mover's final spread (playout end)
  return true;
}

// Replay an opener on the (freshly reset, seeded) empty board: set the starting
// player's rack, movegen, find the opener move matching (score, leave), play it
// — synthesizing a (bag=93-tiles_played, diff=score) board the natural pool
// never produces (blank-burns, rare scores). sign '+' then passes the opponent
// so the opener is on turn (+diff); '-' leaves the responder on turn (-diff).
// Returns false if the rack can't be drawn or no matching opener exists (caller
// skips the entry). After return the on-turn player is the injection target.
static bool pp_setup_opener(AutoplayWorker *worker, GameRunner *gr,
                            MoveList *fan_ml, MoveList *post_ml,
                            const char *rack, int score, const char *leave,
                            char sign, int variant) {
  if (!swap_player_rack(gr->game, 0, rack)) return false;
  const MoveGenArgs mga = {
      .game = gr->game,
      .move_list = fan_ml,
      .move_record_type = MOVE_RECORD_ALL,
      .move_sort_type = MOVE_SORT_EQUITY,
      .override_kwg = NULL,
      .eq_margin_movegen = 0,
      .target_equity = EQUITY_MAX_VALUE,
      .tiles_played_bv = NULL,
      .initial_tiles_bv = 0};
  generate_moves(&mga);
  const int nm = move_list_get_count(fan_ml);
  const Move *match = NULL;
  char lf[RACK_SIZE + 2];
  for (int m = 0; m < nm; m++) {
    const Move *mv = move_list_get_move(fan_ml, m);
    if (move_get_type(mv) != GAME_EVENT_TILE_PLACEMENT_MOVE) continue;
    if (equity_to_int(move_get_score(mv)) != score) continue;
    pp_render_leave(mv, gr->game, lf, sizeof(lf));  // on-turn = P1 (opener rack)
    if (strcmp(lf, leave) == 0) {
      match = mv;
      break;
    }
  }
  if (!match) return false;
  play_move(match, gr->game, NULL);
  (void)fan_ml;
  if (sign == '+') {
    // Put the opener back on turn at +diff by FORCING the opponent to exchange
    // (the realistic passive turn-2 move: fresh rack, board unchanged so bag
    // stays 93-k). A PASS would waste the opponent's whole turn -> tempo
    // artifact inflating win% to ~100%. We construct the exchange explicitly
    // (movegen equity-prunes exchanges for a playable rack), and VARY it across
    // all types (1..ns tiles, rotating which) by `variant` so the +diff
    // positions span how an opponent-exchange actually arises rather than all
    // being "opponent dumped everything".
    const int opp = game_get_player_on_turn_index(gr->game);  // responder
    // The responder's rack is empty here (we bypass game_runner_start, so only
    // the opener's rack was drawn) — fill it from the bag before exchanging.
    draw_to_full_rack(gr->game, opp);
    const Rack *prack = player_get_rack(game_get_player(gr->game, opp));
    MachineLetter tiles[RACK_SIZE];
    int ns = 0;
    const uint16_t ds = rack_get_dist_size(prack);
    for (uint16_t L = 0; L < ds && ns < RACK_SIZE; L++) {
      const int c = rack_get_letter(prack, L);
      for (int k = 0; k < c && ns < RACK_SIZE; k++) {
        tiles[ns++] = (MachineLetter)L;
      }
    }
    if (ns == 0) return false;  // empty rack (shouldn't happen) -> skip
    const int k_ex = 1 + (variant % ns);          // exchange 1..ns tiles
    const int off = (variant / ns) % ns;          // rotate which tiles
    MachineLetter strip[RACK_SIZE];
    for (int j = 0; j < k_ex; j++) strip[j] = tiles[(off + j) % ns];
    Move *ex = move_list_get_spare_move(post_ml);
    move_set_all(ex, strip, 0, k_ex - 1, /*score=*/0, /*row=*/0, /*col=*/0,
                 /*tiles_played=*/k_ex, /*dir=*/0, GAME_EVENT_EXCHANGE,
                 /*leave_value=*/0);
    play_move(ex, gr->game, NULL);
  }
  return true;
}

static void position_pool_run_worker(AutoplayWorker *worker, GameRunner *gr) {
  AutoplaySharedData *sd = worker->shared_data;
  PositionPool *pp = sd->position_pool;
  ThreadControl *tc = worker->args.thread_control;
  TrajectoryRecorder *traj_r = sd->trajectory_recorder;
  OpenerPool *op = sd->opener_pool;
  const int n = op ? opener_pool_count(op) : position_pool_count(pp);
  // post_ml was capacity 1, which was right for get_top_equity_move (it only
  // needs the best move) but SILENTLY BROKE the V-model chain: since
  // 2026-08 every vmodel_endgame_pick_move call generated moves with
  // MOVE_RECORD_ALL into this list, and move_list_insert_spare_move is a
  // min-heap capped at capacity -- so it kept exactly ONE move, the
  // equity-best. The model was handed a single candidate, making its argmax
  // identical to HastyBot's pick by construction.
  //
  // The V-model must rank EVERY move movegen produces, not a top-N by equity:
  // the whole premise is that win%-argmax != equity-argmax, so a truncated
  // list drops precisely the buried moves the model exists to find. Same
  // reasoning as force_move_list's 32768 above ("rare-leave plays often sit
  // much deeper in the equity-sorted list"). Saturation is DETECTED below, not
  // assumed away.
  // 32768 SATURATED on real bag-14 positions (the detector below fired), so
  // it was still truncating the ranking. 250000 matches magpie's own
  // DEFAULT_SMALL_MOVE_LIST_CAPACITY, i.e. what the codebase already
  // treats as the worst-case move count. ~8MB/worker/list; the detector
  // stays, because a cap is a guess and a dropped move is silent.
  int vm_cap = 250000;
  {
    const char *e = getenv("MAGPIE_VMODEL_MOVE_CAP");
    if (e != NULL) {
      int v = atoi(e);
      if (v >= 1000 && v <= 1000000) vm_cap = v;
    }
  }
  MoveList *post_ml = move_list_create(vm_cap);
  MoveList *fan_ml = move_list_create(vm_cap);  // full move list for fan-out
  // MAGPIE_PP_FANOUT=1: branch a playout per distinct (kind,score,leave) cell of
  // the injected rack's move list (counterfactual coverage), instead of only
  // the best move. Composes with REROLLS (each re-rolled rack is fanned out).
  const char *fanout_env = getenv("MAGPIE_PP_FANOUT");
  const bool fanout = fanout_env && fanout_env[0] == '1';
  // MAGPIE_PP_INDEX_BUILD=1 + MAGPIE_PP_INDEX_DIR=<dir>: Stage-1 late play-index
  // build. Runs the fanout movegen but, for each bag-emptying play that matches
  // a force cell, records (pool_idx, pos_id, injected rack, play, eff_diff, and
  // the credited force-cell ordinals) to a per-worker shard and SKIPS the
  // endgame solve — a cheap (~5 ms movegen, no ~140 ms solve) coverage pass
  // whose output build_late_play_index.py inverts into a cell->plays index.
  // Implies the fanout enumeration.
  const char *pp_index_dir = getenv("MAGPIE_PP_INDEX_DIR");
  const char *pp_index_build_env = getenv("MAGPIE_PP_INDEX_BUILD");
  const bool index_build = pp_index_dir && pp_index_build_env &&
                           pp_index_build_env[0] == '1';
  // MAGPIE_PP_PAIRED_RACK=1: cell-first cataloger worklist mode. Each pool line
  // is cgp\t<rack> (the paired rack sits in the opp_leave slot); inject THAT
  // exact rack on THAT exact board — the planner already matched the board's
  // spread to the rack's play so eff_diff lands in the target cell's bucket.
  // Replaces the pass-0-natural / pass-1-cover flip; run one pass, each entry
  // once (MAGPIE_PP_MAX_PASSES=1).
  const char *pp_paired_env = getenv("MAGPIE_PP_PAIRED_RACK");
  // Enabled in BOTH the index-build catalog path AND the playout path: a
  // precomputed set-cover worklist (cgp\track position pool) injects the exact
  // paired rack, then (with ENDGAME=0) HastyBot-plays-out + records the fanout.
  const bool paired = pp_paired_env && pp_paired_env[0] == '1';
  FILE *pp_index_fhs[PP_INDEX_MAX_BAG] = {NULL};  // per-bag lazy-opened index shards
  // MAGPIE_PP_REROLLS=K: if K>0, inject K randomly re-rolled on-turn racks per
  // position (rack injection for coverage), each a separate playout. K=0 (or
  // unset) = baseline: one playout with the loaded natural rack. The re-roll
  // returns the on-rack to the bag and redraws from it (own+bag pool); opp is
  // left natural (opp-swap for low-bag diversity is a later increment).
  const char *rerolls_env = getenv("MAGPIE_PP_REROLLS");
  const int rerolls = rerolls_env ? atoi(rerolls_env) : 0;
  const int games_per_pos = rerolls > 0 ? rerolls : 1;
  // MAGPIE_PP_MAX_PASSES=P: recycle the whole position pool up to P times
  // (pass = cursor/n; each pass re-varies the injection via a pass-dependent
  // seed). Default 1 = single pass. Combine with MAGPIE_FORCE_STOP_ON_EXHAUST to
  // recycle until the force table's active target count reaches 0.
  const char *pp_passes_env = getenv("MAGPIE_PP_MAX_PASSES");
  const long pp_max_passes = pp_passes_env ? atol(pp_passes_env) : 1;
  // Opp-swap threshold (unseen tiles): at/below this bag the own+bag pool is
  // too small to draw an injected rack, so the opponent's rack is also
  // returned to the bag (widening the pool) and redrawn afterward. Default 14.
  const char *oppswap_env = getenv("MAGPIE_PP_OPPSWAP_MAXBAG");
  const int oppswap_maxbag = oppswap_env ? atoi(oppswap_env) : 14;
  // MAGPIE_PP_ENDGAME=1: for the low-bag phase (8-14), when a playout empties
  // the bag, solve the endgame (even-4, diff-gated) for exact W/L instead of
  // the HastyBot playout. One solver/results per worker (TT memory-bound;
  // single-thread per solve).
  const char *endgame_env = getenv("MAGPIE_PP_ENDGAME");
  const bool endgame = endgame_env && endgame_env[0] == '1';
  // Endgame POST tuning. Default strategy: deep iterative deepening stopped by
  // sign-stability (K consecutive same-sign depths) — the W/L/T label settles
  // far earlier than the value converges (~0.3s mean vs ~6s). A PER-OPP-LENGTH
  // wall cap backstops the rare oscillating tail. Caps indexed by opponent rack
  // size 1..7 (eg_caps[len]); eg_caps[0] mirrors [1] as a fallback.
  const char *eg_plies_env = getenv("MAGPIE_PP_EG_PLIES");
  const char *eg_ssk_env = getenv("MAGPIE_PP_EG_SIGNSTABLE_K");
  const char *eg_caps_env = getenv("MAGPIE_PP_EG_HARD_BY_LEN");
  const char *eg_gate_env = getenv("MAGPIE_PP_EG_DIFFGATE");
  // Prove WIN/LOSS with the narrow [-1,+1] window instead of computing the
  // exact spread. The recorded label sign(cur_diff + opt) is exactly what that
  // window answers (validated 699/700 against exact solves, ~4x faster to
  // settle), but it forfeits the spread: out_spread is sentinelled so the
  // recorder drops those rows and the spread head trains only on exact runs.
  const char *eg_fw_env = getenv("MAGPIE_PP_EG_FIRST_WIN");
  const bool eg_first_win = eg_fw_env && atoi(eg_fw_env) != 0;
  const char *eg_budget_env = getenv("MAGPIE_PP_EG_POS_BUDGET");
  const char *eg_ovcap_env = getenv("MAGPIE_PP_EG_OVERFLOW_CAP");
  const int eg_plies = eg_plies_env ? atoi(eg_plies_env) : 25;
  const int eg_signstable_k = eg_ssk_env ? atoi(eg_ssk_env) : 2;
  const int eg_diffgate = eg_gate_env ? atoi(eg_gate_env) : 80;
  // MAGPIE_PP_EG_TT_FRAC: transposition-table size as a fraction of RAM per
  // endgame solver. Default 0.005 (~1.25GB on a 251GB box) limits parallelism
  // to ~128 solvers before OOM; set ~0.0015 to fit 256 threads (bag 8-14
  // endgames are shallow so a small TT barely slows the solve). See #1.
  const char *eg_ttfrac_env = getenv("MAGPIE_PP_EG_TT_FRAC");
  const double eg_tt_frac = eg_ttfrac_env ? atof(eg_ttfrac_env) : 0.005;
  // MAGPIE_PP_EG_SPREAD_LOG=<dir>: scoreline-cutoff experiment. When set, each
  // solved endgame branch appends "bag,leave_len,diff,spread" to
  // <dir>/spread.w<worker>.csv. Run with a WIDE gate (solve everything) on a
  // natural (un-injected) bag-8 pool: leave_len spans the endgame sizes and the
  // spread gives win% at every diff analytically.
  const char *eg_spread_log = getenv("MAGPIE_PP_EG_SPREAD_LOG");
  // MAGPIE_PP_EG_SPREAD_CAP=N: per (bag, leave_len) cell cap for the experiment
  // — solve+log at most N bag-emptying plays of each type, so a large natural
  // pool yields ~equal N across all 28 (unseen, tiles-played) cells (the rare
  // big-play/bingo cells fill from the tail of the pool). 0 = uncapped.
  const char *eg_spread_cap_env = getenv("MAGPIE_PP_EG_SPREAD_CAP");
  const int spread_cap = eg_spread_cap_env ? atoi(eg_spread_cap_env) : 0;
  // Per-position endgame budget: once a position's fan-out branches have spent
  // this many wall-seconds solving, the remaining branches use a tight cap
  // (still the solver, shallower) so one heavy position can't tail a worker.
  // 0 = no budget. Overflow branches keep solver-derived signs (never HastyBot).
  const double eg_pos_budget = eg_budget_env ? atof(eg_budget_env) : 25.0;
  const double eg_overflow_cap = eg_ovcap_env ? atof(eg_ovcap_env) : 1.0;
  // MAGPIE_PP_EG_MAX_SOLVES=K: cap the number of fanned-out playout/solve
  // branches per POSITION (across rerolls). Once K branches have been played
  // out at a position, skip the rest and move to the next position. Bounds the
  // per-position cost — a from-scratch force table matches every branch, so
  // without this one dense board soaks up hundreds of endgame solves (~9 min of
  // one thread). Coverage is preserved by processing more positions: a
  // deficient cell recurs across thousands of boards, so you don't need to
  // drain it at one board. 0 = unlimited (default; e.g. the no-endgame
  // enumerated fill, where each fanout branch is a cheap hasty game worth
  // keeping).
  const char *eg_maxsolves_env = getenv("MAGPIE_PP_EG_MAX_SOLVES");
  const int eg_max_solves = eg_maxsolves_env ? atoi(eg_maxsolves_env) : 0;
  // MAGPIE_PP_EG_EDGE_LO / _HI: edge-prefilter middle band. When HI > LO, each
  // bag-emptying candidate first gets a CHEAP greedy-playout spread proxy; if
  // the proxy lands in [LO, HI] the (expensive, over-sampled) endgame solve is
  // skipped and the position is only COUNTED (edge_ncell), so the solve budget
  // pours into the rare near-edge positions that actually set the never/always
  // cutoffs. Set [LO, HI] just inside the tightest cell's edges (loss_cut ..
  // win_cut) with a margin covering the greedy proxy's error. Spread log then
  // holds only edge solves; counts.w*.csv carries N per cell for the quantile.
  const char *eg_edge_lo_env = getenv("MAGPIE_PP_EG_EDGE_LO");
  const char *eg_edge_hi_env = getenv("MAGPIE_PP_EG_EDGE_HI");
  const int edge_lo = eg_edge_lo_env ? atoi(eg_edge_lo_env) : 0;
  const int edge_hi = eg_edge_hi_env ? atoi(eg_edge_hi_env) : 0;
  const bool edge_prefilter = (edge_hi > edge_lo);
  // Tail-count stop: solve a cell until both tails reach tail_min, then skip it.
  const char *eg_tail_min_env = getenv("MAGPIE_PP_EG_TAIL_MIN");
  const int tail_min = eg_tail_min_env ? atoi(eg_tail_min_env) : 0;
  const char *eg_tail_lo_env = getenv("MAGPIE_PP_EG_TAIL_LO");
  const int tail_lo = eg_tail_lo_env ? atoi(eg_tail_lo_env) : 0;
  const char *eg_tail_hi_env = getenv("MAGPIE_PP_EG_TAIL_HI");
  const int tail_hi = eg_tail_hi_env ? atoi(eg_tail_hi_env) : 100;
  // Cutoff-refine mode: solve the best bag-emptying play only when its diff is
  // within +/-refine_w of the cell's original cutoff; run until refine_min.
  const char *eg_refine_env = getenv("MAGPIE_PP_EG_REFINE");
  const char *eg_refine_w_env = getenv("MAGPIE_PP_EG_REFINE_W");
  const int refine_w = eg_refine_w_env ? atoi(eg_refine_w_env) : 25;
  const char *eg_refine_min_env = getenv("MAGPIE_PP_EG_REFINE_MIN");
  const int refine_min = eg_refine_min_env ? atoi(eg_refine_min_env) : 5000;
  int refine_loss[16][8], refine_win[16][8];
  const bool refine_mode =
      eg_refine_env && eg_refine_env[0] &&
      load_cutoff_table(eg_refine_env, refine_loss, refine_win);
  const char *eg_refine_resume_env = getenv("MAGPIE_PP_EG_REFINE_RESUME");
  int refine_base[16][8][2];
  memset(refine_base, 0, sizeof(refine_base));
  if (refine_mode && eg_refine_resume_env && eg_refine_resume_env[0])
    load_resume_base(eg_refine_resume_env, refine_base);
  // Production solve/HastyBot router band (see load_cutoff_band).
  const char *eg_cutoff_env = getenv("MAGPIE_PP_EG_CUTOFF");
  int eg_cut_lo[16][8], eg_cut_hi[16][8];
  const bool eg_cut_loaded = eg_cutoff_env && eg_cutoff_env[0] &&
                             load_cutoff_band(eg_cutoff_env, eg_cut_lo,
                                              eg_cut_hi);
  if (eg_cut_loaded && worker->worker_index == 0)
    fprintf(stderr, "eg_cutoff: solve/HastyBot band loaded from %s\n",
            eg_cutoff_env);
  double eg_caps[8] = {0.5, 0.5, 1.0, 1.5, 3.0, 5.0, 8.0, 12.0};
  if (eg_caps_env) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", eg_caps_env);
    int li = 1;
    for (char *tok = strtok(buf, ","); tok && li <= 7;
         tok = strtok(NULL, ","), li++) {
      eg_caps[li] = atof(tok);
    }
    eg_caps[0] = eg_caps[1];
  }
  if (endgame) {
    fprintf(stderr,
            "position_pool: endgame POST on (plies=%d sign_stable_k=%d "
            "diff_gate=%d caps[1..7]=%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f "
            "pos_budget=%.1fs overflow_cap=%.2fs max_solves/pos=%d)\n",
            eg_plies, eg_signstable_k, eg_diffgate, eg_caps[1], eg_caps[2],
            eg_caps[3], eg_caps[4], eg_caps[5], eg_caps[6], eg_caps[7],
            eg_pos_budget, eg_overflow_cap, eg_max_solves);
  }
  EndgameCtx *es = endgame ? endgame_ctx_create() : NULL;
  EndgameResults *er = endgame ? endgame_results_create() : NULL;
  // Per-worker ThreadControl for the endgame solves: worker->args.thread_control
  // is SHARED across all autoplay workers, so concurrent endgame_solve on it
  // corrupts/crashes. Each worker gets its own (num_threads=1 per solve).
  ThreadControl *eg_tc = endgame ? thread_control_create() : NULL;
  // Scoreline-cutoff experiment: per-worker spread log.
  FILE *spread_fp = NULL;
  if (eg_spread_log && eg_spread_log[0]) {
    char sp[512];
    snprintf(sp, sizeof(sp), "%s/spread.w%d.csv", eg_spread_log,
             worker->worker_index);
    spread_fp = fopen(sp, "w");
    if (spread_fp)
      fprintf(spread_fp, refine_mode ? "bag,leave_len,diff,outcome,spread\n"
                                      : "bag,leave_len,diff,spread,proxy\n");
  }
  // Per-worker N per (bag, leave_len) for the edge-prefilter: counts every
  // bag-emptying candidate (middle skipped + edge solved) so the tail quantile
  // has the right denominator. Dumped to counts.w*.csv at worker exit.
  int edge_ncell[16][8];
  memset(edge_ncell, 0, sizeof(edge_ncell));
  // Force-table gate: when loaded (MAGPIE_FORCE_TABLE), the fan-out fills
  // per-(stratum,bucket,feature) cells to target instead of the per-leaf
  // leave_deficit. ft==NULL falls back to leave_deficit.
  ForceTable *ft = sd->force_table;
  // MAGPIE_LATE_PLAY_INDEX_DIR: Stage-3 index-driven fill. When set (with a force
  // table loaded), the late play index picks each (position, rack) from a still-
  // deficient cell instead of the work-stealing cursor + cover pool, so every
  // injected position is high-yield and the fill runs straight through (no
  // cover-pool re-aim). The fanout+solve+gate tail below is unchanged.
  const char *lpi_dir = getenv("MAGPIE_LATE_PLAY_INDEX_DIR");
  LatePlayIndex *lpi =
      (lpi_dir && lpi_dir[0] && ft) ? late_play_index_create(lpi_dir, ft) : NULL;
  // MAGPIE_PP_PASS_ONLY=1: fan out and record ONLY the pass (kind 0), skipping
  // every play/exchange. Used to RE-LABEL a pass stratum cheaply: the mover's
  // pass is the one recorded move per position (solved via pp_playout_outcome:
  // opponent replies, then exact endgame), so the pass sub-model is refit on
  // model-refuted labels without re-solving the exact plays (which are
  // playout-independent). Pair with MAGPIE_VMODEL_BAGS + PLAYOUT_NO_PASS.
  const char *pass_only_env = getenv("MAGPIE_PP_PASS_ONLY");
  const bool pass_only =
      pass_only_env && pass_only_env[0] && pass_only_env[0] != '0';
  // MAGPIE_PP_PASS_SIXPASS=1: match a PASS to force-table cells by its six-pass
  // tally (pp_sixpass_diff) instead of its raw lead. Set when the force table's
  // K0_L7 cells are keyed on 6pass_d (so the tally extremes get floored ->
  // clean 1%/5% pass buckets).
  const char *pass_sixpass_env = getenv("MAGPIE_PP_PASS_SIXPASS");
  const bool pass_sixpass =
      pass_sixpass_env && pass_sixpass_env[0] && pass_sixpass_env[0] != '0';
  if (pass_only && worker->worker_index == 0)
    fprintf(stderr, "position_pool: PASS-ONLY recording (relabel mode)\n");
  // Index-driven no-progress backstop: stop when active_targets stops dropping
  // for a while — only unfillable cells remain (structural gaps with no indexed
  // plays, or stratum cells that can't get both a W and an L, which otherwise
  // loop forever and flood the recorder). Production drains to 0 and
  // STOP_ON_EXHAUST fires first; this only guards the genuinely-stuck tail.
  int lpi_last_active = 0x7fffffff;
  long lpi_stuck = 0;
  for (;;) {
    if (thread_control_get_status(tc) == THREAD_CONTROL_STATUS_USER_INTERRUPT) {
      break;
    }
    if (sd->stop_on_force_exhaust && ft != NULL &&
        force_table_is_exhausted(ft)) {
      break;  // recycle-until-exhausted: force table's active targets hit 0
    }
    if (lpi) {
      const int act = force_table_active_targets(ft);
      if (act < lpi_last_active) {
        lpi_last_active = act;
        lpi_stuck = 0;
      } else if (++lpi_stuck > 10000) {
        break;  // no drain progress -> only unfillable cells remain
      }
    }
    const long idx = atomic_fetch_add_explicit(&sd->position_pool_next, 1,
                                               memory_order_relaxed);
    const long pass = n > 0 ? idx / n : idx;
    if (!lpi && pass >= pp_max_passes) break;  // recycled MAGPIE_PP_MAX_PASSES times
    int i;
    const char *lpi_rack = NULL;
    if (lpi) {
      // Index-driven: sample a still-deficient cell -> a (position, rack) that
      // produces it. Returns false once all deficit is drained -> done.
      uint32_t lpi_pool = 0;
      if (!late_play_index_sample(
              lpi, (uint64_t)idx * 1000003ULL + (uint64_t)worker->worker_index,
              &lpi_pool, &lpi_rack)) {
        break;
      }
      i = (int)lpi_pool;
    } else {
      i = n > 0 ? (int)(idx % n) : (int)idx;
    }
    // Live progress at the -pf interval (like the standard autoplay progress
    // line): elapsed seconds + force-table cells still deficient (-> 0 == done).
    if (ft != NULL && sd->print_interval > 0 &&
        idx % sd->print_interval == 0) {
      const int act = force_table_active_targets(ft);
      const int tot = force_table_num_targets(ft);
      fprintf(stderr,
              "force_table: %.0fs  pass %ld  pos %ld  %d/%d cells remaining "
              "(%.1f%% filled)\n",
              ctimer_elapsed_seconds(&sd->timer), pass, idx, act, tot,
              tot > 0 ? 100.0 * (tot - act) / tot : 0.0);
    }
    const char *cgp = NULL;
    uint64_t pos_id = (uint64_t)i;
    const char *opp_leave = "";  // opponent's strategic leave (leave-preserving
                                 // oppswap); "" -> full swap
    if (!op) {
      cgp = position_pool_get_cgp(pp, i);
      if (!cgp) continue;
      pos_id = position_pool_get_id(pp, i);
      opp_leave = position_pool_get_opp_leave(pp, i);
    }

    // Per-position playout/solve budget (MAGPIE_PP_EG_MAX_SOLVES). Accumulates
    // across this position's rerolls; when it trips, break to the next position.
    int pos_playouts = 0;
    bool pos_capped = false;
    const int idx_gpp = index_build ? 1 : games_per_pos;
    for (int g = 0; g < idx_gpp; g++) {
      game_reset(gr->game);
      // Reset GameRunner fields normally cleared by game_runner_start, which we
      // bypass (mirrors t6_baseline_run_worker).
      gr->turn_number = 0;
      gr->force_draw = false;
      gr->force_triggered = false;
      gr->pending_force_target = NULL;
      gr->pending_force_diff = 0;
      gr->pending_force_player_index = 0;
      gr->pass_cycle_active = false;
      gr->pass_cycle_abandoned = false;
      gr->pass_cycle_n_moves = 0;
      gr->eb_active = false;
      gr->eb_forced_move = NULL;
      gr->eb_n_snaps = 0;
      gr->eb_actions_p0[0] = '\0';
      gr->eb_actions_p0_off = 0;
      gr->eb_actions_p1[0] = '\0';
      gr->eb_actions_p1_off = 0;

      // Seed per (worker, position, reroll) so re-rolls + POST (and the opener
      // setup's draws) diverge. Seeded before setup so the opener replay's
      // refill draws are deterministic per entry.
      game_seed(gr->game,
                (uint64_t)worker->worker_index * 0x9e3779b97f4a7c15ULL +
                    (uint64_t)idx * 1000003ULL + (uint64_t)g);
      if (op) {
        // Opener-conditioned: replay the opener to synthesize the board.
        if (!pp_setup_opener(worker, gr, fan_ml, post_ml,
                             opener_pool_get_rack(op, i),
                             opener_pool_get_score(op, i),
                             opener_pool_get_leave(op, i),
                             opener_pool_get_sign(op, i), i + g)) {
          break;  // rack undrawable or no matching opener: skip entry
        }
      } else {
        ErrorStack *es = error_stack_create();
        game_load_cgp(gr->game, cgp, es);
        if (!error_stack_is_empty(es)) {
          error_stack_destroy(es);
          break;  // unparseable CGP: skip this position entirely
        }
        error_stack_destroy(es);
      }
      gr->game_number = pos_id;
      // MAGPIE_VMODEL_PICK_TEST=1 (test hook, 2026-10-20): print what the per-bag
      // V-model picker (the one fill playouts use) chooses for this exact pool
      // position -- CGP carries the scoreless-turn count -- then skip it. Lets
      // the six-pass guard / winning pass-out be checked position by position.
      static int pick_test = -1;
      if (pick_test < 0) pick_test = getenv("MAGPIE_VMODEL_PICK_TEST") ? 1 : 0;
      if (pick_test) {
        const Move *pm = vmodel_endgame_pick_move(
            gr->game, sd->vmodels_by_bag, sd->vmodel_static_leaves,
            worker->worker_index, post_ml);
        StringBuilder *psb = string_builder_create();
        if (pm) string_builder_add_move(psb, game_get_board(gr->game), pm,
                                        game_get_ld(gr->game), false);
        const char *pkind = !pm ? "none"
                            : move_get_type(pm) == GAME_EVENT_PASS ? "PASS"
                            : move_get_type(pm) == GAME_EVENT_EXCHANGE ? "EXCH" : "PLAY";
        printf("[picktest] pos %llu zeros %d bag %d -> %s %s\n",
               (unsigned long long)pos_id,
               game_get_consecutive_scoreless_turns(gr->game),
               bag_get_letters(game_get_bag(gr->game)) + RACK_SIZE, pkind,
               pm ? string_builder_peek(psb) : "-");
        fflush(stdout);
        string_builder_destroy(psb);
        break;  // no playout: next position
      }

      const int on_idx = game_get_player_on_turn_index(gr->game);
      const int opp_idx = 1 - on_idx;
      // Rack injection. With a targeted rack pool, inject a sampled pool rack
      // via swap_player_rack (retry on undrawable); else if rerolls>0, random
      // re-roll. At low bag the own+bag pool is too small to draw an arbitrary
      // rack, so opp-swap widens the pool by returning opponent tiles to the bag
      // (inject, then redraw the opponent). Bag-gated so high-bag keeps the
      // opponent natural. Leave-preserving (task #24): return only the tiles the
      // opponent DREW last turn, keeping its strategic leave; fall back to a full
      // dump when no valid leave is available (bingo-out / join miss / old pool).
      // Index-build flip: pass 0 uses each board's own natural rack (no
      // injection — representative common-cell data); pass 1+ inject rare cover
      // racks for the tail natural play can't reach. The deficient gate skips
      // the natural-filled cells in the rare passes, so data stays natural-
      // weighted while rare racks only credit what natural missed.
      const bool idx_natural = index_build && !paired && (pass == 0);
      const bool do_inject =
          paired ? true
                 : (idx_natural ? false
                                : ((lpi_rack != NULL) || (sd->rack_pool != NULL) ||
                                   (rerolls > 0)));
      const int inj_unseen =
          bag_get_letters(game_get_bag(gr->game)) +
          rack_get_total_letters(
              player_get_rack(game_get_player(gr->game, opp_idx)));
      const bool oppswap = do_inject && inj_unseen <= oppswap_maxbag;
      if (oppswap &&
          (paired || !return_drawn_keep_leave(gr->game, opp_idx, opp_leave))) {
        return_rack_to_bag(gr->game, opp_idx);  // paired: opp_leave carries the
                                                // mover rack -> full opp dump
      }
      if (paired) {
        swap_player_rack(gr->game, on_idx, opp_leave);  // the exact paired rack
      } else if (idx_natural) {
        // no injection: use the board's own (natural) mover rack from the cgp
      } else if (lpi_rack) {
        swap_player_rack(gr->game, on_idx, lpi_rack);  // index-driven injection
      } else if (sd->rack_pool != NULL) {
        const int rpn = position_pool_count(sd->rack_pool);
        uint64_t rseed = (uint64_t)worker->worker_index * 0x9e3779b97f4a7c15ULL +
                         (uint64_t)idx * 1000003ULL + (uint64_t)g;
        for (int retry = 0; retry < 32 && rpn > 0; retry++) {
          rseed = rseed * 6364136223846793005ULL + 1442695040888963407ULL;
          const char *rk =
              position_pool_get_cgp(sd->rack_pool, (int)(rseed % (uint64_t)rpn));
          if (rk && swap_player_rack(gr->game, on_idx, rk)) {
            break;  // injected; on all-retry failure keep the loaded rack
          }
        }
      } else if (rerolls > 0) {
        return_rack_to_bag(gr->game, on_idx);
        draw_to_full_rack(gr->game, on_idx);
      }
      if (oppswap)
        draw_to_full_rack(gr->game, opp_idx);  // refill: the drawn count (leave
                                               // kept) or a full random rack

      if (fanout || index_build) {
        // Branch a playout per distinct (kind,score,leave) cell of the rack's
        // move list. Movegen once on gr->game; each branch clones the position
        // (game_duplicate), plays the move, and POSTs to end on the clone, so
        // gr->game stays intact for the next branch.
        const MoveGenArgs fga = {
            .game = gr->game,
            .move_list = fan_ml,
            .move_record_type = MOVE_RECORD_ALL,
            .move_sort_type = MOVE_SORT_EQUITY,
            .override_kwg = NULL,
            .eq_margin_movegen = 0,
            .target_equity = EQUITY_MAX_VALUE,
            .tiles_played_bv = NULL,
            .initial_tiles_bv = 0};
        generate_moves(&fga);
        const int nm = move_list_get_count(fan_ml);
        // Position-level values for the deficit gate (same for all branches):
        // unseen bag and pre-move score diff (move_score added per branch).
        const int g_opp = 1 - on_idx;
        const int gate_bag =
            bag_get_letters(game_get_bag(gr->game)) +
            rack_get_total_letters(player_get_rack(game_get_player(gr->game,
                                                                   g_opp)));
        const int pre_diff =
            equity_to_int(player_get_score(game_get_player(gr->game, on_idx))) -
            equity_to_int(player_get_score(game_get_player(gr->game, g_opp)));
        static _Thread_local char seen[PP_FANOUT_MAX][24];
        int nseen = 0;
        // Per-position endgame budget accumulator (wall-seconds spent solving
        // this position's branches); tightens the cap once exceeded.
        double eg_spent = 0.0;
        double rk_spent = 0.0;  // ranked-only picks' own budget (MAGPIE_PP_RANK_TOPK)
        // Natural-ratio crediting: a STRATUM cell is credited at most ONCE
        // per position (its target is a distinct-position count). Track the
        // stratum cell ordinals already credited by this position's fanned
        // plays; recording stays per-play. Feature cells stay count-based.
        // Fail-open on overflow (over-credit is harmless; 256 never hits —
        // a position reaches < 64 distinct stratum cells).
        int credited_cells[256];
        int n_credited = 0;
        // Refine: at most one bag-emptying play per (leave_len, window-side) per
        // position, so a blank's many bingos don't flood a cell with correlated
        // samples. [leave_len][0=loss window, 1=win window].
        bool ref_logged[8][2] = {{false}};
        // Round-robin the per-position record budget across leave lengths,
        // longest play (shortest leave) first, in force-fill mode. Movegen is
        // equity-sorted (MOVE_SORT_EQUITY), which at bag 8 buries the low-equity
        // long plays: the eg_max_solves budget is spent on the combinatorially
        // abundant short plays before the rare bag-emptying long plays are ever
        // reached (measured L2 at ~0.7% despite 100% of boards having an open
        // 5-line and 37% of racks making a 5-word). Emitting moves in rounds of
        // one-per-leave_len (L0..L7) gives every length equal footing so the
        // deficient-cell gate can balance them. Other modes (spread-log/refine,
        // which have their own per-leave_len caps) keep movegen order.
        static _Thread_local int rr_order[PP_FANOUT_MAX];
        int rr_n = 0;
        if (ft != NULL && !refine_mode && spread_fp == NULL) {
          static _Thread_local int by_len[8][PP_FANOUT_MAX];
          int by_len_n[8] = {0};
          int maxrep = 0;
          for (int m = 0; m < nm; m++) {
            const Move *bm = move_list_get_move(fan_ml, m);
            char lfb[RACK_SIZE + 2];
            pp_render_leave(bm, gr->game, lfb, sizeof(lfb));
            const int ll = (int)strlen(lfb);
            if (ll < 0 || ll > 7) continue;
            if (by_len_n[ll] < PP_FANOUT_MAX) by_len[ll][by_len_n[ll]++] = m;
            if (by_len_n[ll] > maxrep) maxrep = by_len_n[ll];
          }
          for (int r = 0; r < maxrep && rr_n < PP_FANOUT_MAX; r++)
            for (int ll = 0; ll < 8 && rr_n < PP_FANOUT_MAX; ll++)
              if (r < by_len_n[ll]) rr_order[rr_n++] = by_len[ll][r];
        } else {
          for (int m = 0; m < nm && rr_n < PP_FANOUT_MAX; m++) rr_order[rr_n++] = m;
        }
        // Index-build catalogs EVERY matching play, not the top-512 by equity:
        // the play that dumps tiles for 10 pts and KEEPS ?? (or holds both X's)
        // is buried far below the rack's bingos in equity order, yet it is the
        // only play that produces the rare feature cell. Quality is irrelevant —
        // the V-model learns it loses — so iterate all movegen moves and skip
        // the per-signature dedup (the cell decrement bounds the record count).
        // paired (set-cover worklist) iterates ALL plays like index-build, so a
        // buried low-equity target play (keep-??, dump-for-a-cell) isn't missed.
        const bool all_plays = index_build || paired;
        const int pp_iter_n = all_plays ? nm : rr_n;
        // fan-to-1-random (paired SOLVE path only): pre-pick ONE play per still-
        // deficient stratum cell, chosen by play-identity hash (blind to
        // outcome). This declusters the base rate (one representative play per
        // position per cell -> the CI counts distinct positions) and cuts
        // endgame solves ~5x vs solving every fanned play. Random, not fanout/
        // equity order, so it doesn't skew toward best-plays. Feature-only
        // deficient plays are still kept (count-based coverage). index_build
        // (catalog) still sees ALL plays -- it needs full sign/supply coverage.
        // Sized to the scanned window, which under feature fan-out is the whole
        // move list (up to vm_cap). Grown on demand, never shrunk; pp_keep_n is
        // how many entries are valid for THIS position.
        static _Thread_local bool *pp_keep = NULL;
        static _Thread_local int pp_keep_cap = 0;
        int pp_keep_n = 0;
        // Applies to BOTH the paired solve path (declusters the base rate) and
        // the index_build catalog (the scout only needs one HastyBot sign per
        // cell per position for p-hat + supply; ~9x fewer playouts + a ~9x
        // smaller on-disk catalog, so the full natural pool is affordable).
        const bool pp_fan1 =
            (paired || index_build) && ft != NULL && !refine_mode &&
            spread_fp == NULL;
        // Residual feature-coverage top-up: keep one representative play per
        // deficient FEATURE cell too (see the registration loop below). Off by
        // default so the natural fill stays fan-to-1-per-stratum.
        static _Thread_local int pp_feat_fan_cache = -1;
        if (pp_feat_fan_cache < 0)
          pp_feat_fan_cache = getenv("MAGPIE_PP_FEATURE_FANOUT") ? 1 : 0;
        const bool pp_feat_fan = pp_fan1 && pp_feat_fan_cache;
        // Set inside the pp_fan1 block below; read again by the emission loop.
        bool nonplay_fan = false;
        bool exch_feat = false;
        // Exchange picks, by move index. Not pp_keep: an exchange can sit past
        // PP_FEAT_MAX in the heap-ordered move list. At most one entry per
        // distinct exchange the rack offers (<=127), so the emission loop's
        // linear membership test runs <=127 times per position.
        int xpick[PP_XPICK_MAX];
        int n_xpick = 0;
        if (pp_fan1) {
          // Feature-fanout scans the full move list (rare keep-?? / keep-BB
          // plays are buried far below the top-512 by equity); the stratum-only
          // path keeps the 512 cap (a representative play is all declustering
          // needs, and the deep tail would only add solves).
          //
          // PASS and EXCHANGE are exempt from that cap. They are not plays and
          // must not compete for a slot in the play window: there is exactly one
          // pass per position and a handful of exchanges, they carry their own
          // strata (K0/K1), and dropping one costs a whole coefficient rather
          // than one of many interchangeable candidates. Measured before this
          // exemption: only 55.5% of catalogued positions and 79.0% of filled
          // positions yielded a pass row, 85.7% an exchange -- the design calls
          // for both from EVERY position.
          //
          // MAGPIE_PP_NONPLAY_FANOUT (default OFF since 2026-10-21; the main
          // fill's LABEL sets =1 explicitly -- an ON default made every other
          // caller remember =0, and two that did not each played out millions
          // of surplus pass rows) goes further, and PASS and
          // EXCHANGE are handled differently under it because they are
          // different problems.
          //
          // PASS is unconditional: one per position, no deficient-cell gate.
          // There is exactly one pass available and it is the baseline every
          // other move is judged against, so it costs one row and dropping it
          // costs a whole coefficient. With only the cap exemption it was still
          // behind the one-representative-per-deficient-cell pick, so a position
          // stopped emitting it once K0_L7 reached target -- measured on bag 16,
          // coverage was 100% for the first 120K pool positions and 71% after.
          //
          // EXCHANGE is force-table-driven, exactly like a play. Recording all
          // of them was overkill: ~99.91 distinct exchanges per position (exact
          // -- movegen walks canonical subsets, so multiplicities c_i give
          // prod(c_i+1)-1), which took bag 15 from ~18.9M to ~202M rows and its
          // LABEL stage from ~23m to ~4h, most of it re-measuring leaves that
          // were already covered.
          //
          // The reason the ordinary pick gave only 7 was NOT a cap. An exchange
          // registers against the cells pp_match_force_cells says it would
          // credit, and the filter below dropped every non-STRATUM cell unless
          // MAGPIE_PP_FEATURE_FANOUT was set. The exchange STRATA are just
          // K1_L0..K1_L6 -- seven cells, distinguished by leave LENGTH and
          // nothing else -- so one-per-cell is seven, and which of the ~14
          // same-length candidates you got was a uniform hash draw. The cells
          // that actually distinguish WHICH leave (leave_count_J, leave_pair_QZ,
          // ...) were invisible to it.
          //
          // So exchanges register against their FEATURE cells too, always, not
          // only under FEATURE_FANOUT. Feature rows carry their own `exchange`
          // column (bag 15's residual: 42,767 rows at exchange=0 and 49,707 at
          // exchange=1), so plays and exchanges never contend for the same
          // feature cell. The count per position is then whatever the force
          // table still needs -- larger early, decaying to ~7 as the rare-leave
          // cells fill -- instead of a fixed 7 or a fixed 100.
          //
          // Rows matching no cell are still emitted for PASS only; an exchange
          // that resolves nothing is skipped, same as a play.
          //
          // NOT in the catalog (index_build). NAT-CAT exists to count, per
          // cell, how many DISTINCT POSITIONS could supply it and what their
          // p_hat is -- both per-position quantities that one representative
          // answers exactly as well as a hundred. The cap exemption still
          // applies to it, so the catalog keeps its pass/exchange coverage.
          static _Thread_local int nonplay_fan_cache = -1;
          if (nonplay_fan_cache < 0) {
            const char *e = getenv("MAGPIE_PP_NONPLAY_FANOUT");
            nonplay_fan_cache = (e && e[0] == '1') ? 1 : 0;   // default OFF
          }
          nonplay_fan = nonplay_fan_cache && !index_build;
          exch_feat = nonplay_fan;
          static _Thread_local int feat_legacy_cap = -1;
          if (feat_legacy_cap < 0) {
            const char *e = getenv("MAGPIE_PP_FEAT_LEGACY_CAP");
            feat_legacy_cap = (e && e[0] == '1') ? 1 : 0;
          }
          const int capped = nm < PP_FEAT_MAX ? nm : PP_FEAT_MAX;
          // Feature fan-out: every move is eligible. Stratum-only: plays stop at
          // PP_FANOUT_MAX by design, pass/exchange at PP_FEAT_MAX.
          const int feat_win = feat_legacy_cap ? capped : nm;
          const int fcap = pp_feat_fan ? feat_win : PP_FANOUT_MAX;
          const int nlim = nm < fcap ? nm : fcap;
          const int nscan = pp_feat_fan ? feat_win : capped;
          if (nscan > pp_keep_cap) {
            pp_keep = realloc_or_die(pp_keep, sizeof(bool) * (size_t)nscan);
            pp_keep_cap = nscan;
          }
          for (int mm = 0; mm < nscan; mm++) pp_keep[mm] = false;
          pp_keep_n = nscan;
          if (pp_feat_fan) {
            int nb = rack_get_letter(
                player_get_rack(game_get_player(gr->game, on_idx)),
                BLANK_MACHINE_LETTER);
            if (nb > 2) nb = 2;
            g_pp_feat_pos[nb]++;
            g_pp_feat_nm[nb] += (uint64_t)nm;
            if (nm > PP_FEAT_MAX) g_pp_feat_over[nb]++;
            if (nscan < nm) g_pp_feat_trunc[nb]++;
          }
          int rc_ord[PP_FEAT_MAX];
          uint64_t rc_h[PP_FEAT_MAX];
          int rc_m[PP_FEAT_MAX];
          int rc_n = 0;
          for (int mm = 0; mm < nscan; mm++) {
            const Move *pv = move_list_get_move(fan_ml, mm);
            // Plays stop at the equity cap; pass/exchange are scanned wherever
            // they land in the list.
            const bool pv_np = move_get_type(pv) != GAME_EVENT_TILE_PLACEMENT_MOVE;
            // A pass needs no registration -- the emission loop lets it through
            // on its type -- and an exchange is registered by the separate pass
            // below, which scans the whole list and takes feature cells too.
            if (pv_np && nonplay_fan) continue;
            if (mm >= nlim && !pv_np) continue;
            char plf[RACK_SIZE + 2];
            pp_render_leave(pv, gr->game, plf, sizeof(plf));
            if ((int)strlen(plf) > 7) continue;
            const int pmsc = move_get_type(pv) == GAME_EVENT_TILE_PLACEMENT_MOVE
                                 ? equity_to_int(move_get_score(pv))
                                 : 0;
            int ped = pre_diff + pmsc;
            if (pass_sixpass && move_get_type(pv) == GAME_EVENT_PASS)
              ped = pp_sixpass_diff(gr->game, on_idx, pre_diff);
            const bool pex = move_get_type(pv) == GAME_EVENT_EXCHANGE;
            ForceTarget *mt[PP_FT_MAX];
            const int mn =
                pp_match_force_cells(ft, gr->game, pv, on_idx, ped, pex, mt,
                                     PP_FT_MAX);
            if (mn == 0) continue;
            // Register this play as a candidate representative for the cells it
            // credits. Default: STRATUM cells only (one representative play per
            // deficient stratum cell -> the CI counts distinct positions;
            // features get byproduct coverage). The matcher returns only
            // DEFICIENT cells, so a cell at target contributes no ord here.
            //
            // With MAGPIE_PP_FEATURE_FANOUT, ALSO register every deficient
            // FEATURE cell (pair/tile) it credits. This fixes rare-leave
            // starvation: the uniform one-per-stratum pick drops the keep-??,
            // keep-BB/CC, keep-QZ play (a rare leave is a tiny minority of the
            // stratum's plays, and once the stratum fills its plays vanish),
            // so blank/doubled/stranded-tile pair features never reach the EPV
            // floor and collapse in the fit. Registering per feature cell keeps
            // one representative rare-leave play per position. Feature cells are
            // count-based and the stratum still credits once (pp_credit_once),
            // so the stratum win% is unchanged -- only rare-feature COVERAGE is
            // added. Meant for a residual top-up pass (feature-only force
            // table), where the deficient-cell set is already just the rare
            // tail, so the extra kept plays are bounded to that tail.
            for (int k = 0; k < mn; k++) {
              const bool is_strat = (mt[k]->kind == FORCE_TARGET_STRATUM);
              if (!is_strat && !pp_feat_fan) continue;
              const int cord = force_table_target_index(ft, mt[k]);
              const uint64_t h = pp_splitmix64(
                  ((uint64_t)pos_id << 20) ^ ((uint64_t)(uint32_t)cord << 1) ^
                  (uint64_t)(uint32_t)mm);
              int slot = -1;
              for (int r = 0; r < rc_n; r++)
                if (rc_ord[r] == cord) {
                  slot = r;
                  break;
                }
              if (slot < 0) {
                if (rc_n < PP_FEAT_MAX) {
                  rc_ord[rc_n] = cord;
                  rc_h[rc_n] = h;
                  rc_m[rc_n] = mm;
                  rc_n++;
                }
              } else if (h < rc_h[slot]) {
                rc_h[slot] = h;
                rc_m[slot] = mm;
              }
            }
          }
          for (int r = 0; r < rc_n; r++) pp_keep[rc_m[r]] = true;

          // EXCHANGES: the same deficient-cell pick a play gets, with two
          // differences forced by what an exchange is.
          //
          //   - scanned over the WHOLE move list. fan_ml is a max-HEAP, not a
          //     sorted array (move_list_insert_spare_move up-heapifies and
          //     move_list_sort_moves is never called on this path), so a
          //     low-equity exchange can sit at any index, well past pp_keep's
          //     PP_FEAT_MAX width. Picks go in xpick[] instead, which the
          //     emission loop consults only for exchange moves -- at most ~127
          //     of them per position, so the linear membership test is cheap.
          //
          //   - registered against FEATURE cells, not just strata. This is the
          //     whole point: the exchange strata are K1_L0..K1_L6, seven cells
          //     keyed on leave LENGTH, so a stratum-only pick can never yield
          //     more than seven and cannot tell keeping AEINRT from keeping
          //     JQVWXZ. leave_count_* / leave_pair_* cells can, and feature
          //     rows carry their own `exchange` column, so an exchange and a
          //     play never contend for the same one.
          //
          // The result is self-limiting: a position emits as many exchanges as
          // the force table still has open cells for, which is large in the
          // early pool and decays toward seven as the rare-leave cells close.
          if (exch_feat) {
            int xc_ord[PP_XC_MAX];
            uint64_t xc_h[PP_XC_MAX];
            int xc_m[PP_XC_MAX];
            int xc_n = 0;
            for (int mm = 0; mm < nm; mm++) {
              const Move *pv = move_list_get_move(fan_ml, mm);
              if (move_get_type(pv) != GAME_EVENT_EXCHANGE) continue;
              char plf[RACK_SIZE + 2];
              pp_render_leave(pv, gr->game, plf, sizeof(plf));
              if ((int)strlen(plf) > 7) continue;
              ForceTarget *mt[PP_FT_MAX];
              // An exchange scores 0, so eff_diff is the position's pre_diff.
              const int mn = pp_match_force_cells(ft, gr->game, pv, on_idx,
                                                  pre_diff, true, mt,
                                                  PP_FT_MAX);
              for (int k = 0; k < mn; k++) {
                const int cord = force_table_target_index(ft, mt[k]);
                const uint64_t h = pp_splitmix64(
                    ((uint64_t)pos_id << 20) ^ ((uint64_t)(uint32_t)cord << 1) ^
                    (uint64_t)(uint32_t)mm);
                int slot = -1;
                for (int r = 0; r < xc_n; r++)
                  if (xc_ord[r] == cord) {
                    slot = r;
                    break;
                  }
                if (slot < 0) {
                  if (xc_n < PP_XC_MAX) {
                    xc_ord[xc_n] = cord;
                    xc_h[xc_n] = h;
                    xc_m[xc_n] = mm;
                    xc_n++;
                  }
                } else if (h < xc_h[slot]) {
                  xc_h[slot] = h;
                  xc_m[slot] = mm;
                }
              }
            }
            for (int r = 0; r < xc_n && n_xpick < PP_XPICK_MAX; r++) {
              bool dup = false;
              for (int q = 0; q < n_xpick; q++)
                if (xpick[q] == xc_m[r]) {
                  dup = true;
                  break;
                }
              if (!dup) xpick[n_xpick++] = xc_m[r];
            }
          }
        }
        // RANKED picks (MAGPIE_PP_RANK_TOPK=K, default 0 = off; 2026-11-07, for a
        // within-position ranking term): besides the cell picks, record the top K
        // plays by static equity, the best exchange and the best bingo (7 tiles
        // played) -- the moves that actually compete for the choice, incl. the
        // pass-vs-bingo / exchange cases. They are played out like any branch
        // (same opponent rack and bag order as the cell picks) but credit NO
        // force-table cell, so each cell's win% still rests on hash-picked moves
        // only. Not in the catalog (index_build). fan_ml is a max-heap, so scan it
        // all. pick column: 1 = cell pick, 2 = ranked, 3 = both.
        static _Thread_local int pp_rank_k = -1;
        if (pp_rank_k < 0) {
          const char *e = getenv("MAGPIE_PP_RANK_TOPK");
          pp_rank_k = (e && e[0]) ? atoi(e) : 0;
          if (pp_rank_k > PP_RANK_MAX) pp_rank_k = PP_RANK_MAX;
          if (pp_rank_k < 0) pp_rank_k = 0;
        }
        int rpick[PP_RANK_MAX + 2];
        int rcode[PP_RANK_MAX + 2];
        int n_rpick = 0;
        // First reroll only (g == 0): rerolls replay the same position with a new
        // bag order; repeating the ranked set there would multiply its cost.
        // MAGPIE_PP_RANK_ALL_REROLLS=1 ranks on every reroll (headroom test: each
        // ranked move's expected result over many deals, 2026-11-09).
        static _Thread_local int pp_rank_all = -1;
        if (pp_rank_all < 0) {
          const char *e = getenv("MAGPIE_PP_RANK_ALL_REROLLS");
          pp_rank_all = (e && e[0] == '1') ? 1 : 0;
        }
        if (pp_fan1 && !index_build && pp_rank_k > 0 && (g == 0 || pp_rank_all)) {
          int top[PP_RANK_MAX];
          int ntop = 0;
          int bx = -1, bb = -1;
          for (int mm = 0; mm < nm; mm++) {
            const Move *pv = move_list_get_move(fan_ml, mm);
            const game_event_t ty = move_get_type(pv);
            const Equity eq = move_get_equity(pv);
            if (ty == GAME_EVENT_EXCHANGE) {
              if (bx < 0 || eq > move_get_equity(move_list_get_move(fan_ml, bx)))
                bx = mm;
              continue;
            }
            if (ty != GAME_EVENT_TILE_PLACEMENT_MOVE) continue;
            if (move_get_tiles_played(pv) == RACK_SIZE &&
                (bb < 0 || eq > move_get_equity(move_list_get_move(fan_ml, bb))))
              bb = mm;
            // insertion into the top-K list (descending equity)
            int pos = ntop;
            while (pos > 0 &&
                   eq > move_get_equity(move_list_get_move(fan_ml, top[pos - 1])))
              pos--;
            if (pos < pp_rank_k) {
              const int last = ntop < pp_rank_k ? ntop : pp_rank_k - 1;
              for (int q = last; q > pos; q--) top[q] = top[q - 1];
              top[pos] = mm;
              if (ntop < pp_rank_k) ntop++;
            }
          }
          // rcode = the pick's rank, recorded as pick >> 2: 0..K-1 = equity rank among
          // plays, PP_RANK_MAX = best exchange, PP_RANK_MAX + 1 = best bingo (outside top K)
          for (int q = 0; q < ntop; q++) {
            rcode[n_rpick] = q;
            rpick[n_rpick++] = top[q];
          }
          if (bx >= 0) {
            rcode[n_rpick] = PP_RANK_MAX;
            rpick[n_rpick++] = bx;
          }
          if (bb >= 0) {
            bool dup = false;
            for (int q = 0; q < ntop; q++)
              if (top[q] == bb) dup = true;
            if (!dup) {
              rcode[n_rpick] = PP_RANK_MAX + 1;
              rpick[n_rpick++] = bb;
            }
          }
        }
        for (int oi = 0; oi < pp_iter_n &&
                         (all_plays || nseen < PP_FANOUT_MAX); oi++) {
          const int m = all_plays ? oi : rr_order[oi];
          bool cell_pick = true;   // pp_fan1: picked for an open force-table cell
          bool rank_pick = false;  // MAGPIE_PP_RANK_TOPK pick (credits nothing)
          int rank_code = 0;       // its rcode (pick >> 2)
          for (int q = 0; q < n_rpick; q++)
            if (rpick[q] == m) {
              rank_pick = true;
              rank_code = rcode[q];
              break;
            }
          // Mirror the registration exemption: the play cap must not discard a
          // pass/exchange that pp_keep marked from beyond it. pp_keep_n (the
          // scanned window) is the real bound either way.
          if (pp_fan1) {
            const int kcap = pp_feat_fan ? pp_keep_n : PP_FANOUT_MAX;
            const game_event_t mty = move_get_type(move_list_get_move(fan_ml, m));
            const bool m_pass = mty == GAME_EVENT_PASS;
            const bool m_exch = mty == GAME_EVENT_EXCHANGE;
            if (m_pass && nonplay_fan) {
              // unconditional: one pass per position, no cell gate
            } else if (m_exch && exch_feat) {
              // force-table-driven, but keyed on xpick rather than pp_keep so
              // it is not bounded by PP_FEAT_MAX. Only exchanges reach here.
              bool picked = false;
              for (int q = 0; q < n_xpick; q++)
                if (xpick[q] == m) {
                  picked = true;
                  break;
                }
              cell_pick = picked;
            } else {
              const bool m_np = m_pass || m_exch;
              cell_pick = m < pp_keep_n && (m_np || m < kcap) && pp_keep[m];
            }
            if (!cell_pick && !rank_pick) continue;
          }
          // MAGPIE_PP_EG_MAX_SOLVES spent on this position: only ranked picks go
          // on, as ranked-only (credit nothing). They never count toward the cap.
          if (pos_capped) {
            if (!rank_pick) continue;
            cell_pick = false;
          }
          const bool rank_only = rank_pick && !cell_pick;
          const Move *mv = move_list_get_move(fan_ml, m);
          if (pass_only && move_get_type(mv) != GAME_EVENT_PASS)
            continue;  // pass-only relabel: skip plays/exchanges
          char lf[RACK_SIZE + 2];
          pp_render_leave(mv, gr->game, lf, sizeof(lf));
          const int llen = (int)strlen(lf);
          if (!all_plays) {
            char key[24];
            snprintf(key, sizeof(key), "%d_%d_%s", (int)move_get_type(mv),
                     (int)equity_to_int(move_get_score(mv)), lf);
            bool dup_key = false;
            for (int s = 0; s < nseen; s++) {
              if (strcmp(seen[s], key) == 0) {
                dup_key = true;
                break;
              }
            }
            if (dup_key) continue;
            snprintf(seen[nseen++], sizeof(seen[0]), "%s", key);
          }
          // Experiment cell-cap: in spread-log mode only bag-emptying plays
          // whose (bag, leave_len) cell isn't full are solved+logged, so a large
          // natural pool yields ~equal N per play type (rare big-play cells fill
          // from the pool tail instead of being drowned by common small plays).
          if (spread_fp) {
            if ((7 - llen) < (gate_bag - 7)) continue;  // not bag-emptying
            if (spread_cap > 0 && gate_bag >= 0 && gate_bag < 16 && llen < 8 &&
                atomic_load_explicit(&g_spread_counts[gate_bag][llen],
                                     memory_order_relaxed) >= spread_cap)
              continue;
            if (tail_min > 0 && gate_bag >= 0 && gate_bag < 16 && llen < 8 &&
                atomic_load_explicit(&g_tail_lo[gate_bag][llen],
                                     memory_order_relaxed) >= tail_min &&
                atomic_load_explicit(&g_tail_hi[gate_bag][llen],
                                     memory_order_relaxed) >= tail_min)
              continue;  // both tails have enough samples — cell done
          }
          const int msc =
              move_get_type(mv) == GAME_EVENT_TILE_PLACEMENT_MOVE
                  ? equity_to_int(move_get_score(mv))
                  : 0;
          int eff_diff = pre_diff + msc;
          if (pass_sixpass && move_get_type(mv) == GAME_EVENT_PASS)
            eff_diff = pp_sixpass_diff(gr->game, on_idx, pre_diff);
          const bool is_exch_mv = move_get_type(mv) == GAME_EVENT_EXCHANGE;
          // Gate: force-table cells (T2-T6 spec) when loaded, else the per-leaf
          // leave_deficit. Skip the branch if no deficient cell would be
          // credited (no point spending a playout on a satisfied cell).
          ForceTarget *ftgts[PP_FT_MAX];
          int nft = 0;
          bool ref_lo = false, ref_hi = false;
          if (refine_mode) {
            // Cutoff-refine gate: solve this bag-emptying play only if its diff
            // is within +/-refine_w of the cell's original cutoff and that window
            // still needs samples. eff_diff is known from movegen, so every other
            // play is skipped before any endgame solve.
            if (gate_bag < 0 || gate_bag >= 16 || llen >= 8) continue;
            const int lc = refine_loss[gate_bag][llen];
            const int wc = refine_win[gate_bag][llen];
            ref_lo = eff_diff >= lc - refine_w && eff_diff <= lc + refine_w &&
                     refine_base[gate_bag][llen][0] +
                             atomic_load_explicit(&g_refine_lo[gate_bag][llen],
                                                  memory_order_relaxed) <
                         refine_min;
            ref_hi = eff_diff >= wc - refine_w && eff_diff <= wc + refine_w &&
                     refine_base[gate_bag][llen][1] +
                             atomic_load_explicit(&g_refine_hi[gate_bag][llen],
                                                  memory_order_relaxed) <
                         refine_min;
            if (ref_lo && ref_logged[llen][0]) ref_lo = false;  // already have one
            if (ref_hi && ref_logged[llen][1]) ref_hi = false;  // for this pos/side
            if (!ref_lo && !ref_hi) continue;
          } else if (ft != NULL) {
            nft = pp_match_force_cells(ft, gr->game, mv, on_idx, eff_diff,
                                       is_exch_mv, ftgts, PP_FT_MAX);
            // A PASS is recorded even when it matches no deficient cell. Every
            // credit loop below iterates ftgts[0..nft), so nft==0 records the
            // row and banks nothing -- the cells still fill on distinct
            // positions and the fill's stop condition is untouched.
            //
            // Exchanges and plays keep the gate: both are picked BECAUSE they
            // resolve an open cell, so one that resolves nothing is not worth a
            // playout when the next position offers another.
            // A RANKED-only pick (not a cell pick) is recorded and played out but
            // credits nothing: nft = 0 empties every credit loop below.
            if (rank_only) nft = 0;
            if (nft == 0 && !rank_only &&
                !(nonplay_fan && move_get_type(mv) == GAME_EVENT_PASS))
              continue;
            if (index_build) {
              // Stage-1 SIGN-AWARE catalog: HastyBot-play the position out (endgame
              // OFF -> pure greedy playout returning a real win/loss) to record the
              // SIGN, and tag whether eff_diff is inside the EG_CUTOFF contested band.
              //   band=0 (outside): HastyBot sign == exact -> a FINAL label, no solve.
              //   band=1 (inside):  contested -> the Stage-3 endgame solve refines it.
              // Credit per-(cell,side) via force_table_credit_game so BOTH the win and
              // loss sides of each stratum bank ~K*target candidates (load this catalog
              // force table with per_side = K*target); features stay count-based.
              // Sign sampling: if every cell this move matches has already
              // banked its quota of playout outcomes, emit the row WITHOUT
              // playing the game out. Membership and crediting are unaffected
              // (see pp_sign_cap_init).
              bool iwin = false, itie = false;
              bool ok = true;
              bool sampled = false;
              if (pp_sign_all_capped(ft, ftgts, nft)) {
                atomic_fetch_add_explicit(&g_pp_sign_skipped, 1,
                                          memory_order_relaxed);
              } else {
                Game *cg = game_duplicate(gr->game);
                play_move(mv, cg, NULL);
                int if0 = 0, if1 = 0;
                double ispent = 0.0;
                ok = pp_playout_outcome(
                    &es, er, eg_tc, cg, post_ml, worker->worker_index, on_idx,
                    /*endgame=*/false, eg_plies, eg_caps, eg_signstable_k, eg_diffgate,
                    eg_first_win,
                    eg_tt_frac, &ispent, eg_pos_budget, eg_overflow_cap, &iwin, &itie,
                    &if0, &if1, NULL,
                    sd->vmodel_bags_any_loaded ? sd->vmodels_by_bag : NULL,
                    sd->vmodel_static_leaves);
                game_destroy(cg);
                if (ok) {
                  sampled = true;
                  pp_sign_bump(ft, ftgts, nft);
                  atomic_fetch_add_explicit(&g_pp_sign_played, 1,
                                            memory_order_relaxed);
                }
              }
              if (ok) {
                const int sign =
                    !sampled ? PP_SIGN_UNSAMPLED : (itie ? 2 : (iwin ? 1 : 0));
                int band = 0;
                if (eg_cut_loaded && gate_bag >= 0 && gate_bag < 16 && llen < 8) {
                  band = (eff_diff >= eg_cut_lo[gate_bag][llen] &&
                          eff_diff <= eg_cut_hi[gate_bag][llen])
                             ? 1
                             : 0;
                }
                pp_index_emit(pp_index_fhs, pp_index_dir, worker->worker_index,
                              gate_bag, i, pos_id, gr->game, on_idx, mv, msc, lf,
                              llen, eff_diff, ft, ftgts, nft, sign, band);
                for (int fk = 0; fk < nft; fk++) {
                  if (pp_credit_once(ft, ftgts[fk], credited_cells,
                                     &n_credited)) {
                    force_table_credit_game(ft, ftgts[fk], eff_diff, iwin,
                                            itie);
                  }
                }
              }
              continue;
            }
          } else if (!leave_deficit_take(sd->leave_deficit, gate_bag, lf,
                                         eff_diff)) {
            continue;
          }
          Game *dg = game_duplicate(gr->game);
          if (traj_r && gr->trajectory_buf) {
            trajectory_game_buffer_reset(gr->trajectory_buf);
          }
          if (traj_r && gr->trajectory_buf)
            trajectory_game_buffer_set_next_pick(
                gr->trajectory_buf, (cell_pick ? 1 : 0) | (rank_pick ? 2 : 0) |
                                        (rank_pick ? rank_code << 2 : 0));
          eb_stage_trajectory_row(gr, gr->game, mv, on_idx);
          play_move(mv, dg, NULL);
          bool win = false, tie = false;
          int f0 = 0, f1 = 0, spread = -1000000;
          int proxy = -1000000;  // greedy proxy; logged with the solved spread
                                 // so the band offset can be calibrated.
          // Edge-prefilter: a cheap greedy playout gives a spread proxy; if it
          // lands in the middle band, skip the expensive solve (the over-sampled
          // slow-to-solve middle) and only count the position. Only near-edge
          // positions get the real solve+log, so the budget concentrates on the
          // rare tails that set the cutoffs. proxy = eff_diff - (mover - opp)
          // greedy final margin, same frame as the solved spread.
          if (edge_prefilter && spread_fp && gate_bag >= 0 && gate_bag < 16 &&
              llen < 8) {
            edge_ncell[gate_bag][llen]++;  // every bag-emptying candidate -> N
            Game *pg = game_duplicate(dg);
            bool pw = false, pt = false;
            int pf0 = 0, pf1 = 0;
            pp_playout_outcome(&es, er, eg_tc, pg, post_ml, worker->worker_index,
                               on_idx, false, eg_plies, eg_caps, eg_signstable_k,
                               eg_diffgate, eg_first_win,
                               eg_tt_frac, NULL, 0.0, 0.0, &pw, &pt,
                               &pf0, &pf1, NULL,
                               sd->vmodel_bags_any_loaded ? sd->vmodels_by_bag
                                                          : NULL,
                               sd->vmodel_static_leaves);
            game_destroy(pg);
            const int pm = (on_idx == 0) ? pf0 : pf1;
            const int po = (on_idx == 0) ? pf1 : pf0;
            proxy = eff_diff - (pm - po);
            if (proxy >= edge_lo && proxy <= edge_hi) {  // middle -> skip solve
              if (traj_r && gr->trajectory_buf)
                trajectory_game_buffer_discard(gr->trajectory_buf);
              game_destroy(dg);
              if (eg_max_solves > 0 && !rank_only &&
                  ++pos_playouts >= eg_max_solves) {
                pos_capped = true;
                if (n_rpick == 0) break;
              }
              continue;
            }
          }
          // Route solve vs HastyBot on the cell's [lo,hi] band: eff_diff inside
          // (contested) -> solve; outside (near-certain) -> HastyBot plays it
          // out (real outcome, never sign(diff)). No band loaded -> solve all.
          bool eg_solve = endgame;
          if (endgame && eg_cut_loaded && !refine_mode && gate_bag >= 0 &&
              gate_bag < 16 && llen < 8)
            eg_solve = (eff_diff >= eg_cut_lo[gate_bag][llen] &&
                        eff_diff <= eg_cut_hi[gate_bag][llen]);
          const bool committable = pp_playout_outcome(
              &es, er, eg_tc, dg, post_ml, worker->worker_index, on_idx,
              eg_solve,
              eg_plies, eg_caps, eg_signstable_k, eg_diffgate, eg_first_win,
              eg_tt_frac,
              // ranked-only picks keep their OWN per-position time budget, so they
              // never push the cell picks' solves into the overflow cap
              rank_only ? &rk_spent : &eg_spent, eg_pos_budget, eg_overflow_cap,
              &win, &tie, &f0, &f1,
              &spread,
              sd->vmodel_bags_any_loaded ? sd->vmodels_by_bag : NULL,
              sd->vmodel_static_leaves);
          // Log the solved bag-emptying play + bump its cell counter (the
          // bag-emptying filter + cell cap were applied pre-solve above). In
          // prefilter mode N is tracked in edge_ncell (bumped above), not here.
          if (spread_fp && spread != -1000000 && gate_bag >= 0 &&
              gate_bag < 16 && llen < 8) {
            if (refine_mode) {
              // Refine: log the diff + outcome (2=win/1=tie/0=loss) and bump the
              // window that admitted this play.
              fprintf(spread_fp, "%d,%d,%d,%d,%d\n", gate_bag, llen, eff_diff,
                      win ? 2 : (tie ? 1 : 0), spread);
              if (ref_lo) {
                atomic_fetch_add_explicit(&g_refine_lo[gate_bag][llen], 1,
                                          memory_order_relaxed);
                ref_logged[llen][0] = true;
              }
              if (ref_hi) {
                atomic_fetch_add_explicit(&g_refine_hi[gate_bag][llen], 1,
                                          memory_order_relaxed);
                ref_logged[llen][1] = true;
              }
            } else {
              fprintf(spread_fp, "%d,%d,%d,%d,%d\n", gate_bag, llen, eff_diff,
                      spread, proxy);
              if (!edge_prefilter)
                atomic_fetch_add_explicit(&g_spread_counts[gate_bag][llen], 1,
                                          memory_order_relaxed);
              if (tail_min > 0) {
                if (spread < tail_lo)
                  atomic_fetch_add_explicit(&g_tail_lo[gate_bag][llen], 1,
                                            memory_order_relaxed);
                else if (spread > tail_hi)
                  atomic_fetch_add_explicit(&g_tail_hi[gate_bag][llen], 1,
                                            memory_order_relaxed);
              }
            }
          }
          if (committable) {
            if (ft != NULL) {
              for (int kk = 0; kk < nft; kk++) {
                if (pp_credit_once(ft, ftgts[kk], credited_cells,
                                   &n_credited)) {
                  force_table_credit_game(ft, ftgts[kk], eff_diff, win, tie);
                }
              }
            }
            if (traj_r && gr->trajectory_buf) {
              trajectory_game_buffer_commit(traj_r, gr->trajectory_buf, f0, f1);
            }
          } else if (traj_r && gr->trajectory_buf) {
            trajectory_game_buffer_discard(gr->trajectory_buf);
          }
          game_destroy(dg);
          if (eg_max_solves > 0 && !rank_only && ++pos_playouts >= eg_max_solves) {
            pos_capped = true;
            if (n_rpick == 0) break;  // enough branches at this position — move on
          }
        }
      } else {
        if (traj_r && gr->trajectory_buf) {
          trajectory_game_buffer_reset(gr->trajectory_buf);
        }
        // Select the on-turn move via get_top_equity_move (HastyBot) directly —
        // NOT game_runner_play_move, whose autoplay path (sim / EB role forcing)
        // misbehaves on a loaded mid-game board. Stage the row, then play it.
        const Move *target =
            get_top_equity_move(gr->game, post_ml);
        eb_stage_trajectory_row(gr, gr->game, target, on_idx);
        play_move(target, gr->game, NULL);
        // POST: play out to game end (endgame solve at bag-empty if enabled).
        bool win = false, tie = false;
        int f0 = 0, f1 = 0;
        const bool committable = pp_playout_outcome(
            &es, er, eg_tc, gr->game, post_ml, worker->worker_index, on_idx,
            endgame, eg_plies, eg_caps, eg_signstable_k, eg_diffgate,
            eg_first_win, eg_tt_frac,
            NULL, 0.0, 0.0, &win, &tie, &f0, &f1, NULL,
            sd->vmodel_bags_any_loaded ? sd->vmodels_by_bag : NULL,
            sd->vmodel_static_leaves);
        (void)win;
        (void)tie;
        if (traj_r && gr->trajectory_buf) {
          if (committable) {
            trajectory_game_buffer_commit(traj_r, gr->trajectory_buf, f0, f1);
          } else {
            trajectory_game_buffer_discard(gr->trajectory_buf);
          }
        }
      }
      if (pos_capped) break;
    }
  }
  if (es) endgame_ctx_destroy(es);
  if (er) endgame_results_destroy(er);
  if (eg_tc) thread_control_destroy(eg_tc);
  if (spread_fp) fclose(spread_fp);
  for (int b = 0; b < PP_INDEX_MAX_BAG; b++)
    if (pp_index_fhs[b]) fclose(pp_index_fhs[b]);  // Stage-1 index shards
  if (lpi) late_play_index_destroy(lpi);
  // Edge-prefilter: dump per-(bag, leave_len) candidate counts so the analysis
  // has N (total, including skipped middle) for placing the tail quantile.
  if (edge_prefilter && eg_spread_log && eg_spread_log[0]) {
    char cp[512];
    snprintf(cp, sizeof(cp), "%s/counts.w%d.csv", eg_spread_log,
             worker->worker_index);
    FILE *cf = fopen(cp, "w");
    if (cf) {
      fprintf(cf, "bag,leave_len,n\n");
      for (int b = 0; b < 16; b++)
        for (int l = 0; l < 8; l++)
          if (edge_ncell[b][l])
            fprintf(cf, "%d,%d,%d\n", b, l, edge_ncell[b][l]);
      fclose(cf);
    }
  }
  move_list_destroy(post_ml);
  move_list_destroy(fan_ml);
}

void *autoplay_worker(void *uncasted_autoplay_worker) {
  AutoplayWorker *autoplay_worker = (AutoplayWorker *)uncasted_autoplay_worker;
  const AutoplayArgs *args = &autoplay_worker->args;
  GameRunner *game_runner1 = game_runner_create(autoplay_worker);
  init_sim_args_for_player(autoplay_worker, 0);
  init_sim_args_for_player(autoplay_worker, 1);

  // Phase 2 baseline mode: run task-driven loop instead of normal
  // autoplay. Returns when task file exhausted.
  if (autoplay_worker->shared_data->t6_baseline != NULL) {
    t6_baseline_run_worker(autoplay_worker, game_runner1);
    game_runner_destroy(game_runner1);
    return NULL;
  }

  // Position-pool mode (91-8 rack injection): load mid-game CGPs, or replay
  // openers (MAGPIE_OPENER_POOL), instead of fresh games.
  if (autoplay_worker->shared_data->position_pool != NULL ||
      autoplay_worker->shared_data->opener_pool != NULL) {
    position_pool_run_worker(autoplay_worker, game_runner1);
    game_runner_destroy(game_runner1);
    return NULL;
  }

  GameRunner *game_runner2 = NULL;
  switch (args->type) {
  case AUTOPLAY_TYPE_DEFAULT:
    if (args->use_game_pairs) {
      game_runner2 = game_runner_create(autoplay_worker);
    }
    autoplay_single_generation(autoplay_worker, game_runner1, game_runner2);
    game_runner_destroy(game_runner2);
    break;
  case AUTOPLAY_TYPE_LEAVE_GEN:
    autoplay_leave_gen(autoplay_worker, game_runner1);
    break;
  case AUTOPLAY_TYPE_PAT_GEN:
    autoplay_pat_gen(autoplay_worker, game_runner1);
    break;
  }

  game_runner_destroy(game_runner1);
  return NULL;
}

void parse_min_rack_targets(const AutoplayArgs *args,
                            const StringSplitter *split_min_rack_targets,
                            int *min_rack_targets, ErrorStack *error_stack) {
  int num_gens = string_splitter_get_number_of_items(split_min_rack_targets);
  for (int i = 0; i < num_gens; i++) {
    const char *item = string_splitter_get_item(split_min_rack_targets, i);
    if (is_string_empty_or_whitespace(item)) {
      error_stack_push(
          error_stack, ERROR_STATUS_AUTOPLAY_MALFORMED_MINIMUM_LEAVE_TARGETS,
          get_formatted_string("found an empty value for one or more of the "
                               "minimum rack targets: %s",
                               args->num_games_or_min_rack_targets));
      return;
    }
    min_rack_targets[i] = string_to_int(item, error_stack);
    if (!error_stack_is_empty(error_stack) || min_rack_targets[i] < 0) {
      error_stack_push(
          error_stack, ERROR_STATUS_AUTOPLAY_MALFORMED_MINIMUM_LEAVE_TARGETS,
          get_formatted_string("failed to parse minimum rack targets: %s",
                               args->num_games_or_min_rack_targets));
      return;
    }
  }
}

void valid_autoplay_results_options(const AutoplayResults *autoplay_results,
                                    const AutoplayArgs *args,
                                    ErrorStack *error_stack) {
  const uint64_t options = autoplay_results_get_options(autoplay_results);
  if (options == 0) {
    return;
  }
  // The other recorders accumulate per-leave or per-rack statistics that game
  // pairs would double-count. The positions recorder does not: it records each
  // turn independently and carries its own game and pair numbers, so it is
  // meaningful alongside pairing.
  const uint64_t pairable_options =
      autoplay_results_build_option(AUTOPLAY_RECORDER_TYPE_GAME) |
      autoplay_results_build_option(AUTOPLAY_RECORDER_TYPE_POSITION);
  if ((options & ~pairable_options) != 0 && args->use_game_pairs) {
    error_stack_push(
        error_stack, ERROR_STATUS_AUTOPLAY_INVALID_OPTIONS,
        string_duplicate("the game pairs setting can only be used with the "
                         "games and positions recorders"));
    return;
  }
  // A first divergence is a pair's: without pairs nothing would be kept.
  if (autoplay_results_keeps_first_divergences(autoplay_results) &&
      !args->use_game_pairs) {
    error_stack_push(
        error_stack, ERROR_STATUS_AUTOPLAY_INVALID_OPTIONS,
        string_duplicate("divergentpositions keeps each game pair's first "
                         "divergence, so it needs game pairs (-gp true)"));
    return;
  }
}

int autoplay_solver_num_threads(int total_num_threads,
                                int num_concurrent_games) {
  if (num_concurrent_games < 1) {
    num_concurrent_games = 1;
  }
  const int share = total_num_threads / num_concurrent_games;
  return share > 1 ? share : 1;
}

void autoplay(const AutoplayArgs *args, AutoplayResults *autoplay_results,
              ErrorStack *error_stack) {
  valid_autoplay_results_options(autoplay_results, args, error_stack);
  if (!error_stack_is_empty(error_stack)) {
    return;
  }

  const bool is_leavegen_mode = args->type == AUTOPLAY_TYPE_LEAVE_GEN;
  const bool is_patgen_mode = args->type == AUTOPLAY_TYPE_PAT_GEN;
  autoplay_results_set_play_chooser_config(
      autoplay_results, args->use_play_chooser, args->time_control_seconds,
      args->overtime_penalty_points, args->overtime_period_seconds);
  int num_gens = 1;
  int *min_rack_targets = NULL;
  uint64_t *pat_games_per_gen = NULL;
  uint64_t first_gen_num_games;
  if (is_patgen_mode) {
    // The first argument is a comma-separated list of games per generation.
    StringSplitter *split_games_per_gen =
        split_string(args->num_games_or_min_rack_targets, ',', false);
    num_gens = string_splitter_get_number_of_items(split_games_per_gen);
    pat_games_per_gen = malloc_or_die(sizeof(uint64_t) * (size_t)num_gens);
    for (int gen_index = 0; gen_index < num_gens; gen_index++) {
      pat_games_per_gen[gen_index] = string_to_uint64(
          string_splitter_get_item(split_games_per_gen, gen_index),
          error_stack);
      if (!error_stack_is_empty(error_stack) ||
          pat_games_per_gen[gen_index] == 0) {
        error_stack_push(
            error_stack, ERROR_STATUS_AUTOPLAY_MALFORMED_NUM_GAMES,
            get_formatted_string(
                "failed to parse the games per generation (every generation "
                "needs at least one game): %s",
                args->num_games_or_min_rack_targets));
        string_splitter_destroy(split_games_per_gen);
        free(pat_games_per_gen);
        return;
      }
    }
    string_splitter_destroy(split_games_per_gen);
    first_gen_num_games = pat_games_per_gen[0];
  } else if (is_leavegen_mode) {
    StringSplitter *split_min_rack_targets =
        split_string(args->num_games_or_min_rack_targets, ',', false);
    num_gens = string_splitter_get_number_of_items(split_min_rack_targets);
    min_rack_targets = malloc_or_die((sizeof(int)) * (num_gens));
    parse_min_rack_targets(args, split_min_rack_targets, min_rack_targets,
                           error_stack);
    string_splitter_destroy(split_min_rack_targets);
    if (!error_stack_is_empty(error_stack)) {
      free(min_rack_targets);
      error_stack_push(
          error_stack, ERROR_STATUS_AUTOPLAY_MALFORMED_MINIMUM_LEAVE_TARGETS,
          get_formatted_string("failed to parse minimum rack targets: %s",
                               args->num_games_or_min_rack_targets));
      return;
    }
    first_gen_num_games =
        args->leavegen_max_games > 0 ? args->leavegen_max_games : UINT64_MAX;
  } else {
    first_gen_num_games =
        string_to_uint64(args->num_games_or_min_rack_targets, error_stack);
    if (!error_stack_is_empty(error_stack)) {
      error_stack_push(error_stack, ERROR_STATUS_AUTOPLAY_MALFORMED_NUM_GAMES,
                       get_formatted_string(
                           "failed to parse the specified number of games: %s",
                           args->num_games_or_min_rack_targets));
      return;
    }
  }

  ThreadControl *thread_control = args->thread_control;

  autoplay_results_reset(autoplay_results);

  KLV *klv = NULL;
  bool show_divergent_results = args->use_game_pairs;
  if (is_leavegen_mode) {
    // We can use player index 0 here since it is guaranteed that
    // players share the the KLV.
    klv = players_data_get_klv(args->game_args->players_data, 0);
    show_divergent_results = false;
  } else if (is_patgen_mode) {
    // Like leavegen, patgen never uses game pairs.
    show_divergent_results = false;
  }

  const int autoplay_num_threads = args->num_threads;

  AutoplayResults **autoplay_results_list =
      malloc_or_die((sizeof(AutoplayResults *)) * (autoplay_num_threads));

  AutoplaySharedData *shared_data = autoplay_shared_data_create(
      args, autoplay_num_threads, first_gen_num_games, autoplay_results,
      autoplay_results_list, klv, num_gens, min_rack_targets,
      args->forced_racks, args->num_forced_racks, error_stack);
  if (!error_stack_is_empty(error_stack)) {
    free(autoplay_results_list);
    free(min_rack_targets);
    free(pat_games_per_gen);
    return;
  }

  // Every worker plays a game at a time, and a worker the run has no game
  // for exits before it plays one, so the run plays this many games at once.
  int num_concurrent_games = autoplay_num_threads;
  if (!is_leavegen_mode && !is_patgen_mode &&
      first_gen_num_games < (uint64_t)num_concurrent_games) {
    num_concurrent_games = (int)first_gen_num_games;
  }
  shared_data->solver_num_threads = autoplay_solver_num_threads(
      args->total_num_threads, num_concurrent_games);

  if (is_patgen_mode) {
    // We can use player index 0 here since it is guaranteed that the
    // players share the PAT weights (see impl_pat_gen).
    PATWeights *pat = players_data_get_pat(args->game_args->players_data, 0);
    if (!pat) {
      log_fatal("patgen started without PAT weights loaded");
    }
    shared_data->pat_gen_shared_data = pat_gen_shared_data_create(
        pat, args->data_paths, args->pat_gen_output_name, autoplay_num_threads,
        num_gens, pat_games_per_gen, args->pat_label_plies);
  }

  AutoplayWorker **autoplay_workers =
      malloc_or_die((sizeof(AutoplayWorker *)) * (autoplay_num_threads));
  cpthread_t *worker_ids =
      malloc_or_die((sizeof(cpthread_t)) * (autoplay_num_threads));

  for (int thread_index = 0; thread_index < autoplay_num_threads;
       thread_index++) {
    autoplay_workers[thread_index] = autoplay_worker_create(
        args, autoplay_results, thread_index, shared_data);
    autoplay_results_list[thread_index] =
        autoplay_workers[thread_index]->autoplay_results;
    cpthread_create(&worker_ids[thread_index], autoplay_worker,
                    autoplay_workers[thread_index]);
  }

  autoplay_results_set_status_data(
      autoplay_results, autoplay_results_list, autoplay_num_threads, false,
      args->human_readable, show_divergent_results);

  for (int thread_index = 0; thread_index < autoplay_num_threads;
       thread_index++) {
    cpthread_join(worker_ids[thread_index]);
  }

  // The stats have already been combined in leavegen mode
  if (!is_leavegen_mode) {
    autoplay_results_consolidate(autoplay_results_list, autoplay_num_threads,
                                 autoplay_results);
  }

  autoplay_results_set_status_data(autoplay_results, NULL, 0, true,
                                   args->human_readable,
                                   show_divergent_results);

  free(autoplay_results_list);

  for (int thread_index = 0; thread_index < autoplay_num_threads;
       thread_index++) {
    autoplay_worker_destroy(autoplay_workers[thread_index]);
  }

  // The trained weights live in the players_data-owned PATWeights object,
  // which every position load re-reads, so no reload is needed; write the
  // final weights under the plain output name for convenience.
  if (is_patgen_mode) {
    pat_write(shared_data->pat_gen_shared_data->pat, args->data_paths,
              args->pat_gen_output_name, error_stack);
  }

  free(autoplay_workers);
  free(worker_ids);
  char *postgen_error = NULL;
  if (shared_data->leavegen_shared_data) {
    postgen_error = shared_data->leavegen_shared_data->postgen_error;
    shared_data->leavegen_shared_data->postgen_error = NULL;
  }
  autoplay_shared_data_destroy(shared_data);
  free(min_rack_targets);
  free(pat_games_per_gen);

  // Only reload KLV if it was modified during leavegen
  if (is_leavegen_mode) {
    players_data_reload(args->game_args->players_data, PLAYERS_DATA_TYPE_KLV,
                        args->data_paths, error_stack);
  }
  if (postgen_error) {
    error_stack_push(error_stack, ERROR_STATUS_RW_WRITE_ERROR, postgen_error);
  }

  if (args->print_results) {
    char *autoplay_results_string = autoplay_results_to_string(
        autoplay_results, args->human_readable, show_divergent_results);
    thread_control_print(thread_control, autoplay_results_string);
    free(autoplay_results_string);
  }
}
