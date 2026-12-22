#include "heat_pick.h"

#include "../compat/cpthread.h"
#include "../compat/ctime.h"
#include "../ent/endgame_results.h"
#include "endgame.h"
#include "../def/game_history_defs.h"
#include "../def/move_defs.h"
#include "../def/rack_defs.h"
#include "../ent/bag.h"
#include "../ent/board.h"
#include "../ent/equity.h"
#include "../ent/game.h"
#include "../ent/move.h"
#include "../ent/player.h"
#include "../ent/rack.h"
#include "../str/move_string.h"
#include "../str/letter_distribution_string.h"
#include "../str/rack_string.h"
#include "../util/io_util.h"
#include "../util/string_util.h"
#include "../ent/bai_result.h"
#include "../ent/sim_args.h"
#include "../ent/thread_control.h"
#include "autoplay.h"
#include "bai.h"
#include "census_play_scores.h"
#include "random_variable.h"
#include "gameplay.h"
#include "heat_census.h"
#include "move_gen.h"
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static cpthread_mutex_t heat_pick_mutex = CPTHREAD_MUTEX_INITIALIZER;
static bool heat_pick_inited = false;
static bool heat_pick_on = false;
static int heat_pick_player = 0;
static int heat_pick_k = 10;
static int heat_pick_racks = 2000;
static double heat_pick_lambda = 1.0;
// MAGPIE_HEAT_PICK_MODE: "opp" (default) equity - lambda * E[opp best reply
// equity]; "both" score - E[opp best reply score] + E[own best next play
// score] (the own next rack = leave + draws, on the board after the move; no
// leave values on either side, the next plays stand in for them).
static bool heat_pick_both = false;
// "vmh": 1 - E[the opponent's win probability], their reply on each rack
// chosen by the bot's bag model (MAGPIE_VMODEL_BAGS) for their bag. A turn
// where some candidate's opponent bag has no model (or nothing scoreable)
// falls back to the "opp" value for every candidate of that turn.
static bool heat_pick_vmh = false;
static const VModelHier *const *heat_pick_vmh_by_bag = NULL;
static VmhStaticFn heat_pick_vmh_static = NULL;
static void *heat_pick_vmh_static_ctx = NULL;
static _Atomic uint64_t heat_pick_vmh_turns = 0;
static _Atomic uint64_t heat_pick_vmh_fallback = 0;
// "ply3": a sampled 3-ply lookahead with the bag models. Candidates: the
// mover's top K moves by model win%. Each of MAGPIE_HEAT_PICK_SAMPLES samples
// deals the opponent a rack (the leave prior when MAGPIE_HEAT_PICK_PRIOR is
// set, else uniform) from the tiles unseen to the mover; for every candidate
// (the same samples for each) the mover plays it and draws, the opponent
// replies -- HastyBot's best static equity, or with MAGPIE_HEAT_PICK_OPP=model
// the move their bag model rates best for them -- and the mover's value is
// their bag model's best win% over their next moves on that board (1 / 0.5 /
// 0 when the game has ended). A turn where a needed model is missing is left
// to HastyBot (NULL).
static bool heat_pick_ply3 = false;
static bool heat_pick_ply3_model_opp = false;
static int heat_pick_samples = 200;
static _Atomic uint64_t heat_pick_ply3_nomodel = 0;
// ply3 lines stopped at the last model turn because the candidate, or the
// opponent's reply, emptied the bag.
static _Atomic uint64_t heat_pick_ply3_trunc_cand = 0;
static _Atomic uint64_t heat_pick_ply3_trunc_reply = 0;
// "shift": the mover's bag model with the opponent's reply on this board.
// Candidates: the mover's top K moves by model win%. For each, the census of
// the opponent's racks (the leave prior when set) gives the distribution of
// their best reply's score s on this board; the candidate's value is
//   sum over s of P(s) * model win%(leave, lead after the move - s + E_typ)
// where E_typ is the typical best reply score at the mover's bag
// (MAGPIE_HEAT_PICK_ETYP, lines "bag_key,mean"): the model's lead already
// includes a typical reply, so only this board's excess counts.
// MAGPIE_HEAT_PICK_ETYP_LOG=<file>: calibration -- for each turn, log
// "bag_key,E[best reply score]" for the top static-equity move and leave the
// turn to HastyBot (NULL), so the logged boards are HastyBot's.
static bool heat_pick_shift = false;
static double heat_pick_etyp[HEAT_VMH_BAGS];
static bool heat_pick_etyp_have[HEAT_VMH_BAGS];
static FILE *heat_pick_etyp_log = NULL;
// 2026-12-15 (user: "what if it used the leave of the bot instead, the bag of the tile count the
// bot's leave count and the negative spread of hastybot's play" -> "try it"):
// MAGPIE_HEAT_PICK_CENSUS_REPLYBAG=<"bag_key,mean" table keyed by HastyBot's REPLY bag, from
// bot-vs-HastyBot games, runs/reply_stats_*>: a censused move's value =
//   sum over s of P(s) * model[K](bot's leave, lead after the move - s + typical[K])
// with K = the bag at HastyBot's reply (after the move's draw; exchange / pass: unchanged), not
// the current turn's model (nor bag 91 on the empty board). Empty board + exchange / pass (the
// board stays empty, nothing to expose): T1's own value. No K model / typical -> the old value.
static bool heat_pick_census_replybag = false;
static double heat_pick_etyp_reply[HEAT_VMH_BAGS];
static bool heat_pick_etyp_reply_have[HEAT_VMH_BAGS];
static _Atomic uint64_t heat_pick_replybag_moves = 0;
static _Atomic uint64_t heat_pick_replybag_fallback = 0;
static _Atomic uint64_t heat_pick_shift_turns = 0;
static _Atomic uint64_t heat_pick_shift_noetyp = 0;
static _Atomic uint64_t heat_pick_shift_censused = 0;
// MAGPIE_HEAT_PICK_SCREEN=N: the census runs on the model's top N moves only
// (0, the default: on every move).
static int heat_pick_screen = 0;
// MAGPIE_HEAT_PICK_ROOT=shift (with mode ply3): ply3's K candidates are the
// top K by shifted win% (shift_rank) instead of by plain model win%, and a
// line that empties the bag takes the candidate's shifted value.
static bool heat_pick_root_shift = false;
// 2026-12-11 (user: "do 1-3"):
// MAGPIE_HEAT_PICK_RULES=1 (ply3): the production bag picker's rules
// (autoplay_vmh_rules_pick) everywhere the bot chooses a move. In the playouts
// the opponent's reply and the mover's next turn are that picker's moves
// (pass included, six-pass guards, strategy 2 under MAGPIE_PICK_STRATEGY2=1).
// At the root a pass is a candidate when it survives the guards and the pass
// filter (a winning pass-out is played at once), exchanges only when the
// standoff guard allows them, and the final choice takes the Woogles bot's
// spread rules (vbot_server.py): chosen win% < 1% or > 99%, or a pass at
// < 10%, -> the spread model's pick among the candidates; otherwise
// strategy 2's tie rule (MAGPIE_TIE_DELTA, default 0.001) among the
// candidates within delta of the best.
static bool heat_pick_rules = false;
static double heat_pick_tie_delta = 0.001;
// MAGPIE_HEAT_PICK_EXCH=N: N more candidates, the best exchanges by the root
// ranking that are not already among the K (default 0).
static int heat_pick_exch_reserve = 0;
// MAGPIE_HEAT_PICK_RACE=1: race the candidates instead of SAMPLES lines each
// (SAMPLES becomes the most lines one candidate gets). Rounds of _RACE_BATCH
// worlds (default 50) for the candidates still in, all in the same worlds;
// from _RACE_MIN worlds (default 100) a candidate drops out once its paired
// mean difference from the leader + _RACE_Z (default 2.576) standard errors
// is below 0; the race ends when one is left or when every one left is within
// _RACE_TIE (default 0.005) of the leader by that bound.
static bool heat_pick_race = false;
static int heat_pick_race_batch = 50;
static int heat_pick_race_min = 100;
static double heat_pick_race_z = 2.576;
static double heat_pick_race_tie = 0.005;
// 2026-12-18 MAGPIE_HEAT_PICK_RACE_MODE (BAI race; user "figure out a good solution, not a
// guess" -> "ok" to an A/B): magpie's top-two samples to find the exact best arm, but the tie
// stop needs every arm ruled out of beating the leader by > _RACE_TIE, so near-twins (BAUD /
// DAUB 83K lines each) ate the race while the arm blocking the stop ((J)UT, 222 lines, bound
// +3.0) never got lines. Sampling and stopping now share one epsilon-good bound per arm:
//   kllucb (2, DEFAULT from live35) paired KL-LUCB-eps: bound = bounded-support KL-UCB (Honda &
//          Takemura K_inf) of x = (arm - leader + 1) / 2 over every shared line, level z^2 / 2
//          (= the Gaussian rule's nominal confidence); challenger = the arm with the highest
//          bound; half of each round leader, half challenger; stop when every bound < _RACE_TIE
//   gk16   (0) magpie's challenger, Gaussian paired tie bound (live33)
// Survey 12-18 (runs/race_mode_survey128, 128 thr, 31 live positions; user "kllucb is fine"):
// stalled races 110.7 s -> 58.1 s mean (-52.6, se 15.8), normal 18.7 -> 15.8 s (-2.8, se 2.9),
// same pick 28/31. The third mode tested, ebtc (EB-TC-eps), was removed in live35.
static int heat_pick_race_mode = 2;
// MAGPIE_HEAT_PICK_BAI=1 (with RACE=1; user 12-14 "ok"): the race is magpie's
// best-arm identification (bai.h: top-two IDS sampling, GK16 stopping test
// with delta _BAI_DELTA, default 0.01; paired on shared worlds) instead of the
// drop-out rounds above. Every candidate gets _RACE_MIN lines first; at most
// SAMPLES x candidates lines in all. A line's sample is its win% blended with
// its spread (sim_utility_blend: weights 1 and _BAI_WSPREAD, default 0 = pure
// win%; sigmoid scale _BAI_SCALE points, default 100); the spread is the
// line's projected lead (LINE=sum only). With _BAI_WSPREAD > 0 the blend
// decides ties and decided games, so the root spread rules are off.
static bool heat_pick_bai = false;
static double heat_pick_bai_wspread = 0.0;
static double heat_pick_bai_scale = 100.0;
static double heat_pick_bai_delta = 0.01;
// 2026-12-21 (user: "figure out when the game is hopeless and save spread"): MAGPIE_HEAT_PICK_LOST_CUT,
// best win% below it = decided as lost -> the spread model picks (live37: fixed 0.01). zb matches:
// 0 of 70 games won after a claim < 5%.
static double heat_pick_lost_cut = 0.01;
// MAGPIE_HEAT_PICK_SEED: mixed into every turn's seed, so a check run can use
// worlds independent of another run on the same position (0 = unchanged).
static uint64_t heat_pick_seed_salt = 0;
// 2026-12-11 (user: "try the heatmap at each turn in 3-ply"):
// MAGPIE_HEAT_PICK_NEST=1 (ply3): in the playouts the opponent's reply and the
// mover's next turn are chosen by shifted win% too. Every move of the player
// on turn is scored by their bag model; the moves within
// MAGPIE_HEAT_PICK_NEST_GAP (default 0.3) of the best on the logit scale get
// the census (uniform racks for the other side), and the best shifted one is
// played. The line's value is the mover's next move's shifted win% (the
// opponent's reply to it estimated by the census, not played). With
// heat_pick_rules a pass the production picker chooses is still played, and
// exchanges only when its standoff guard allows them. 0.3: the shifted best
// at the root was within 0.245 of the plain best on 51 bot positions
// (runs/heatpick_check, shift_gap.py).
static bool heat_pick_nest = false;
static double heat_pick_nest_gap = 0.3;
// MAGPIE_HEAT_PICK_NEST_MAX=N (2026-12-11, user: "a setting to limit the
// number of followup heatmaps"): at most N censuses per nested choice -- the
// moves within the gap taken best plain model win% first. 0 = no cap.
static int heat_pick_nest_max = 0;
// MAGPIE_HEAT_PICK_NEST_K_EQUITY=M (2026-12-11, user: "does it at least take
// the top 10 from equity, win % model"): each nested choice also censuses the
// top M moves by static equity (inside the gap or not, no duplicates), on top
// of the plain model's moves within the gap (capped by NEST_MAX). 0 = none.
static int heat_pick_nest_k_equity = 0;
// 2026-12-11 (user: "the player's turn should work the same way as the nested
// turns, besides the number of candidates"): each nested choice is made as the
// root's -- a pass that wins outright is played; the candidates are the model
// moves within the gap (NEST_MAX), the equity top (NEST_K_EQUITY), up to
// MAGPIE_HEAT_PICK_NEST_EXCH more exchanges (default 3, as the root's
// reserve; when exchanges are allowed) and the pass (when the pass rules
// allow it, valued on its census as kind 0 with the whole rack); then the
// root's final rules (spread model when decided, strategy 2 tie rule).
static int heat_pick_nest_exch = 3;
static _Atomic uint64_t heat_pick_nest_choices = 0;
// MAGPIE_HEAT_PICK_NEST_OPP=heat|model|equity (2026-12-12, user: "use heatmap for
// bestbot, static equity for hastybot"): how the opponent's reply inside a
// nested line is chosen. heat (default) = the nested choice above; model = the
// production bag picker (as without nesting); equity = the static-equity top.
// The mover's next turn stays nested either way.
enum { NEST_OPP_HEAT = 0, NEST_OPP_MODEL = 1, NEST_OPP_EQUITY = 2 };
static int heat_pick_nest_opp = NEST_OPP_HEAT;
static _Atomic uint64_t heat_pick_nest_censused = 0;
// MAGPIE_HEAT_PICK_THREADS=N: the playout lines of one pick on N threads (the
// caller + N-1 pool workers; default 1). For one game at a time (the heatpick
// command, the Woogles bot), not for autoplay's many games. Each world's tiles
// come from its own seed (turn seed, world number), so the worlds do not
// depend on the thread count.
static int heat_pick_threads = 1;
// MAGPIE_HEAT_PICK_TIME_LIMIT=S (race only): no new batch once S seconds have
// passed since the pick began (root ranking included); the leader among the
// candidates still in is played. 0 (default): no limit.
static double heat_pick_time_limit = 0.0;
// 2026-12-11 (user: "use the current turn's model but add in the player's next
// 2 scores and subtract the opponent's next 2 scores" -- "at least try it"):
// MAGPIE_HEAT_PICK_LINE=sum (ply3): after the candidate, LINE_TURNS (default
// 2) turns each -- opponent, mover, opponent, mover -- chosen as the ply3
// replies are (rules picker or bag model), and the line's value is the
// CURRENT turn's model on an empty leave (a fresh draw follows: typical own
// scoring) at lead = lead after the candidate + sum over the mover's turns of
// (score - typical) - sum over the opponent's turns of (score - typical);
// typical = the typical best reply score at that turn's bag
// (MAGPIE_HEAT_PICK_ETYP, nearest bag when missing). No model estimate is
// maximised inside the line: only real points enter it. A line ends early when
// the game ends (1 / 0.5 / 0) or the bag empties (deviations so far).
static bool heat_pick_line_sum = false;
static int heat_pick_line_turns = 2;
// 2026-12-11 (user: "including top 10 equity and top 10 model"; game
// cfzHeHCQSS: far behind, the shifted top 20 were all 1-tile plays and
// exchanges, the 82-point bingos ranked ~2164th and the spread rule never saw
// them): with the shifted root, the candidates are the shifted top K plus the
// top MAGPIE_HEAT_PICK_K_EQUITY moves by static equity and the top
// MAGPIE_HEAT_PICK_K_PLAIN by the plain model win% (no duplicates, no pass,
// no exchanges when not allowed). 0 / 0 = the shifted top K alone.
static int heat_pick_k_equity = 0;
static int heat_pick_k_plain = 0;
// 2026-12-18 (user "does that mean it should include the top 10 scoring words (not equity)" ->
// "add it"; 109 of 1,500 live picks raced without their highest-scoring play, up to +28 over
// every candidate, mostly blank plays the equity list drops): MAGPIE_HEAT_PICK_K_SCORE = N adds
// the top N tile plays by SCORE to the union (after the equity and model lists, no duplicates).
static int heat_pick_k_score = 0;
static _Atomic uint64_t heat_pick_union_added = 0;
// 2026-12-14 (user: "running heatmap on the player's own moves with their next potential draws
// to check for setups" -> "try it"): MAGPIE_HEAT_PICK_K_SETUP = N adds up to N setup candidates
// to the race after the union lists. For every censused tile play, like the census (user
// 2026-12-14: setups score a few points now for a big payoff next turn, so a top-N cut by
// current value misses them; MAGPIE_HEAT_PICK_SETUP_SCREEN=N > 0 limits it to the top N by
// value, 0 = all, the default), the mover's own next-turn census (HEAT_KIND_SELF: the leave plus
// draws on the board after the move, the opponent's move not played; same samplers and seed as
// the opponent census) gives E[own best next score]; ranked by score + E[own next] - E[HastyBot
// reply], the best N not already in the race join it. Entry only: the race scores them like any
// candidate (no model variable). 0 = off (the default: picks unchanged).
static int heat_pick_k_setup = 0;
static int heat_pick_setup_screen = 0;
static _Atomic uint64_t heat_pick_setup_added = 0;
static double *shift_setup_val = NULL; // by ply3_root index; -1e18 = not screened
static int shift_setup_cap = 0;
static double heat_pick_setup_secs = 0.0; // this pick's self censuses (times line)
// The root candidates [lo, hi) that shift_add_union added (set by shift_rank
// on the root's thread). 2026-12-11 guard (paired playouts on the Woogles
// match: the added moves cost 0.8 win pts per changed turn above 95%, via the
// > 99% spread rule): when the game is decided as won, the spread rule skips
// them; when decided as lost they stay (the 82-point bingos in cfzHeHCQSS).
static _Thread_local int shift_union_lo = 0;
static _Thread_local int shift_union_hi = 0;
enum { SUM_TAB_LO = -400, SUM_TAB_HI = 400, SUM_TAB_N = SUM_TAB_HI - SUM_TAB_LO + 1 };
static _Thread_local const double *tl_sum_tab = NULL;
// 2026-12-14 (user: "I thought that might be a problem with using the wrong bag model with the
// sum scores"; measured: race - full games by move score 0-9 +1.7 ... 30-49 -4.0 mid-game,
// opening 50+ -9.7): MAGPIE_HEAT_PICK_LINE_ENDBAG=1 converts a sum line's final lead with the
// model of the bag at the mover's LAST move in the line (empty leave, root rack/unseen context)
// instead of the current turn's. Off = the root table (unchanged). No model variable changes.
static bool heat_pick_line_endbag = false;
static _Thread_local const double *tl_end_tab = NULL;
static _Thread_local int tl_end_lo = 0;
static _Thread_local int tl_end_hi = -1;
static _Atomic uint64_t heat_pick_endbag_lines = 0;
static _Atomic uint64_t heat_pick_endbag_miss = 0;
// (user 12-14 "probably fix those other places that don't follow the win % correct bag"): with
// ENDBAG on, a line whose bag runs out is played to the game's end (static best moves; no bag
// model exists once the bag is empty and the lead tables assume a fresh draw) and scored 1/0.5/0
static _Atomic uint64_t heat_pick_endbag_playout = 0;
// 2026-12-15 (user: "fix and test" -- ENDBAG lost twice, likely from its empty leave + root
// rack/unseen context): MAGPIE_HEAT_PICK_LINE_ENDBAG=2 values a line at the mover's LAST line
// move with that bag's own model on the line's REAL state: the mover's rack and unseen tiles
// just before it, the real leave, the move kind, and the real lead after it (scores, not the
// typical-score sum) -- the same call ply3_score makes at the root. A pass there (no pass
// head) or a bag with no model: the root table, as off. No model variable changes.
static bool heat_pick_line_endreal = false;
static _Atomic uint64_t heat_pick_endreal_lines = 0;
static _Atomic uint64_t heat_pick_endreal_miss = 0;
// 2026-12-15 (user: "do the endgame solve playout instead of models since it is probably fast"
// -> 1 s? -> ok): MAGPIE_HEAT_PICK_LINE_EGSOLVE=<cap s> -- a sum line whose bag runs out is
// scored 1/0.5/0 by magpie's endgame solver (the fill's solver: -eplies 25, 1 thread, full
// spread), capped at <cap> s (runs/eg_time/cap: 0.1 s = exact winner on 84/84 and 85/85 of
// the match's first bag-empty spots), table MAGPIE_HEAT_PICK_LINE_EG_TT (default 0.0002,
// ~50 MB per thread, 85/85 too). A solve with no finished depth falls back to the static
// playout below. Independent of LINE_ENDBAG. No model variable changes.
static double heat_pick_line_egsolve = 0.0;
static double heat_pick_line_eg_tt = 0.0002;
static _Atomic uint64_t heat_pick_egsolve_ok = 0;
static _Atomic uint64_t heat_pick_egsolve_fail = 0;
static _Atomic uint64_t heat_pick_egsolve_ns = 0;
// 2026-12-15 (user: "can the peg moves all run the inference/heatmap census to give them a
// baseline win %"): MAGPIE_HEAT_PICK_CENSUS_DUMP=<file> writes every censused root move as
// "text\tscore\twin%\te_reply" (shifted win%: the bag's own model, the census reply
// distribution, the inferred opponent racks when MAGPIE_HEAT_PICK_OPP_KEPT is set) after the
// root census; MAGPIE_HEAT_PICK_CENSUS_ONLY=1 then stops (pick "none"). For the dashboard's PEG
// baseline; display only. Needs the shifted root (MAGPIE_HEAT_PICK_ROOT=shift).
static const char *heat_pick_census_dump = NULL;
static bool heat_pick_census_only = false;
static _Thread_local EndgameCtx *tl_eg_ctx = NULL;
static _Thread_local EndgameResults *tl_eg_res = NULL;
static _Thread_local ThreadControl *tl_eg_tc = NULL;
// The spread (mover's points) of the line ply3_line_sum just played: see there.
static _Thread_local double tl_line_lead = 0.0;
static _Atomic uint64_t heat_pick_time_stops = 0;
static _Atomic uint64_t heat_pick_lines = 0;
static _Atomic uint64_t heat_pick_rule_spread = 0;
static _Atomic uint64_t heat_pick_rule_tie = 0;
static _Atomic uint64_t heat_pick_pass_cands = 0;
static _Atomic uint64_t heat_pick_pass_out = 0;
static HeatCensusShared *heat_pick_shared = NULL;
static const char *heat_pick_prior_path = NULL;
static HeatLeavePrior *heat_pick_prior = NULL;
// 2026-12-14 MAGPIE_HEAT_PICK_OPP_KEPT=<file> (user: "implement it in the
// heatmap bot as an option"): when the file exists at a pick, the opponent's
// kept part is drawn from its list (multi-turn inference written by the bot
// server) instead of the leave prior; absent file = as before. Format: first
// line "kept K", then "LEAVE weight" per line (LEAVE in the alphabet, ? =
// blank). Read at every pick (the server rewrites or removes it per move).
static const char *heat_pick_opp_kept_path = NULL;
static _Atomic uint64_t heat_pick_opp_kept_used = 0;
// 2026-12-14 MAGPIE_HEAT_PICK_PROGRESS=<file> (user: "a dashboard that shows
// what it is thinking in realtime"; "add each move to the board as it is
// computing them"): the heatpick command's race rewrites <file> (tmp +
// rename) at its start and after every batch: "progress\tsecs\tworlds\tlines
// \tdone\tpick" then per candidate "cand\ti\tmove\tscore\troot_win\twin\t
// lines\tin|out". Root pick only (the report's thread); autoplay untouched.
static const char *heat_pick_progress_path = NULL;
static _Atomic uint64_t heat_pick_skewed = 0;
static _Atomic uint64_t heat_pick_turns = 0;
static _Atomic uint64_t heat_pick_changed = 0;
static _Atomic uint64_t heat_pick_candidates = 0;

static _Thread_local MoveList *heat_pick_list = NULL;
static _Thread_local HeatCensusResult *heat_pick_result = NULL;
// The heatpick command's per-candidate report (heat_pick_analyze); NULL in
// autoplay, so games pay nothing for it.
static _Thread_local StringBuilder *heat_pick_rep = NULL;

// 2026-12-15 (user: use BAI live): bai() starts new threads on every call, and
// each lazily allocates this file's thread-local buffers (worlds, move lists,
// model caches), which leaked when the thread exited. Every allocation site
// registers the ADDRESS of its thread-local variable here; a pthread key
// destructor, run on the exiting thread itself (so the address is that
// thread's copy, function-local statics included), frees what each holds.
// Threads that never exit (main, the race pool) never run it.
typedef struct {
  void **slot;
  void (*fn)(void *);
} HeatTlFree;
enum { HEAT_TL_MAX = 48 };
static _Thread_local HeatTlFree heat_tl_frees[HEAT_TL_MAX];
static _Thread_local int heat_tl_n = 0;
static pthread_key_t heat_tl_key;
static pthread_once_t heat_tl_once = PTHREAD_ONCE_INIT;
static _Atomic uint64_t heat_tl_threads_freed = 0;

static void heat_tl_exit(void *unused) {
  (void)unused;
  for (int i = heat_tl_n - 1; i >= 0; i--) {
    void **slot = heat_tl_frees[i].slot;
    if (*slot != NULL) {
      heat_tl_frees[i].fn(*slot);
      *slot = NULL;
    }
  }
  heat_tl_n = 0;
  atomic_fetch_add(&heat_tl_threads_freed, 1);
}

static void heat_tl_key_make(void) {
  pthread_key_create(&heat_tl_key, heat_tl_exit);
}

void heat_tl_track(void **slot, void (*fn)(void *)) {
  for (int i = 0; i < heat_tl_n; i++) {
    if (heat_tl_frees[i].slot == slot) {
      return;
    }
  }
  if (heat_tl_n >= HEAT_TL_MAX) {
    log_fatal("heat_tl_track: more than %d thread-local buffers", HEAT_TL_MAX);
  }
  pthread_once(&heat_tl_once, heat_tl_key_make);
  if (heat_tl_n == 0) {
    pthread_setspecific(heat_tl_key, (void *)1);
  }
  heat_tl_frees[heat_tl_n].slot = slot;
  heat_tl_frees[heat_tl_n].fn = fn;
  heat_tl_n++;
}

static void heat_tl_free_ml(void *p) { move_list_destroy(p); }
static void heat_tl_free_game(void *p) { game_destroy(p); }
static void heat_tl_free_vc(void *p) { vmh_turn_cache_destroy(p); }
static void heat_tl_free_mem(void *p) { free(p); }
#define HEAT_TL_ML(v) heat_tl_track((void **)&(v), heat_tl_free_ml)
#define HEAT_TL_GAME(v) heat_tl_track((void **)&(v), heat_tl_free_game)
#define HEAT_TL_VC(v) heat_tl_track((void **)&(v), heat_tl_free_vc)
#define HEAT_TL_MEM(v) heat_tl_track((void **)&(v), heat_tl_free_mem)

static void heat_pick_rep_move(const Game *game, const Move *m) {
  string_builder_add_move(heat_pick_rep, game_get_board(game), m,
                          game_get_ld(game), false);
}

static void heat_pick_report(void) {
  const uint64_t turns = atomic_load(&heat_pick_turns);
  printf("heatpick: player %d, K %d, racks %d, lambda %.3f: %llu turns picked, "
         "%llu (%.2f%%) differ from the top equity move, %.2f candidates per "
         "turn\n",
         heat_pick_player, heat_pick_k, heat_pick_racks, heat_pick_lambda,
         (unsigned long long)turns,
         (unsigned long long)atomic_load(&heat_pick_changed),
         turns ? 100.0 * (double)atomic_load(&heat_pick_changed) / (double)turns
               : 0.0,
         turns ? (double)atomic_load(&heat_pick_candidates) / (double)turns
               : 0.0);
  printf("heatpick: %llu turns with opponent racks skewed by the leave prior\n",
         (unsigned long long)atomic_load(&heat_pick_skewed));
  if (heat_pick_vmh) {
    printf("heatpick: %llu turns picked by the bag models, %llu fell back to "
           "equity (an opponent bag without a model)\n",
           (unsigned long long)atomic_load(&heat_pick_vmh_turns),
           (unsigned long long)atomic_load(&heat_pick_vmh_fallback));
  }
  if (heat_pick_ply3) {
    printf("heatpick: ply3, %d samples: %llu turns left to HastyBot (a bag "
           "with no model); lines stopped at the last model turn: %llu after "
           "the candidate emptied the bag, %llu after the reply did\n",
           heat_pick_samples,
           (unsigned long long)atomic_load(&heat_pick_ply3_nomodel),
           (unsigned long long)atomic_load(&heat_pick_ply3_trunc_cand),
           (unsigned long long)atomic_load(&heat_pick_ply3_trunc_reply));
    printf("heatpick: ply3 lines played: %.1f per turn picked; rules: %llu "
           "picks changed by the spread rules, %llu by the tie rule, %llu "
           "turns with a pass candidate, %llu winning pass-outs\n",
           turns ? (double)atomic_load(&heat_pick_lines) / (double)turns : 0.0,
           (unsigned long long)atomic_load(&heat_pick_rule_spread),
           (unsigned long long)atomic_load(&heat_pick_rule_tie),
           (unsigned long long)atomic_load(&heat_pick_pass_cands),
           (unsigned long long)atomic_load(&heat_pick_pass_out));
    if (heat_pick_line_endbag) {
      printf("heatpick: line end-bag conversion: %llu lines by the end bag's model, %llu "
             "on the root table (no model for the end bag), %llu played to the game's end "
             "(bag ran out)\n",
             (unsigned long long)atomic_load(&heat_pick_endbag_lines),
             (unsigned long long)atomic_load(&heat_pick_endbag_miss),
             (unsigned long long)atomic_load(&heat_pick_endbag_playout));
    }
    if (heat_pick_line_endreal) {
      printf("heatpick: line real end-state conversion: %llu lines by the end bag's model, "
             "%llu on the root table (pass or no model)\n",
             (unsigned long long)atomic_load(&heat_pick_endreal_lines),
             (unsigned long long)atomic_load(&heat_pick_endreal_miss));
    }
    if (heat_pick_line_egsolve > 0) {
      const uint64_t ok = atomic_load(&heat_pick_egsolve_ok);
      const uint64_t fail = atomic_load(&heat_pick_egsolve_fail);
      printf("heatpick: line endgame solves: %llu solved, %llu with no finished depth "
             "(static playout), mean %.1f ms\n",
             (unsigned long long)ok, (unsigned long long)fail,
             ok + fail ? 1e-6 * (double)atomic_load(&heat_pick_egsolve_ns) / (double)(ok + fail)
                       : 0.0);
    }
  }
  if (heat_pick_shift || heat_pick_root_shift) {
    const uint64_t ranked = atomic_load(&heat_pick_shift_turns);
    printf("heatpick: shift: %llu turns ranked, %.1f moves censused per turn, "
           "%llu turns with no typical reply score for the bag (shift by the "
           "board's own reply only)\n",
           (unsigned long long)ranked,
           ranked ? (double)atomic_load(&heat_pick_shift_censused) /
                        (double)ranked
                  : 0.0,
           (unsigned long long)atomic_load(&heat_pick_shift_noetyp));
    if (heat_pick_census_replybag) {
      printf("heatpick: census at the reply bag: %llu moves valued, %llu on the old formula "
             "(no model / typical for their reply bag)\n",
             (unsigned long long)atomic_load(&heat_pick_replybag_moves),
             (unsigned long long)atomic_load(&heat_pick_replybag_fallback));
    }
    if (heat_pick_etyp_log) {
      fflush(heat_pick_etyp_log);
    }
  }
  fflush(stdout);
}

static void heat_pick_init(void) {
  cpthread_mutex_lock(&heat_pick_mutex);
  if (!heat_pick_inited) {
    const char *on = getenv("MAGPIE_HEAT_PICK");
    heat_pick_on = on && on[0] == '1';
    const char *s = getenv("MAGPIE_HEAT_PICK_PLAYER");
    if (s) {
      heat_pick_player = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_K");
    if (s && atoi(s) > 0) {
      heat_pick_k = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_RACKS");
    if (s && atoi(s) >= 0) {
      heat_pick_racks = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_LAMBDA");
    if (s) {
      heat_pick_lambda = atof(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_MODE");
    heat_pick_both = s && strcmp(s, "both") == 0;
    heat_pick_vmh = s && strcmp(s, "vmh") == 0;
    heat_pick_ply3 = s && strcmp(s, "ply3") == 0;
    heat_pick_shift = s && strcmp(s, "shift") == 0;
    s = getenv("MAGPIE_HEAT_PICK_ROOT");
    heat_pick_root_shift = heat_pick_ply3 && s && strcmp(s, "shift") == 0;
    s = getenv("MAGPIE_HEAT_PICK_SCREEN");
    if (s && atoi(s) > 0) {
      heat_pick_screen = atoi(s);
    }
    if (heat_pick_shift || heat_pick_root_shift) {
      printf("heatpick: shifted ranking (%s), census on %s\n",
             heat_pick_shift ? "mode shift" : "ply3 root",
             heat_pick_screen > 0 ? "the model's top moves" : "every move");
      if (heat_pick_screen > 0) {
        printf("heatpick: screen %d\n", heat_pick_screen);
      }
      s = getenv("MAGPIE_HEAT_PICK_ETYP");
      if (s && s[0]) {
        FILE *f = fopen(s, "r");
        if (!f) {
          log_fatal("heatpick: cannot open MAGPIE_HEAT_PICK_ETYP %s", s);
        }
        int bag_key;
        double mean;
        int loaded = 0;
        char line[256];
        while (fgets(line, sizeof(line), f)) {
          if (sscanf(line, "%d,%lf", &bag_key, &mean) == 2 && bag_key >= 0 &&
              bag_key < HEAT_VMH_BAGS) {
            heat_pick_etyp[bag_key] = mean;
            heat_pick_etyp_have[bag_key] = true;
            loaded++;
          }
        }
        fclose(f);
        printf("heatpick: shift, typical reply scores for %d bags from %s\n",
               loaded, s);
      }
      s = getenv("MAGPIE_HEAT_PICK_ETYP_LOG");
      if (s && s[0]) {
        heat_pick_etyp_log = fopen(s, "a");
        if (!heat_pick_etyp_log) {
          log_fatal("heatpick: cannot open MAGPIE_HEAT_PICK_ETYP_LOG %s", s);
        }
        printf("heatpick: shift calibration: logging typical reply scores to "
               "%s, HastyBot plays every turn\n",
               s);
      }
      s = getenv("MAGPIE_HEAT_PICK_CENSUS_REPLYBAG");
      if (s && s[0]) {
        FILE *f = fopen(s, "r");
        if (!f) {
          log_fatal("heatpick: cannot open MAGPIE_HEAT_PICK_CENSUS_REPLYBAG %s", s);
        }
        int bag_key;
        double mean;
        int loaded = 0;
        char line[256];
        while (fgets(line, sizeof(line), f)) {
          if (sscanf(line, "%d,%lf", &bag_key, &mean) == 2 && bag_key >= 0 &&
              bag_key < HEAT_VMH_BAGS) {
            heat_pick_etyp_reply[bag_key] = mean;
            heat_pick_etyp_reply_have[bag_key] = true;
            loaded++;
          }
        }
        fclose(f);
        heat_pick_census_replybag = loaded > 0;
        printf("heatpick: census at HastyBot's reply bag: the bag model of the bag after the "
               "candidate's draw, the bot's leave, lead - (reply - typical[reply bag]); typical "
               "replies for %d bags from %s; empty-board exchange / pass = T1's own value\n",
               loaded, s);
      }
    }
    s = getenv("MAGPIE_HEAT_PICK_OPP");
    heat_pick_ply3_model_opp = s && strcmp(s, "model") == 0;
    s = getenv("MAGPIE_HEAT_PICK_SAMPLES");
    if (s && atoi(s) > 0) {
      heat_pick_samples = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_RULES");
    heat_pick_rules = heat_pick_ply3 && s && s[0] == '1';
    s = getenv("MAGPIE_TIE_DELTA");
    if (s && s[0]) {
      heat_pick_tie_delta = atof(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_EXCH");
    if (s && atoi(s) > 0) {
      heat_pick_exch_reserve = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_RACE");
    heat_pick_race = heat_pick_ply3 && s && s[0] == '1';
    s = getenv("MAGPIE_HEAT_PICK_RACE_BATCH");
    if (s && atoi(s) > 0) {
      heat_pick_race_batch = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_RACE_MIN");
    if (s && atoi(s) > 0) {
      heat_pick_race_min = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_RACE_Z");
    if (s && atof(s) > 0) {
      heat_pick_race_z = atof(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_RACE_TIE");
    if (s && atof(s) >= 0) {
      heat_pick_race_tie = atof(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_RACE_MODE");
    if (s && s[0]) {
      if (strcmp(s, "gk16") == 0) {
        heat_pick_race_mode = 0;
      } else if (strcmp(s, "kllucb") == 0) {
        heat_pick_race_mode = 2;
      } else {
        log_fatal("heatpick: MAGPIE_HEAT_PICK_RACE_MODE=%s (kllucb | gk16; ebtc removed in live35)", s);
      }
    }
    s = getenv("MAGPIE_HEAT_PICK_LOST_CUT");
    if (s && atof(s) > 0 && atof(s) < 0.5) {
      heat_pick_lost_cut = atof(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_BAI");
    heat_pick_bai = heat_pick_race && s && s[0] == '1';
    s = getenv("MAGPIE_HEAT_PICK_BAI_WSPREAD");
    if (s && atof(s) >= 0) {
      heat_pick_bai_wspread = atof(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_BAI_SCALE");
    if (s && atof(s) > 0) {
      heat_pick_bai_scale = atof(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_BAI_DELTA");
    if (s && atof(s) > 0 && atof(s) < 1) {
      heat_pick_bai_delta = atof(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_SEED");
    if (s && s[0]) {
      heat_pick_seed_salt = strtoull(s, NULL, 10);
    }
    s = getenv("MAGPIE_HEAT_PICK_NEST");
    heat_pick_nest = heat_pick_ply3 && s && s[0] == '1';
    s = getenv("MAGPIE_HEAT_PICK_NEST_GAP");
    if (s && atof(s) > 0) {
      heat_pick_nest_gap = atof(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_NEST_MAX");
    if (s && atoi(s) > 0) {
      heat_pick_nest_max = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_NEST_K_EQUITY");
    if (s && atoi(s) > 0) {
      heat_pick_nest_k_equity = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_NEST_EXCH");
    if (s && atoi(s) >= 0) {
      heat_pick_nest_exch = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_NEST_OPP");
    if (s && *s) {
      heat_pick_nest_opp = strcmp(s, "model") == 0    ? NEST_OPP_MODEL
                           : strcmp(s, "equity") == 0 ? NEST_OPP_EQUITY
                                                      : NEST_OPP_HEAT;
      printf("heatpick: nested opponent reply by %s\n",
             heat_pick_nest_opp == NEST_OPP_MODEL    ? "the production bag picker"
             : heat_pick_nest_opp == NEST_OPP_EQUITY ? "static equity"
                                                     : "the nested heat choice");
    }
    s = getenv("MAGPIE_HEAT_PICK_THREADS");
    if (s && atoi(s) > 0) {
      heat_pick_threads = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_TIME_LIMIT");
    if (s && atof(s) > 0) {
      heat_pick_time_limit = atof(s);
      printf("heatpick: time limit %.1f s per pick (race)\n",
             heat_pick_time_limit);
    }
    s = getenv("MAGPIE_HEAT_PICK_LINE");
    heat_pick_line_sum = heat_pick_ply3 && s && strcmp(s, "sum") == 0;
    s = getenv("MAGPIE_HEAT_PICK_LINE_TURNS");
    if (s && atoi(s) > 0) {
      heat_pick_line_turns = atoi(s);
    }
    if (heat_pick_line_sum) {
      heat_pick_nest = false;
      printf("heatpick: ply3 line = SUM: current model at lead after the "
             "candidate + own (score - typical) - opp (score - typical), %d "
             "turns each (nest off)\n",
             heat_pick_line_turns);
      s = getenv("MAGPIE_HEAT_PICK_LINE_ENDBAG");
      heat_pick_line_endreal = s && atoi(s) == 2;
      heat_pick_line_endbag = s && atoi(s) == 1;
      if (heat_pick_line_endreal) {
        printf("heatpick: ply3 line SUM: a line is valued at the mover's last line move by "
               "that bag's model on the line's real rack, unseen tiles, leave and lead\n");
      }
      if (heat_pick_line_endbag) {
        printf("heatpick: ply3 line SUM lead -> win%% by the model of the bag at the mover's "
               "last line move (not the current turn's)\n");
      }
      s = getenv("MAGPIE_HEAT_PICK_LINE_EGSOLVE");
      heat_pick_line_egsolve = s ? atof(s) : 0.0;
      s = getenv("MAGPIE_HEAT_PICK_LINE_EG_TT");
      if (s && atof(s) > 0) {
        heat_pick_line_eg_tt = atof(s);
      }
      if (heat_pick_line_egsolve > 0) {
        printf("heatpick: ply3 line SUM: a line whose bag runs out is scored by the endgame "
               "solver (25 plies, 1 thread, cap %.3f s, ttfraction %.5f; static playout if "
               "no depth finishes)\n",
               heat_pick_line_egsolve, heat_pick_line_eg_tt);
      }
    }
    s = getenv("MAGPIE_HEAT_PICK_CENSUS_DUMP");
    heat_pick_census_dump = s && s[0] ? s : NULL;
    s = getenv("MAGPIE_HEAT_PICK_CENSUS_ONLY");
    heat_pick_census_only = s && s[0] == '1';
    if (heat_pick_census_dump || heat_pick_census_only) {
      printf("heatpick: root census dump %s%s\n",
             heat_pick_census_dump ? heat_pick_census_dump : "(none)",
             heat_pick_census_only ? ", census only (no race, pick none)" : "");
    }
    s = getenv("MAGPIE_HEAT_PICK_K_EQUITY");
    if (s && atoi(s) > 0) {
      heat_pick_k_equity = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_K_PLAIN");
    if (s && atoi(s) > 0) {
      heat_pick_k_plain = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_K_SCORE");
    if (s && atoi(s) > 0) {
      heat_pick_k_score = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_K_SETUP");
    if (s && atoi(s) > 0) {
      heat_pick_k_setup = atoi(s);
    }
    s = getenv("MAGPIE_HEAT_PICK_SETUP_SCREEN");
    if (s && atoi(s) > 0) {
      heat_pick_setup_screen = atoi(s);
    }
    if (heat_pick_ply3 && heat_pick_k_setup > 0) {
      if (heat_pick_setup_screen > 0) {
        printf("heatpick: + up to %d setup candidates: own next-turn census on the top %d tile "
               "plays, ranked by score + E[own next] - E[reply] (needs the union lists)\n",
               heat_pick_k_setup, heat_pick_setup_screen);
      } else {
        printf("heatpick: + up to %d setup candidates: own next-turn census on every tile "
               "play (like the census), ranked by score + E[own next] - E[reply] (needs the "
               "union lists)\n",
               heat_pick_k_setup);
      }
    }
    if (heat_pick_ply3 && (heat_pick_k_equity > 0 || heat_pick_k_plain > 0 ||
                           heat_pick_k_score > 0)) {
      printf("heatpick: candidates = shifted top K + top %d by static equity "
             "+ top %d by plain model + top %d tile plays by score (no duplicates)\n",
             heat_pick_k_equity, heat_pick_k_plain, heat_pick_k_score);
    }
    if (heat_pick_ply3) {
      printf("heatpick: ply3 nested heat map %s (logit gap %.3f, at most %d "
             "model heat maps per choice; 0 = no cap; + top %d by static "
             "equity + %d exchanges + pass), %d threads per pick\n",
             heat_pick_nest ? "ON at the reply and the next turn" : "off",
             heat_pick_nest_gap, heat_pick_nest_max, heat_pick_nest_k_equity,
             heat_pick_nest_exch, heat_pick_threads);
    }
    if (heat_pick_ply3) {
      printf("heatpick: ply3 rules %s, %d reserved exchanges, %s\n",
             heat_pick_rules ? "ON (production bag picker + spread rules)"
                             : "off",
             heat_pick_exch_reserve,
             heat_pick_race ? "race" : "fixed lines per candidate");
      if (heat_pick_race) {
        printf("heatpick: race batch %d, min %d, z %.3f, tie %.4f, at most %d "
               "lines per candidate\n",
               heat_pick_race_batch, heat_pick_race_min, heat_pick_race_z,
               heat_pick_race_tie, heat_pick_samples);
      }
      if (heat_pick_bai) {
        printf("heatpick: race = magpie BAI (top-two IDS, GK16, delta %.4f), "
               "min %d lines per candidate, at most %d x candidates lines; "
               "sample = blend(win%%, sigmoid(lead / %.0f)) with spread weight "
               "%.4f%s\n",
               heat_pick_bai_delta, heat_pick_race_min, heat_pick_samples,
               heat_pick_bai_scale, heat_pick_bai_wspread,
               heat_pick_bai_wspread > 0 ? " (root spread rules off)" : "");
        printf("heatpick: race mode %s (sampling + tie stop; z %.3f, tie %.4f)\n",
               heat_pick_race_mode == 2 ? "kllucb (paired KL-LUCB-eps)"
                                        : "gk16 (magpie top-two challenger)",
               heat_pick_race_z, heat_pick_race_tie);
      }
    }
    if (heat_pick_ply3 && heat_pick_on) {
      printf("heatpick: ply3, %d samples, opponent replies by %s\n",
             heat_pick_samples,
             heat_pick_ply3_model_opp ? "their bag model" : "static equity");
    }
    s = getenv("MAGPIE_HEAT_PICK_PRIOR");
    if (s && s[0]) {
      heat_pick_prior_path = s;
    }
    s = getenv("MAGPIE_HEAT_PICK_OPP_KEPT");
    if (s && s[0]) {
      heat_pick_opp_kept_path = s;
      printf("heatpick: opponent kept list read from %s when present\n", s);
    }
    s = getenv("MAGPIE_HEAT_PICK_PROGRESS");
    if (s && s[0]) {
      heat_pick_progress_path = s;
      printf("heatpick: race progress written to %s\n", s);
    }
    if (heat_pick_on) {
      printf("heatpick: ON for player %d (mode %s, K %d, racks %d, lambda "
             "%.3f, opponent leave prior %s)\n",
             heat_pick_player,
             heat_pick_both  ? "both"
             : heat_pick_vmh ? "vmh"
             : heat_pick_ply3 ? "ply3"
             : heat_pick_shift ? "shift"
                               : "opp",
             heat_pick_k,
             heat_pick_racks, heat_pick_lambda,
             heat_pick_prior_path ? heat_pick_prior_path : "none");
      fflush(stdout);
      atexit(heat_pick_report);
    }
    heat_pick_inited = true;
  }
  cpthread_mutex_unlock(&heat_pick_mutex);
}

bool heat_pick_enabled_for(int player_index) {
  if (!heat_pick_inited) {
    heat_pick_init();
  }
  return heat_pick_on && player_index == heat_pick_player;
}

static const HeatCensusShared *heat_pick_get_shared(const Game *game) {
  cpthread_mutex_lock(&heat_pick_mutex);
  if (heat_pick_shared == NULL) {
    ErrorStack *error_stack = error_stack_create();
    heat_pick_shared = heat_census_shared_create(game, error_stack);
    error_stack_destroy(error_stack);
    if (heat_pick_shared == NULL) {
      log_fatal("heatpick: no census lattice for this alphabet");
    }
    if (heat_pick_prior_path) {
      ErrorStack *prior_errors = error_stack_create();
      heat_pick_prior = heat_leave_prior_load(
          heat_pick_prior_path, game_get_ld(game),
          heat_census_shared_get_lattice(heat_pick_shared), prior_errors);
      if (heat_pick_prior == NULL) {
        log_fatal("heatpick: cannot load the leave prior %s",
                  heat_pick_prior_path);
      }
      error_stack_destroy(prior_errors);
      printf("heatpick: leave prior loaded from %s\n", heat_pick_prior_path);
      fflush(stdout);
    }
    if ((heat_pick_vmh || heat_pick_ply3 || heat_pick_shift) &&
        !autoplay_vmh_bag_models(&heat_pick_vmh_by_bag, &heat_pick_vmh_static,
                                 &heat_pick_vmh_static_ctx)) {
      log_fatal("heatpick: mode vmh needs the bag models (MAGPIE_VMODEL_BAGS "
                "with .vmh files)");
    }
  }
  const HeatCensusShared *shared = heat_pick_shared;
  cpthread_mutex_unlock(&heat_pick_mutex);
  return shared;
}

static uint64_t heat_pick_mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
  return h;
}

// The same racks for every candidate of a turn, different for each position.
static uint64_t heat_pick_seed(const Game *game) {
  const int mover = game_get_player_on_turn_index(game);
  uint64_t h = 0x243F6A8885A308D3ULL;
  h = heat_pick_mix(h, (uint64_t)board_get_tiles_played(game_get_board(game)));
  h = heat_pick_mix(h, (uint64_t)(int64_t)player_get_score(
                           game_get_player(game, 0)));
  h = heat_pick_mix(h, (uint64_t)(int64_t)player_get_score(
                           game_get_player(game, 1)));
  const Rack *rack = player_get_rack(game_get_player(game, mover));
  for (int ml = 0; ml < rack_get_dist_size(rack); ml++) {
    h = heat_pick_mix(h, (uint64_t)rack_get_letter(rack, (MachineLetter)ml));
  }
  return h;
}

// The opponent's kept-leave sampler (after a play or an exchange that kept
// tiles) and thrown-tiles sampler (after an exchange) for this turn; both
// NULL for uniform racks.
static void heat_pick_samplers(const Game *game,
                               const Move *opponent_last_move, int unseen,
                               HeatKeptSampler **kept_sampler,
                               HeatKeptSampler **thrown_sampler) {
  *kept_sampler = NULL;
  *thrown_sampler = NULL;
  if (heat_pick_opp_kept_path != NULL) {
    FILE *f = fopen(heat_pick_opp_kept_path, "r");
    if (f != NULL) {
      const LetterDistribution *ld = game_get_ld(game);
      const int ld_size = ld_get_size(ld);
      int kept = 0;
      int n = 0;
      int cap = 1024;
      uint8_t *tallies = calloc_or_die((size_t)cap, MAX_ALPHABET_SIZE);
      double *weights = malloc_or_die(sizeof(double) * (size_t)cap);
      char leave[64];
      double w = 0.0;
      if (fscanf(f, " kept %d", &kept) == 1) {
        while (fscanf(f, " %63s %lf", leave, &w) == 2) {
          MachineLetter mls[RACK_SIZE + 1];
          const int len =
              ld_str_to_mls(ld, leave, false, mls, sizeof(mls) / sizeof(mls[0]));
          if (len != kept) {
            continue;
          }
          if (n == cap) {
            cap *= 2;
            tallies = realloc_or_die(tallies, (size_t)cap * MAX_ALPHABET_SIZE);
            weights = realloc_or_die(weights, sizeof(double) * (size_t)cap);
          }
          uint8_t *t = tallies + (size_t)n * MAX_ALPHABET_SIZE;
          memset(t, 0, MAX_ALPHABET_SIZE);
          for (int i = 0; i < len; i++) {
            t[mls[i]]++;
          }
          weights[n++] = w;
        }
      }
      fclose(f);
      // The pool unseen to the mover (as below): distribution less the board
      // and the mover's rack.
      const int mover = game_get_player_on_turn_index(game);
      const Rack *rack = player_get_rack(game_get_player(game, mover));
      uint8_t pool[MAX_ALPHABET_SIZE] = {0};
      census_get_unseen_tally(game, pool);
      for (int ml = 0; ml < rack_get_dist_size(rack); ml++) {
        pool[ml] = (uint8_t)(pool[ml] - rack_get_letter(rack, (MachineLetter)ml));
      }
      const HeatCensusShared *shared = heat_pick_get_shared(game);
      *kept_sampler = heat_kept_sampler_create_from_list(
          heat_census_shared_get_lattice(shared), tallies, weights, n, kept,
          pool, ld_size);
      free(tallies);
      free(weights);
      printf("heatpick: opponent kept list %s: %d leaves of size %d, %s\n",
             heat_pick_opp_kept_path, n, kept,
             *kept_sampler ? "used" : "NOT usable (uniform racks)");
      fflush(stdout);
      if (*kept_sampler != NULL) {
        atomic_fetch_add(&heat_pick_opp_kept_used, 1);
      }
      return;
    }
  }
  if (heat_pick_prior == NULL || opponent_last_move == NULL) {
    return;
  }
  const game_event_t type = move_get_type(opponent_last_move);
  int used = 0;
  int bag = unseen;
  if (type == GAME_EVENT_TILE_PLACEMENT_MOVE) {
    used = move_get_tiles_played(opponent_last_move);
    bag = unseen + used;
  } else if (type == GAME_EVENT_EXCHANGE) {
    used = move_get_tiles_played(opponent_last_move);
  } else {
    return;
  }
  const int kept = RACK_SIZE - used;
  // The pool unseen to the mover: the distribution less the board and the
  // mover's rack.
  const int mover = game_get_player_on_turn_index(game);
  const Rack *rack = player_get_rack(game_get_player(game, mover));
  uint8_t pool[MAX_ALPHABET_SIZE] = {0};
  census_get_unseen_tally(game, pool);
  for (int ml = 0; ml < rack_get_dist_size(rack); ml++) {
    pool[ml] = (uint8_t)(pool[ml] - rack_get_letter(rack, (MachineLetter)ml));
  }
  if (kept >= 1) {
    *kept_sampler = heat_kept_sampler_create(heat_pick_prior, pool, kept, bag,
                                             type == GAME_EVENT_EXCHANGE);
  }
  if (type == GAME_EVENT_EXCHANGE) {
    *thrown_sampler =
        heat_thrown_sampler_create(heat_pick_prior, pool, used, bag);
  }
}

// ---------------------------------------------------------------- ply3

// 2026-12-16: 20000 -> 100000. Two-blank racks hit 20000 in lines (h0504: "MOVE
// LIST SATURATED"), so the lowest-equity moves were dropped before ranking.
enum { PLY3_MOVE_CAP = 100000, PLY3_MAX_K = 256 };

static _Thread_local MoveList *ply3_root = NULL;
static _Thread_local MoveList *ply3_all = NULL;
static _Thread_local MoveList *ply3_one = NULL;
static _Thread_local Game *ply3_base = NULL;
static _Thread_local Game *ply3_world = NULL;
static _Thread_local VmhTurnCache *ply3_cache = NULL;
static _Thread_local double *ply3_p = NULL;
static _Thread_local int ply3_p_cap = 0;
static _Thread_local Move ply3_cands[PLY3_MAX_K];

static void ply3_generate(Game *g, MoveList *ml, bool best_only) {
  const MoveGenArgs gen_args = {
      .game = g,
      .move_list = ml,
      .move_record_type = best_only ? MOVE_RECORD_BEST : MOVE_RECORD_ALL,
      .move_sort_type = MOVE_SORT_EQUITY,
      .override_kwg = NULL,
      .eq_margin_movegen = 0,
      .target_equity = EQUITY_MAX_VALUE,
      .tiles_played_bv = NULL,
      .initial_tiles_bv = 0};
  generate_moves(&gen_args);
  // 2026-12-16: a full list dropped the lowest-equity moves -- grow it and
  // generate again until every move fits (never for the 1-move best list).
  while (!best_only && move_list_get_count(ml) >= move_list_get_capacity(ml)) {
    move_list_resize(ml, 2 * move_list_get_capacity(ml));
    generate_moves(&gen_args);
  }
}

// The bag model's win% for the player on turn of every move in ml (as
// autoplay's bag-model picker computes it); passes and unscored moves -1.
// False when their bag has no model.
// 2026-12-14 (user: "make T1-T6 usable inside heatpick"): the model for the
// player on turn in g -- their bag model, else on the empty board the turn model
// T1..T6 (autoplay_vmh_turn_model; MAGPIE_VMODEL_PATHS), else NULL.
static const VModelHier *heat_model(const Game *g) {
  const int bag_key = bag_get_letters(game_get_bag(g)) + RACK_SIZE;
  if (bag_key < HEAT_VMH_BAGS && heat_pick_vmh_by_bag[bag_key] != NULL) {
    return heat_pick_vmh_by_bag[bag_key];
  }
  return autoplay_vmh_turn_model(g);
}

// The highest bag model loaded (bag 91): the lead conversions on the empty board.
static const VModelHier *heat_top_bag_model(void) {
  for (int d = HEAT_VMH_BAGS - 1; d >= 0; d--) {
    if (heat_pick_vmh_by_bag[d] != NULL) {
      return heat_pick_vmh_by_bag[d];
    }
  }
  return NULL;
}

// What the census and line-sum values read -- win% at a lead after the
// opponent's reply (and later turns): ply3_vc / ply3_vmodel, set by ply3_score.
// The mover's model (ply3_cache), except on the empty board: the turn models were
// fit on leads >= 0 only (nothing has scored yet), so those leads go to the
// highest bag model (bag 91, leads -22..85) on the mover's rack and unseen tiles.
static _Thread_local VmhTurnCache *ply3_lead_cache = NULL;
static _Thread_local VmhTurnCache *ply3_vc = NULL;
static _Thread_local const VModelHier *ply3_vmodel = NULL;

// 2026-12-17 (user: the model's bag expectation should use what the bot knows of the
// opponent's rack -> "it can't be incorrect so it should be implemented", "add it in"):
// with an opponent kept list / leave prior this pick, the expected bag per tile
// (heat_root_pool_setup: the race's own worlds, averaged) is the to-you draw share of the
// model's bexp_ / brest_ / next-rack-vowel inputs at the ROOT position with the bot on turn
// (root candidates, the line-end lead table, the spread model). Positions inside lines and
// the opponent's own model calls keep the trained formula. Off (bit-identical) without an
// inference sampler. Set before the pick's threads start; read-only during it.
static double heat_root_pool[VMH_NT];
static int heat_root_pool_unseen[VMH_NT];
static int heat_root_pool_mover = -1;
static bool heat_root_pool_on = false;

// per pick: model turns given the pool / the bot's turns left out (a world / other unseen)
static _Atomic int heat_root_pool_used = 0;
static _Atomic int heat_root_pool_world = 0;
static _Atomic int heat_root_pool_other = 0;

// the pick's own Game (heat_pick_move's game): the root. Its opponent rack is a placeholder
// dealt from the bag (heatpick command), so "opponent rack empty" cannot tell it from a world;
// every world / line position is its own copy (ply3_base, ply3_world, game_duplicate).
static const Game *heat_root_pool_game = NULL;

static void heat_root_pool_apply(const Game *g, VmhTurnCache *c, const int unseen[VMH_NT]) {
  if (!heat_root_pool_on || game_get_player_on_turn_index(g) != heat_root_pool_mover) {
    return;
  }
  if (g != heat_root_pool_game) {
    atomic_fetch_add(&heat_root_pool_world, 1);
    return;      // a world / line position: the trained formula
  }
  if (memcmp(unseen, heat_root_pool_unseen, sizeof(heat_root_pool_unseen)) != 0) {
    atomic_fetch_add(&heat_root_pool_other, 1);
    return;      // the root game with other unseen tiles (must not happen; counted)
  }
  atomic_fetch_add(&heat_root_pool_used, 1);
  vmh_turn_set_draw_pool(c, heat_root_pool);
}

static bool ply3_score(const Game *g, MoveList *ml) {
  const Bag *bag = game_get_bag(g);
  const VModelHier *model = heat_model(g);
  if (model == NULL) {
    return false;
  }
  const bool turn_model = model->turn > 0;
  const VModelHier *lead_model = turn_model ? heat_top_bag_model() : model;
  if (lead_model == NULL) {
    return false;
  }
  const int on = game_get_player_on_turn_index(g);
  const Rack *rack = player_get_rack(game_get_player(g, on));
  const int dist_size = rack_get_dist_size(rack);
  int unseen[VMH_NT] = {0};
  for (int ml_idx = 0; ml_idx < dist_size && ml_idx < VMH_NT; ml_idx++) {
    unseen[ml_idx] = bag_get_letter(bag, (MachineLetter)ml_idx);
  }
  rack_increment_unseen_count(player_get_rack(game_get_player(g, 1 - on)),
                              unseen);
  uint8_t rack_idx[RACK_SIZE];
  int rack_len = 0;
  for (int ml_idx = 0; ml_idx < dist_size; ml_idx++) {
    for (int c = 0; c < rack_get_letter(rack, (MachineLetter)ml_idx); c++) {
      rack_idx[rack_len++] = (uint8_t)ml_idx;
    }
  }
  if (ply3_cache == NULL) {
    ply3_cache = vmh_turn_cache_create();
    HEAT_TL_VC(ply3_cache);
  }
  vmh_turn_begin(ply3_cache, model, rack_idx, rack_len, unseen,
                 heat_pick_vmh_static, heat_pick_vmh_static_ctx);
  heat_root_pool_apply(g, ply3_cache, unseen);
  ply3_vc = ply3_cache;
  ply3_vmodel = model;
  if (turn_model) {
    if (ply3_lead_cache == NULL) {
      ply3_lead_cache = vmh_turn_cache_create();
      HEAT_TL_VC(ply3_lead_cache);
    }
    vmh_turn_begin(ply3_lead_cache, lead_model, rack_idx, rack_len, unseen,
                   heat_pick_vmh_static, heat_pick_vmh_static_ctx);
    heat_root_pool_apply(g, ply3_lead_cache, unseen);
    ply3_vc = ply3_lead_cache;
    ply3_vmodel = lead_model;
  }
  const int pre_diff =
      equity_to_int(player_get_score(game_get_player(g, on))) -
      equity_to_int(player_get_score(game_get_player(g, 1 - on)));
  const int n = move_list_get_count(ml);
  if (n > ply3_p_cap) {
    ply3_p_cap = n + 1024;
    ply3_p = realloc_or_die(ply3_p, sizeof(double) * (size_t)ply3_p_cap);
    HEAT_TL_MEM(ply3_p);
  }
  for (int i = 0; i < n; i++) {
    const Move *m = move_list_get_move(ml, i);
    ply3_p[i] = -1.0;
    int kind;
    switch (move_get_type(m)) {
    case GAME_EVENT_EXCHANGE:
      kind = 1;
      break;
    case GAME_EVENT_TILE_PLACEMENT_MOVE:
      kind = 2;
      break;
    default:
      continue;
    }
    uint8_t played[32] = {0};
    for (int k = 0; k < move_get_tiles_length(m); k++) {
      MachineLetter L = move_get_tile(m, k);
      if (kind != 1 && L == PLAYED_THROUGH_MARKER) {
        continue;
      }
      if (get_is_blanked(L)) {
        L = BLANK_MACHINE_LETTER;
      }
      played[L & 31]++;
    }
    uint8_t leave_idx[RACK_SIZE];
    int leave_len = 0;
    for (int k = 0; k < rack_len; k++) {
      const uint8_t t = rack_idx[k];
      if (played[t & 31]) {
        played[t & 31]--;
      } else {
        leave_idx[leave_len++] = t;
      }
    }
    int diff = pre_diff;
    if (kind == 2) {
      diff += equity_to_int(move_get_score(m));
    }
    ply3_p[i] = vmh_turn_predict(ply3_cache, leave_idx, leave_len, kind, diff);
    // the empty board: + the placement term, as vmodel_pick_top_move
    if (turn_model && kind == 2 && ply3_p[i] >= 0.0) {
      ply3_p[i] += autoplay_placement_term(g, m);
    }
  }
  return true;
}

// MAGPIE_HEAT_PICK_LINE_ENDBAG: tab[SUM_TAB_N] = model's win% after a tile play
// on an empty leave by the mover's lead, on g's mover rack and unseen tiles (the
// context ply3_score gives the root table).
// model on g's mover rack and unseen tiles (the context ply3_score builds)
static void heat_vc_begin(VmhTurnCache *cache, const Game *g, const VModelHier *model) {
  const Bag *bag = game_get_bag(g);
  const int on = game_get_player_on_turn_index(g);
  const Rack *rack = player_get_rack(game_get_player(g, on));
  const int dist_size = rack_get_dist_size(rack);
  int unseen[VMH_NT] = {0};
  for (int ml_idx = 0; ml_idx < dist_size && ml_idx < VMH_NT; ml_idx++) {
    unseen[ml_idx] = bag_get_letter(bag, (MachineLetter)ml_idx);
  }
  rack_increment_unseen_count(player_get_rack(game_get_player(g, 1 - on)),
                              unseen);
  uint8_t rack_idx[RACK_SIZE];
  int rack_len = 0;
  for (int ml_idx = 0; ml_idx < dist_size; ml_idx++) {
    for (int c = 0; c < rack_get_letter(rack, (MachineLetter)ml_idx); c++) {
      rack_idx[rack_len++] = (uint8_t)ml_idx;
    }
  }
  vmh_turn_begin(cache, model, rack_idx, rack_len, unseen, heat_pick_vmh_static,
                 heat_pick_vmh_static_ctx);
  heat_root_pool_apply(g, cache, unseen);
}

static void ply3_lead_table(const Game *g, const VModelHier *model, double *tab) {
  static _Thread_local VmhTurnCache *cache = NULL;
  if (cache == NULL) {
    cache = vmh_turn_cache_create();
    HEAT_TL_VC(cache);
  }
  heat_vc_begin(cache, g, model);
  const uint8_t no_leave[RACK_SIZE] = {0};
  for (int d = SUM_TAB_LO; d <= SUM_TAB_HI; d++) {
    tab[d - SUM_TAB_LO] = vmh_turn_predict(cache, no_leave, 0, 2, d);
  }
}

static int ply3_argmax(int n) {
  int best = -1;
  for (int i = 0; i < n; i++) {
    if (ply3_p[i] >= 0.0 && (best < 0 || ply3_p[i] > ply3_p[best])) {
      best = i;
    }
  }
  return best;
}

// The candidates from ply3_root by the values in ply3_p (consumed): the top k
// (no exchanges when exch_allowed is false), then up to heat_pick_exch_reserve
// more, the best exchanges not already taken. Copies them to ply3_cands and
// their values to cand_val; returns how many (at most PLY3_MAX_K).
static int shift_add_union(int n_root, int nc, bool exch_allowed,
                           double *cand_val, const double *plain,
                           const double *shifted);

static int ply3_take_top(int n_root, int k, bool exch_allowed,
                         double *cand_val) {
  if (k > PLY3_MAX_K) {
    k = PLY3_MAX_K;
  }
  int nc = 0;
  while (nc < k) {
    const int best = ply3_argmax(n_root);
    if (best < 0) {
      break;
    }
    const Move *m = move_list_get_move(ply3_root, best);
    const double v = ply3_p[best];
    ply3_p[best] = -1.0;
    if (!exch_allowed && move_get_type(m) == GAME_EVENT_EXCHANGE) {
      continue;
    }
    cand_val[nc] = v;
    move_copy(&ply3_cands[nc++], m);
  }
  for (int added = 0; exch_allowed && added < heat_pick_exch_reserve &&
                      nc < PLY3_MAX_K;
       added++) {
    int best = -1;
    for (int i = 0; i < n_root; i++) {
      if (ply3_p[i] >= 0.0 &&
          move_get_type(move_list_get_move(ply3_root, i)) ==
              GAME_EVENT_EXCHANGE &&
          (best < 0 || ply3_p[i] > ply3_p[best])) {
        best = i;
      }
    }
    if (best < 0) {
      break;
    }
    cand_val[nc] = ply3_p[best];
    move_copy(&ply3_cands[nc++], move_list_get_move(ply3_root, best));
    ply3_p[best] = -1.0;
  }
  return nc;
}

static uint64_t ply3_next(uint64_t *state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// One sampled world in w: the position with the opponent's rack replaced by
// one dealt from the tiles unseen to the mover -- a kept part from the prior
// (with the thrown tiles held out of the draw after an exchange) plus fresh
// tiles -- and the bag reseeded so every candidate draws the same tiles.
static void ply3_world_build(Game *w, const Game *game, int opp,
                             const HeatKeptSampler *kept_sampler,
                             const HeatKeptSampler *thrown_sampler,
                             uint64_t *rng) {
  game_copy(w, game);
  return_rack_to_bag(w, opp);
  Bag *bag = game_get_bag(w);
  Rack *rack = player_get_rack(game_get_player(w, opp));
  const int draw_idx = game_get_player_draw_index(w, opp);
  const int dist_size = rack_get_dist_size(rack);
  uint8_t kept[MAX_ALPHABET_SIZE] = {0};
  uint8_t thrown[MAX_ALPHABET_SIZE] = {0};
  bool have = false;
  if (kept_sampler || thrown_sampler) {
    for (int attempt = 0; attempt < 32 && !have; attempt++) {
      memset(kept, 0, sizeof(kept));
      memset(thrown, 0, sizeof(thrown));
      if (kept_sampler) {
        heat_kept_sampler_draw(kept_sampler, ply3_next(rng), kept);
      }
      if (thrown_sampler) {
        heat_kept_sampler_draw(thrown_sampler, ply3_next(rng), thrown);
      }
      have = true;
      for (int ml = 0; ml < dist_size; ml++) {
        if (kept[ml] + thrown[ml] > bag_get_letter(bag, (MachineLetter)ml)) {
          have = false;
          break;
        }
      }
    }
  }
  if (have) {
    for (int ml = 0; ml < dist_size; ml++) {
      for (int c = 0; c < kept[ml]; c++) {
        bag_draw_letter(bag, (MachineLetter)ml, draw_idx);
        rack_add_letter(rack, (MachineLetter)ml);
      }
      for (int c = 0; c < thrown[ml]; c++) {
        bag_draw_letter(bag, (MachineLetter)ml, draw_idx);
      }
    }
  }
  bag_seed(bag, ply3_next(rng));
  draw_to_full_rack(w, opp);
  if (have) {
    for (int ml = 0; ml < dist_size; ml++) {
      for (int c = 0; c < thrown[ml]; c++) {
        bag_add_letter(bag, (MachineLetter)ml, draw_idx);
      }
    }
  }
}

// 2026-12-17: the expected bag for heat_root_pool_apply -- the race's own worlds
// (ply3_world_build with this pick's kept / thrown samplers) averaged, so every to-you
// share matches what the lines deal. Off when there is no sampler (uniform opponent racks:
// the trained formula already is the expectation).
enum { HEAT_ROOT_POOL_WORLDS = 8192 };
static void heat_root_pool_setup(Game *game, const Move *opponent_last_move, int unseen_n) {
  heat_root_pool_on = false;
  HeatKeptSampler *ks = NULL;
  HeatKeptSampler *ts = NULL;
  heat_pick_samplers(game, opponent_last_move, unseen_n, &ks, &ts);
  if (ks == NULL && ts == NULL) {
    return;
  }
  const int mover = game_get_player_on_turn_index(game);
  const int opp = 1 - mover;
  const Bag *bag = game_get_bag(game);
  const int dist_size = rack_get_dist_size(player_get_rack(game_get_player(game, mover)));
  memset(heat_root_pool_unseen, 0, sizeof(heat_root_pool_unseen));
  for (int ml = 0; ml < dist_size && ml < VMH_NT; ml++) {
    heat_root_pool_unseen[ml] = bag_get_letter(bag, (MachineLetter)ml);
  }
  rack_increment_unseen_count(player_get_rack(game_get_player(game, opp)),
                              heat_root_pool_unseen);
  double sum[VMH_NT] = {0};
  Game *w = game_duplicate(game);
  uint64_t rng = heat_pick_seed(game) ^ 0x5DEECE66DULL;
  for (int i = 0; i < HEAT_ROOT_POOL_WORLDS; i++) {
    ply3_world_build(w, game, opp, ks, ts, &rng);
    const Bag *wb = game_get_bag(w);
    for (int ml = 0; ml < dist_size && ml < VMH_NT; ml++) {
      sum[ml] += bag_get_letter(wb, (MachineLetter)ml);
    }
  }
  game_destroy(w);
  heat_kept_sampler_destroy(ks);
  heat_kept_sampler_destroy(ts);
  for (int t = 0; t < VMH_NT; t++) {
    heat_root_pool[t] = sum[t] / HEAT_ROOT_POOL_WORLDS;
  }
  heat_root_pool_mover = mover;
  heat_root_pool_game = game;
  heat_root_pool_on = true;
  // the expected bag next to the uniform share, per unseen tile (checkable by hand)
  const LetterDistribution *ld = game_get_ld(game);
  int U = 0;
  double W = 0.0;
  for (int t = 0; t < VMH_NT; t++) {
    U += heat_root_pool_unseen[t];
    W += heat_root_pool[t];
  }
  StringBuilder *sb = string_builder_create();
  string_builder_add_formatted_string(sb, "heatpick\tdraw pool\t%d worlds\tbag %.2f of %d unseen\t",
                                      HEAT_ROOT_POOL_WORLDS, W, U);
  for (int t = 0; t < dist_size && t < VMH_NT; t++) {
    if (heat_root_pool_unseen[t] == 0) {
      continue;
    }
    string_builder_add_char(sb, ' ');
    string_builder_add_user_visible_letter(sb, ld, (MachineLetter)t);
    string_builder_add_formatted_string(sb, ":%d->%.2f", heat_root_pool_unseen[t],
                                        heat_root_pool[t]);
  }
  string_builder_add_char(sb, '\n');
  printf("%s", string_builder_peek(sb));
  fflush(stdout);
  if (heat_pick_rep) {
    string_builder_add_string(heat_pick_rep, string_builder_peek(sb));
  }
  string_builder_destroy(sb);
}

static double ply3_final(const Game *w, int mover) {
  const int diff =
      equity_to_int(player_get_score(game_get_player(w, mover))) -
      equity_to_int(player_get_score(game_get_player(w, 1 - mover)));
  return diff > 0 ? 1.0 : diff == 0 ? 0.5 : 0.0;
}

static int shift_rank(Game *game, const Move *opponent_last_move, int unseen,
                      int k, bool exch_allowed, double *cand_val,
                      Equity *top_eq_out);
static int shift_move_leave(const uint8_t *rack_idx, int rack_len,
                            const Move *m, uint8_t *leave_idx,
                            int *leave_len);
static HeatCensusArgs shift_census_args(Game *game,
                                        HeatKeptSampler *kept_sampler,
                                        HeatKeptSampler *thrown_sampler);
static void shift_ensure_buffers(void);
static void shift_write_maps(const Game *game, const Move *cands, int nc);
static int shift_maps_n;   // defined with the other census maps statics below
static int setup_maps_n;   // 2026-12-17: the setup census's own maps (same place below)

static double nest_logit(double p) {
  if (p < 0.001) {
    p = 0.001;
  }
  if (p > 0.999) {
    p = 0.999;
  }
  return log(p / (1.0 - p));
}

static int ply3_root_rules(const Game *game, const Move *cands, int best_c,
                           const double *value, int nc, const bool *in,
                           int skip_lo, int skip_hi);

// MAGPIE_HEAT_PICK_NEST: the move the player on turn in w makes, chosen as the
// root's (see heat_pick_nest_exch): info -- the rules picker's pass and
// exchange verdicts for w (pass_allowed false / exch_allowed true without
// rules). Candidates: the model's moves within heat_pick_nest_gap (logit) of
// its best (the best heat_pick_nest_max first when capped), the static-equity
// top heat_pick_nest_k_equity, heat_pick_nest_exch more exchanges, the pass;
// each valued by its census (shifted win%); then the root's final rules. The
// move is in ply3_all or the thread's pass; *shifted_out its shifted win%,
// *plain_out its model win%. NULL when their bag has no model or nothing is
// scoreable.
static _Thread_local Move nest_cands[PLY3_MAX_K];
static const Move *ply3_nest_choose(Game *w, const AutoplayRulesPick *info,
                                    double *shifted_out, double *plain_out) {
  const bool exch_allowed = info->exch_allowed;
  shift_ensure_buffers();
  ply3_generate(w, ply3_all, false);
  if (!ply3_score(w, ply3_all)) {
    return NULL;
  }
  const int n = move_list_get_count(ply3_all);
  int best = -1;
  for (int i = 0; i < n; i++) {
    if (ply3_p[i] < 0.0 ||
        (!exch_allowed && move_get_type(move_list_get_move(ply3_all, i)) ==
                              GAME_EVENT_EXCHANGE)) {
      continue;
    }
    if (best < 0 || ply3_p[i] > ply3_p[best]) {
      best = i;
    }
  }
  if (best < 0) {
    return NULL;
  }
  const double lb = nest_logit(ply3_p[best]);
  const int on = game_get_player_on_turn_index(w);
  const Rack *rack = player_get_rack(game_get_player(w, on));
  uint8_t rack_idx[RACK_SIZE];
  int rack_len = 0;
  for (int ml = 0; ml < rack_get_dist_size(rack); ml++) {
    for (int c = 0; c < rack_get_letter(rack, (MachineLetter)ml); c++) {
      rack_idx[rack_len++] = (uint8_t)ml;
    }
  }
  const int pre_diff =
      equity_to_int(player_get_score(game_get_player(w, on))) -
      equity_to_int(player_get_score(game_get_player(w, 1 - on)));
  const int bag_key = bag_get_letters(game_get_bag(w)) + RACK_SIZE;
  int etyp = 0;
  if (bag_key < HEAT_VMH_BAGS && heat_pick_etyp_have[bag_key]) {
    etyp = (int)(heat_pick_etyp[bag_key] + 0.5);
  } else {
    atomic_fetch_add(&heat_pick_shift_noetyp, 1);
  }
  // The candidate list (indices into ply3_all), at most PLY3_MAX_K - 1 so
  // the pass fits.
  static _Thread_local int *ord = NULL;
  static _Thread_local int ord_cap = 0;
  if (n > ord_cap) {
    ord_cap = n + 1024;
    ord = realloc_or_die(ord, sizeof(int) * (size_t)ord_cap);
    HEAT_TL_MEM(ord);
  }
  const int list_max = PLY3_MAX_K - 1;
  int n_ord = 0;
  // 1. The model's moves within the gap (capped: best plain win% first).
  for (int i = 0; i < n; i++) {
    if (ply3_p[i] < 0.0 || lb - nest_logit(ply3_p[i]) > heat_pick_nest_gap) {
      continue;
    }
    if (!exch_allowed && move_get_type(move_list_get_move(ply3_all, i)) ==
                             GAME_EVENT_EXCHANGE) {
      continue;
    }
    ord[n_ord++] = i;
  }
  const int model_max =
      heat_pick_nest_max > 0 && heat_pick_nest_max < list_max
          ? heat_pick_nest_max
          : list_max;
  if (heat_pick_nest_max > 0 || n_ord > model_max) {
    for (int a = 1; a < n_ord; a++) {   // insertion sort, descending ply3_p
      const int x = ord[a];
      int b = a - 1;
      while (b >= 0 && ply3_p[ord[b]] < ply3_p[x]) {
        ord[b + 1] = ord[b];
        b--;
      }
      ord[b + 1] = x;
    }
    if (n_ord > model_max) {
      n_ord = model_max;
    }
  }
  // 2. + the static-equity top heat_pick_nest_k_equity (a union).
  enum { NEST_EQ_MAX = 64 };
  int eq_sel[NEST_EQ_MAX];
  const int k_eq = heat_pick_nest_k_equity < NEST_EQ_MAX
                       ? heat_pick_nest_k_equity
                       : NEST_EQ_MAX;
  for (int r = 0; r < k_eq && n_ord < list_max; r++) {
    int eb = -1;
    for (int i = 0; i < n; i++) {
      const Move *m = move_list_get_move(ply3_all, i);
      if (ply3_p[i] < 0.0 || move_get_type(m) == GAME_EVENT_PASS ||
          (!exch_allowed && move_get_type(m) == GAME_EVENT_EXCHANGE)) {
        continue;
      }
      bool chosen = false;
      for (int q = 0; q < r && !chosen; q++) {
        chosen = eq_sel[q] == i;
      }
      if (chosen) {
        continue;
      }
      if (eb < 0 ||
          move_get_equity(m) > move_get_equity(move_list_get_move(ply3_all, eb))) {
        eb = i;
      }
    }
    if (eb < 0) {
      break;
    }
    eq_sel[r] = eb;
    bool listed = false;
    for (int t = 0; t < n_ord && !listed; t++) {
      listed = ord[t] == eb;
    }
    if (!listed) {
      ord[n_ord++] = eb;
    }
  }
  // 3. + heat_pick_nest_exch more exchanges, best plain win% first (as the
  // root's reserve).
  for (int r = 0; exch_allowed && r < heat_pick_nest_exch && n_ord < list_max;
       r++) {
    int xb = -1;
    for (int i = 0; i < n; i++) {
      if (ply3_p[i] < 0.0 || move_get_type(move_list_get_move(ply3_all, i)) !=
                                 GAME_EVENT_EXCHANGE) {
        continue;
      }
      bool listed = false;
      for (int t = 0; t < n_ord && !listed; t++) {
        listed = ord[t] == i;
      }
      if (!listed && (xb < 0 || ply3_p[i] > ply3_p[xb])) {
        xb = i;
      }
    }
    if (xb < 0) {
      break;
    }
    ord[n_ord++] = xb;
  }
  // Each candidate's shifted value (census of the opponent's reply).
  HeatCensusArgs args = shift_census_args(w, NULL, NULL);
  double val[PLY3_MAX_K];
  double plain[PLY3_MAX_K];
  bool in[PLY3_MAX_K];
  int src[PLY3_MAX_K];   // index into ply3_all, -1 = the pass
  int nc = 0;
  uint64_t censused = 0;
  for (int t = 0; t < n_ord; t++) {
    const int i = ord[t];
    const Move *m = move_list_get_move(ply3_all, i);
    uint8_t leave_idx[RACK_SIZE];
    int leave_len = 0;
    const int kind =
        shift_move_leave(rack_idx, rack_len, m, leave_idx, &leave_len);
    if (kind < 0) {
      continue;
    }
    int diff = pre_diff;
    if (kind == 2) {
      diff += equity_to_int(move_get_score(m));
    }
    args.candidate = m;
    heat_census_run(&args, heat_pick_result, NULL);
    censused++;
    double v = 0.0;
    for (int bin = 0; bin < HEAT_SCORE_HIST; bin++) {
      const double share = heat_pick_result->reply_score_hist[bin];
      if (share > 0) {
        v += share * vmh_turn_predict(ply3_vc, leave_idx, leave_len, kind,
                                      diff - bin + etyp);
      }
    }
    move_copy(&nest_cands[nc], m);
    val[nc] = v;
    plain[nc] = ply3_p[i];
    in[nc] = true;
    src[nc] = i;
    nc++;
  }
  // 4. + the pass, when the pass rules allow it: the board unchanged, the
  // whole rack kept, the bag model's pass head at the (six-pass) lead.
  if (info->pass_allowed && nc < PLY3_MAX_K) {
    const VModelHier *model = ply3_vmodel;  // the census's model (ply3_vc)
    int d = pre_diff;
    if (model->pass_sixpass) {
      const Bag *bag = game_get_bag(w);
      int unseen[VMH_NT] = {0};
      for (int ml = 0; ml < rack_get_dist_size(rack) && ml < VMH_NT; ml++) {
        unseen[ml] = bag_get_letter(bag, (MachineLetter)ml);
      }
      rack_increment_unseen_count(player_get_rack(game_get_player(w, 1 - on)),
                                  unseen);
      uint8_t rc[VMH_NT] = {0};
      for (int t = 0; t < rack_len; t++) {
        rc[rack_idx[t]]++;
      }
      d = vmodel_hier_sixpass_diff(rc, unseen, pre_diff);
    }
    move_set_as_pass(&nest_cands[nc]);
    args.candidate = &nest_cands[nc];
    heat_census_run(&args, heat_pick_result, NULL);
    censused++;
    double v = 0.0;
    for (int bin = 0; bin < HEAT_SCORE_HIST; bin++) {
      const double share = heat_pick_result->reply_score_hist[bin];
      if (share > 0) {
        v += share * vmh_turn_predict(ply3_vc, rack_idx, rack_len, 0,
                                      d - bin + etyp);
      }
    }
    val[nc] = v;
    if (info->pass_win < 0.0) {
      log_fatal("heatpick: the pass rules allow a pass but the pass head gave no value");
    }
    plain[nc] = info->pass_win;
    in[nc] = true;
    src[nc] = -1;
    nc++;
  }
  atomic_fetch_add(&heat_pick_nest_choices, 1);
  atomic_fetch_add(&heat_pick_nest_censused, censused);
  if (nc == 0) {
    *plain_out = ply3_p[best];
    *shifted_out = ply3_p[best];
    return move_list_get_move(ply3_all, best);
  }
  int pick = 0;
  for (int c = 1; c < nc; c++) {
    if (val[c] > val[pick]) {
      pick = c;
    }
  }
  // The root's final rules (spread model when decided, tie rule).
  if (heat_pick_rules) {
    pick = ply3_root_rules(w, nest_cands, pick, val, nc, in, 0, 0);
  }
  *plain_out = plain[pick];
  *shifted_out = val[pick];
  return src[pick] < 0 ? &nest_cands[pick]
                       : move_list_get_move(ply3_all, src[pick]);
}

// One line of candidate c in the world in ply3_base: the candidate, the
// opponent's reply, then the mover's next turn, valued by the mover's bag
// model (1 / 0.5 / 0 when the game has ended). With heat_pick_rules the reply
// and the next turn are the production bag picker's (pass included);
// otherwise the reply is the opponent's best by their model
// (MAGPIE_HEAT_PICK_OPP=model) or HastyBot's, and the next turn the mover's
// best by their model. cand_value: the line's value when the candidate empties
// the bag. Sets *missing when the mover's next bag has no model.
// MAGPIE_HEAT_PICK_LINE=sum: the typical best score at bag_key, from the
// nearest bag that has one (0 when none does).
static int sum_typ(int bag_key) {
  for (int d = 0; d < HEAT_VMH_BAGS; d++) {
    const int lo = bag_key - d;
    const int hi = bag_key + d;
    if (lo >= 0 && lo < HEAT_VMH_BAGS && heat_pick_etyp_have[lo]) {
      return (int)(heat_pick_etyp[lo] + 0.5);
    }
    if (hi >= 0 && hi < HEAT_VMH_BAGS && heat_pick_etyp_have[hi]) {
      return (int)(heat_pick_etyp[hi] + 0.5);
    }
  }
  return 0;
}

// MAGPIE_HEAT_PICK_LINE=sum: the move the player on turn in w makes in a sum
// line -- the rules picker (heat_pick_rules), else the bag model's best (the
// opponent only with MAGPIE_HEAT_PICK_OPP=model), else the static best; the
// static best too when their bag has no model.
static const Move *sum_pick(Game *w, bool is_mover) {
  // No fallback (user 12-15 "nothing should have a fallback"): lines only move with tiles in
  // the bag, and every such bag has a model -- a missing model or no pick is an error.
  const bool have_model = heat_model(w) != NULL;
  if (!have_model && (heat_pick_rules || is_mover || heat_pick_ply3_model_opp)) {
    log_fatal("heatpick: line move at bag %d has no bag model",
              bag_get_letters(game_get_bag(w)));
  }
  if (heat_pick_rules) {
    AutoplayRulesPick info;
    const Move *m = autoplay_vmh_rules_pick(w, ply3_all, &info);
    if (m == NULL) {
      // 2026-12-16: fired at bag 82 on 3 of 914 positions -- say which world, so it can be
      // fixed: the mover's rack, lead, moves generated, and how many the bag model scores
      const int on = game_get_player_on_turn_index(w);
      char rk[16];
      rack_get_string(player_get_rack(game_get_player(w, on)), game_get_ld(w), false, rk,
                      sizeof(rk));
      const int lead = equity_to_int(player_get_score(game_get_player(w, on))) -
                       equity_to_int(player_get_score(game_get_player(w, 1 - on)));
      const int n_gen = move_list_get_count(ply3_all);
      ply3_generate(w, ply3_all, false);
      int n_all = move_list_get_count(ply3_all), n_scored = -1;
      if (ply3_score(w, ply3_all)) {
        n_scored = 0;
        for (int i = 0; i < n_all; i++) {
          n_scored += ply3_p[i] >= 0.0;
        }
      }
      log_fatal("heatpick: rules picker gave no line move at bag %d (board tiles %d, rack %s, "
                "lead %d, picker's list %d moves; regenerated %d, scored by the bag model %d)",
                bag_get_letters(game_get_bag(w)), board_get_tiles_played(game_get_board(w)), rk,
                lead, n_gen, n_all, n_scored);
    }
    return m;
  } else if (is_mover || heat_pick_ply3_model_opp) {
    ply3_generate(w, ply3_all, false);
    const int best =
        ply3_score(w, ply3_all) ? ply3_argmax(move_list_get_count(ply3_all)) : -1;
    if (best < 0) {
      log_fatal("heatpick: bag model gave no line move at bag %d",
                bag_get_letters(game_get_bag(w)));
    }
    return move_list_get_move(ply3_all, best);
  }
  ply3_generate(w, ply3_one, true);
  return move_list_get_move(ply3_one, 0);
}

static void heat_tl_free_egctx(void *p) { endgame_ctx_destroy(p); }
static void heat_tl_free_egres(void *p) { endgame_results_destroy(p); }
static void heat_tl_free_tc(void *p) { thread_control_destroy(p); }

// MAGPIE_HEAT_PICK_LINE_EGSOLVE: the empty-bag world w solved by the endgame
// solver (as the fill: 25 plies, 1 thread, heuristics, full spread), capped at
// heat_pick_line_egsolve s. *final_mover = the mover's final spread under
// optimal play. False when no depth finished (the caller plays it out).
static bool ply3_eg_solve(const Game *w, int mover, int *final_mover) {
  if (tl_eg_ctx == NULL) {
    tl_eg_ctx = endgame_ctx_create();
    tl_eg_res = endgame_results_create();
    tl_eg_tc = thread_control_create();
    heat_tl_track((void **)&tl_eg_ctx, heat_tl_free_egctx);
    heat_tl_track((void **)&tl_eg_res, heat_tl_free_egres);
    heat_tl_track((void **)&tl_eg_tc, heat_tl_free_tc);
  }
  const int on = game_get_player_on_turn_index(w);
  const int on_s = equity_to_int(player_get_score(game_get_player(w, on)));
  const int op_s = equity_to_int(player_get_score(game_get_player(w, 1 - on)));
  const EndgameArgs ea = {
      .game = w, .thread_control = tl_eg_tc, .plies = 25,
      .tt_fraction_of_mem = heat_pick_line_eg_tt,
      .initial_small_move_arena_size = DEFAULT_INITIAL_SMALL_MOVE_ARENA_SIZE,
      .num_threads = 1, .num_top_moves = 1, .use_heuristics = true,
      .per_ply_callback = NULL, .per_ply_callback_data = NULL,
      .forced_pass_bypass = false,
      .soft_time_limit = heat_pick_line_egsolve,
      .hard_time_limit = heat_pick_line_egsolve,
      .sign_stable_k = 0, .first_win = false};
  ErrorStack *err = error_stack_create();
  const int64_t t0 = ctimer_monotonic_ns();
  endgame_solve(&tl_eg_ctx, &ea, tl_eg_res, err);
  atomic_fetch_add_explicit(&heat_pick_egsolve_ns,
                            (uint64_t)(ctimer_monotonic_ns() - t0),
                            memory_order_relaxed);
  bool ok = false;
  // as the fill (autoplay.c): trust only a solve with >= 1 finished depth
  if (error_stack_is_empty(err) &&
      endgame_results_get_depth(tl_eg_res, ENDGAME_RESULT_BEST) >= 1) {
    const PVLine *pv = endgame_results_get_pvline(tl_eg_res, ENDGAME_RESULT_BEST);
    if (pv) {
      const int final_on = on_s - op_s + pv->score;
      *final_mover = on == mover ? final_on : -final_on;
      ok = true;
    }
  }
  error_stack_destroy(err);
  atomic_fetch_add_explicit(ok ? &heat_pick_egsolve_ok : &heat_pick_egsolve_fail,
                            1, memory_order_relaxed);
  return ok;
}

// MAGPIE_HEAT_PICK_LINE_ENDBAG=2: the value of move m for the player on turn in w (m not yet
// played) by w's own bag model on w's real rack and unseen tiles -- ply3_score's call for one
// move; a pass by the model's pass head (kind 0, the whole rack kept). No fallback (user 12-15
// "nothing should have a fallback"): w's bag has tiles here, and every such bag has a model.
static double ply3_real_value(const Game *w, const Move *m) {
  static _Thread_local VmhTurnCache *cache = NULL;
  const VModelHier *model = heat_model(w);
  if (model == NULL || model->turn > 0) {
    log_fatal("heatpick: ENDBAG=2 line end at bag %d has no mid-game bag model",
              bag_get_letters(game_get_bag(w)));
  }
  int kind = 0;
  switch (move_get_type(m)) {
  case GAME_EVENT_EXCHANGE:
    kind = 1;
    break;
  case GAME_EVENT_TILE_PLACEMENT_MOVE:
    kind = 2;
    break;
  case GAME_EVENT_PASS:
    kind = 0;
    break;
  default:
    log_fatal("heatpick: ENDBAG=2 line end move of unexpected type %d",
              (int)move_get_type(m));
  }
  if (cache == NULL) {
    cache = vmh_turn_cache_create();
    HEAT_TL_VC(cache);
  }
  heat_vc_begin(cache, w, model);
  const int on = game_get_player_on_turn_index(w);
  const Rack *rack = player_get_rack(game_get_player(w, on));
  const int dist_size = rack_get_dist_size(rack);
  uint8_t played[32] = {0};
  for (int k = 0; k < move_get_tiles_length(m); k++) {
    MachineLetter L = move_get_tile(m, k);
    if (kind != 1 && L == PLAYED_THROUGH_MARKER) {
      continue;
    }
    if (get_is_blanked(L)) {
      L = BLANK_MACHINE_LETTER;
    }
    played[L & 31]++;
  }
  uint8_t leave_idx[RACK_SIZE];
  int leave_len = 0;
  for (int ml_idx = 0; ml_idx < dist_size; ml_idx++) {
    for (int c = 0; c < rack_get_letter(rack, (MachineLetter)ml_idx); c++) {
      if (played[ml_idx & 31]) {
        played[ml_idx & 31]--;
      } else if (leave_len < RACK_SIZE) {
        leave_idx[leave_len++] = (uint8_t)ml_idx;
      }
    }
  }
  int diff = equity_to_int(player_get_score(game_get_player(w, on))) -
             equity_to_int(player_get_score(game_get_player(w, 1 - on)));
  if (kind == 2) {
    diff += equity_to_int(move_get_score(m));
  }
  const double v = vmh_turn_predict(cache, leave_idx, leave_len, kind, diff);
  if (v < 0.0) {
    log_fatal("heatpick: ENDBAG=2 bag model gave no value (bag %d, kind %d, leave %d, lead %d)",
              bag_get_letters(game_get_bag(w)), kind, leave_len, diff);
  }
  return v;
}

// 2026-12-17 (user: "is there a 2nd green heatmap that can be computed along with the red heatmap
// as the bot's average response to the opponent" -> "try doing the 2nd green heatmap (but it only
// shows in the blended heatmap)"): the mover's FIRST move of the line (after the opponent's reply),
// noted per thread by ply3_line_sum -- the squares it puts a tile on and its score; the BAI worker
// adds it to the candidate's own2 map (progress file on only). 0 squares: the line ended before
// the mover moved, or the mover exchanged / passed (counts as 0 points, like the red map).
static _Thread_local int tl_own2_nsq = 0;
static _Thread_local int tl_own2_sq[RACK_SIZE];
static _Thread_local int tl_own2_pts = 0;

static void own2_note(const Move *m) {
  tl_own2_nsq = 0;
  tl_own2_pts = 0;
  if (move_get_type(m) != GAME_EVENT_TILE_PLACEMENT_MOVE) {
    return;
  }
  tl_own2_pts = equity_to_int(move_get_score(m));
  const bool horiz = move_get_dir(m) == BOARD_HORIZONTAL_DIRECTION;
  int row = move_get_row_start(m), col = move_get_col_start(m);
  for (int idx = 0; idx < move_get_tiles_length(m); idx++) {
    if (move_get_tile(m, idx) != PLAYED_THROUGH_MARKER && tl_own2_nsq < RACK_SIZE &&
        row < BOARD_DIM && col < BOARD_DIM) {
      tl_own2_sq[tl_own2_nsq++] = row * BOARD_DIM + col;
    }
    if (horiz) {
      col++;
    } else {
      row++;
    }
  }
}

// MAGPIE_HEAT_PICK_LINE=sum: one line of the candidate (see the setting).
static double ply3_line_sum(const Move *cand, int mover, double cand_value,
                            bool *missing) {
  (void)missing;
  if (tl_sum_tab == NULL) {
    log_fatal("heatpick: line sum with no root lead table (root bag has no model)");
  }
  Game *w = ply3_world;
  game_copy(w, ply3_base);
  tl_own2_nsq = 0;   // 2026-12-17 own2: nothing until the mover's first line move
  tl_own2_pts = 0;
  play_move(cand, w, NULL);
  // tl_line_lead (BAI's spread blend): the final spread when the line ends the
  // game, else the projected lead the line is valued at (lead0 + dev).
  const int lead0 =
      equity_to_int(player_get_score(game_get_player(w, mover))) -
      equity_to_int(player_get_score(game_get_player(w, 1 - mover)));
  tl_line_lead = lead0;
  if (game_get_game_end_reason(w) != GAME_END_REASON_NONE) {
    return ply3_final(w, mover);
  }
  if (bag_get_letters(game_get_bag(w)) == 0) {
    atomic_fetch_add(&heat_pick_ply3_trunc_cand, 1);
    // 2026-12-15 (user: LIQUOR 35 played over AEQUORIN 101 at bag 6 -> "fix"): a candidate that
    // empties the bag returned its root value in every line (AEQUORIN 99.46% after 106 lines),
    // while LINE_EGSOLVE solved every line whose bag ran out later (0/1) -- bag-emptying plays
    // lost every won race and led lost ones. They now get the same capped solve (no fallback:
    // depth 1 always finishes, so a failed solve is an error).
    if (heat_pick_line_egsolve > 0) {
      int final_mover = 0;
      if (!ply3_eg_solve(w, mover, &final_mover)) {
        log_fatal("heatpick: endgame solve failed for a bag-emptying candidate");
      }
      tl_line_lead = final_mover;
      return final_mover > 0 ? 1.0 : final_mover == 0 ? 0.5 : 0.0;
    }
    return cand_value;
  }
  int dev = 0;
  int end_key = -1; // bag key at the mover's last move in the line
  double real_v = -1.0; // ENDBAG=2: the mover's last line move on the real state
  for (int t = 0; t < 2 * heat_pick_line_turns; t++) {
    if (bag_get_letters(game_get_bag(w)) == 0) {
      break;
    }
    const bool is_mover = (t % 2) == 1;
    if (is_mover) {
      end_key = bag_get_letters(game_get_bag(w)) + RACK_SIZE;
    }
    const int typ = sum_typ(bag_get_letters(game_get_bag(w)) + RACK_SIZE);
    const Move *m = sum_pick(w, is_mover);
    const int s = move_get_type(m) == GAME_EVENT_TILE_PLACEMENT_MOVE
                      ? equity_to_int(move_get_score(m))
                      : 0;
    if (heat_pick_line_endreal && is_mover && t == 2 * heat_pick_line_turns - 1) {
      real_v = ply3_real_value(w, m);
    }
    if (t == 1) {
      own2_note(m);   // the mover's first line move (after the opponent's reply)
    }
    play_move(m, w, NULL);
    dev += is_mover ? (s - typ) : -(s - typ);
    if (game_get_game_end_reason(w) != GAME_END_REASON_NONE) {
      tl_line_lead =
          equity_to_int(player_get_score(game_get_player(w, mover))) -
          equity_to_int(player_get_score(game_get_player(w, 1 - mover)));
      return ply3_final(w, mover);
    }
  }
  if (heat_pick_line_egsolve > 0 && bag_get_letters(game_get_bag(w)) == 0 &&
      game_get_game_end_reason(w) == GAME_END_REASON_NONE) {
    // the bag ran out inside the line: the capped endgame solve decides it (no fallback)
    int final_mover = 0;
    if (!ply3_eg_solve(w, mover, &final_mover)) {
      log_fatal("heatpick: endgame solve failed in a line whose bag ran out");
    }
    tl_line_lead = final_mover;
    return final_mover > 0 ? 1.0 : final_mover == 0 ? 0.5 : 0.0;
  }
  if (heat_pick_line_endbag && heat_pick_line_egsolve <= 0 &&
      bag_get_letters(game_get_bag(w)) == 0) {
    // the bag ran out inside the line: play the endgame out, static best moves
    for (int k = 0; k < 40 && game_get_game_end_reason(w) == GAME_END_REASON_NONE; k++) {
      ply3_generate(w, ply3_one, true);
      play_move(move_list_get_move(ply3_one, 0), w, NULL);
    }
    if (game_get_game_end_reason(w) != GAME_END_REASON_NONE) {
      atomic_fetch_add_explicit(&heat_pick_endbag_playout, 1, memory_order_relaxed);
      tl_line_lead =
          equity_to_int(player_get_score(game_get_player(w, mover))) -
          equity_to_int(player_get_score(game_get_player(w, 1 - mover)));
      return ply3_final(w, mover);
    }
  }
  if (heat_pick_line_endreal) {
    if (real_v < 0.0) {
      atomic_fetch_add_explicit(&heat_pick_endreal_miss, 1, memory_order_relaxed);
      log_fatal("heatpick: ENDBAG=2 line ended with tiles in the bag and no last-move value");
    }
    atomic_fetch_add_explicit(&heat_pick_endreal_lines, 1, memory_order_relaxed);
    tl_line_lead =
        equity_to_int(player_get_score(game_get_player(w, mover))) -
        equity_to_int(player_get_score(game_get_player(w, 1 - mover)));
    return real_v;
  }
  int lead = lead0 + dev;
  tl_line_lead = lead;
  if (lead < SUM_TAB_LO) {
    lead = SUM_TAB_LO;
  }
  if (lead > SUM_TAB_HI) {
    lead = SUM_TAB_HI;
  }
  if (heat_pick_line_endbag && tl_end_tab != NULL && end_key >= 0) {
    // the mover never moved in the line (bag emptied first): the root table
    if (end_key >= tl_end_lo && end_key <= tl_end_hi) {
      const double *tab = tl_end_tab + (size_t)(end_key - tl_end_lo) * SUM_TAB_N;
      if (tab[0] >= 0.0) {
        atomic_fetch_add_explicit(&heat_pick_endbag_lines, 1, memory_order_relaxed);
        return tab[lead - SUM_TAB_LO];
      }
    }
    atomic_fetch_add_explicit(&heat_pick_endbag_miss, 1, memory_order_relaxed);
  }
  return tl_sum_tab[lead - SUM_TAB_LO];
}

// MAGPIE_HEAT_PICK_PROGRESS (see the setting): on while the heatpick command's
// root race runs. ply3_line then also notes, per thread, the line it just
// played -- the opponent's rack in that world, its reply, the mover's
// follow-up (empty when the line ended before them) -- for the snapshots.
static bool ply3_live_on = false;
static _Thread_local char tl_line_rack[16];
static _Thread_local char tl_line_reply[64];
static _Thread_local char tl_line_next[64];

static void ply3_live_move_text(const Game *w, const Move *m, char *dest,
                                size_t n) {
  StringBuilder *sb = string_builder_create();
  string_builder_add_move(sb, game_get_board(w), m, game_get_ld(w), false);
  snprintf(dest, n, "%s", string_builder_peek(sb));
  string_builder_destroy(sb);
}

static double ply3_line(const Move *cand, int mover, double cand_value,
                        bool *missing) {
  if (ply3_live_on) {
    tl_line_rack[0] = tl_line_reply[0] = tl_line_next[0] = '\0';
  }
  if (heat_pick_line_sum) {
    return ply3_line_sum(cand, mover, cand_value, missing);
  }
  Game *w = ply3_world;
  game_copy(w, ply3_base);
  play_move(cand, w, NULL);
  if (ply3_live_on) {
    rack_get_string(player_get_rack(game_get_player(w, 1 - mover)),
                    game_get_ld(w), false, tl_line_rack, sizeof(tl_line_rack));
  }
  if (game_get_game_end_reason(w) != GAME_END_REASON_NONE) {
    return ply3_final(w, mover);
  }
  // The candidate emptied the bag: no model for the opponent's turn or
  // after, so the line is the candidate's own value at the root.
  if (bag_get_letters(game_get_bag(w)) == 0) {
    atomic_fetch_add(&heat_pick_ply3_trunc_cand, 1);
    return cand_value;
  }
  const Move *reply = NULL;
  double reply_p = -1.0;
  if (heat_pick_nest && heat_pick_nest_opp == NEST_OPP_EQUITY) {
    // Static-equity opponent (HastyBot): reply stays NULL -> the equity top
    // below; no model value for it (reply_p -1).
  } else if (heat_pick_nest && heat_pick_nest_opp == NEST_OPP_HEAT) {
    // As the root: a pass that wins outright is played; otherwise the pass
    // (when its rules allow it) is one of the candidates.
    AutoplayRulesPick info = {.win = -1.0,
                              .pass_win = -1.0,
                              .pass_allowed = false,
                              .pass_wins_outright = false,
                              .exch_allowed = true};
    const Move *rm =
        heat_pick_rules ? autoplay_vmh_rules_pick(w, ply3_all, &info) : NULL;
    if (rm && info.pass_wins_outright &&
        move_get_type(rm) == GAME_EVENT_PASS) {
      reply = rm;
      reply_p = 1.0;
    } else {
      double shifted = -1.0;
      reply = ply3_nest_choose(w, &info, &shifted, &reply_p);
    }
  } else if (heat_pick_rules) {
    AutoplayRulesPick info;
    reply = autoplay_vmh_rules_pick(w, ply3_all, &info);
    if (reply) {
      reply_p = info.win;
    }
  } else if (heat_pick_ply3_model_opp) {
    ply3_generate(w, ply3_all, false);
    if (ply3_score(w, ply3_all)) {
      const int best = ply3_argmax(move_list_get_count(ply3_all));
      if (best >= 0) {
        reply = move_list_get_move(ply3_all, best);
        reply_p = ply3_p[best];
      }
    }
  }
  if (reply == NULL) {
    ply3_generate(w, ply3_one, true);
    reply = move_list_get_move(ply3_one, 0);
  }
  if (ply3_live_on) {
    ply3_live_move_text(w, reply, tl_line_reply, sizeof(tl_line_reply));
  }
  play_move(reply, w, NULL);
  if (game_get_game_end_reason(w) != GAME_END_REASON_NONE) {
    return ply3_final(w, mover);
  }
  // The reply emptied the bag: no model for the mover's next turn, so the
  // line is 1 - the opponent's model win% for their reply (or, with a static
  // reply, the candidate's own value).
  if (bag_get_letters(game_get_bag(w)) == 0) {
    atomic_fetch_add(&heat_pick_ply3_trunc_reply, 1);
    return reply_p >= 0.0 ? 1.0 - reply_p : cand_value;
  }
  if (heat_pick_nest) {
    if (heat_model(w) == NULL) {
      *missing = true;
      return 0.0;
    }
    AutoplayRulesPick info = {.win = -1.0,
                              .pass_win = -1.0,
                              .pass_allowed = false,
                              .pass_wins_outright = false,
                              .exch_allowed = true};
    const Move *rm =
        heat_pick_rules ? autoplay_vmh_rules_pick(w, ply3_all, &info) : NULL;
    if (rm && info.pass_wins_outright &&
        move_get_type(rm) == GAME_EVENT_PASS) {
      return 1.0;
    }
    double shifted = -1.0;
    double plain = -1.0;
    const Move *next = ply3_nest_choose(w, &info, &shifted, &plain);
    if (ply3_live_on && next) {
      ply3_live_move_text(w, next, tl_line_next, sizeof(tl_line_next));
    }
    return next ? shifted : 0.5;
  }
  if (heat_pick_rules) {
    if (heat_model(w) == NULL) {
      *missing = true;
      return 0.0;
    }
    AutoplayRulesPick info;
    const Move *next = autoplay_vmh_rules_pick(w, ply3_all, &info);
    return next && info.win >= 0.0 ? info.win : 0.5;
  }
  ply3_generate(w, ply3_all, false);
  if (!ply3_score(w, ply3_all)) {
    *missing = true;
    return 0.0;
  }
  const int best = ply3_argmax(move_list_get_count(ply3_all));
  // Nothing scoreable (only a pass): count it as an even game.
  return best >= 0 ? ply3_p[best] : 0.5;
}

// MAGPIE_HEAT_PICK_PROGRESS: running totals of the race, kept only when the
// root pick of the heatpick command has the setting on (ply3_live_on). Line
// values are summed as integers (value x 1e6) so workers can add atomically.
static _Atomic int64_t ply3_live_sum[PLY3_MAX_K];
static _Atomic int ply3_live_n[PLY3_MAX_K];
static _Atomic uint64_t ply3_live_lines;
static _Atomic int64_t ply3_live_last_ns;
static _Atomic int ply3_live_writing;
static struct timespec ply3_live_t0;
// The last PLY3_LIVE_LINES lines finished per candidate (tl_line_* + value).
enum { PLY3_LIVE_LINES = 3 };
typedef struct {
  int n;
  float v[PLY3_LIVE_LINES];
  char rack[PLY3_LIVE_LINES][16];
  char reply[PLY3_LIVE_LINES][64];
  char next[PLY3_LIVE_LINES][64];
} Ply3LiveLines;
static Ply3LiveLines ply3_live_ring[PLY3_MAX_K];
static cpthread_mutex_t ply3_live_ring_mu = CPTHREAD_MUTEX_INITIALIZER;

static void ply3_live_push_line(int c, double v) {
  cpthread_mutex_lock(&ply3_live_ring_mu);
  Ply3LiveLines *l = &ply3_live_ring[c];
  const int k = l->n % PLY3_LIVE_LINES;
  l->v[k] = (float)v;
  snprintf(l->rack[k], sizeof(l->rack[k]), "%s", tl_line_rack);
  snprintf(l->reply[k], sizeof(l->reply[k]), "%s", tl_line_reply);
  snprintf(l->next[k], sizeof(l->next[k]), "%s", tl_line_next);
  l->n++;
  cpthread_mutex_unlock(&ply3_live_ring_mu);
}

static double ply3_live_secs(void) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (double)(now.tv_sec - ply3_live_t0.tv_sec) +
         1e-9 * (double)(now.tv_nsec - ply3_live_t0.tv_nsec);
}

// BAI (dashboard): when each candidate last got a line (ns since the pick
// started; -1 none yet) and the sum of its lines' leads. A candidate with no
// line for PLY3_LIVE_IDLE_NS shows as "idle" and comes back when bai samples
// it again; the race's own drop-outs stay "out".
#define PLY3_LIVE_IDLE_NS 1000000000LL
static _Atomic int64_t ply3_live_cand_ns[PLY3_MAX_K];
static _Atomic int64_t ply3_live_lead_sum[PLY3_MAX_K];
static const char *ply3_live_stop = NULL;   // bai's stop reason, at the end
// 2026-12-17 own2 (see own2_note): per candidate and square, the sum over its lines of the
// mover's first line move's score x 100 when that move puts a tile on the square
static _Atomic int64_t ply3_own2[PLY3_MAX_K][HEAT_SQUARES];

static void ply3_live_reset(const struct timespec *t0) {
  for (int c = 0; c < PLY3_MAX_K; c++) {
    for (int sq = 0; sq < HEAT_SQUARES; sq++) {
      atomic_store_explicit(&ply3_own2[c][sq], 0, memory_order_relaxed);
    }
    atomic_store(&ply3_live_sum[c], 0);
    atomic_store(&ply3_live_n[c], 0);
    atomic_store(&ply3_live_cand_ns[c], -1);
    atomic_store(&ply3_live_lead_sum[c], 0);
  }
  ply3_live_stop = NULL;
  atomic_store(&ply3_live_lines, 0);
  atomic_store(&ply3_live_last_ns, 0);
  atomic_store(&ply3_live_writing, 0);
  ply3_live_t0 = *t0;
  cpthread_mutex_lock(&ply3_live_ring_mu);
  for (int c = 0; c < PLY3_MAX_K; c++) {
    ply3_live_ring[c].n = 0;
  }
  cpthread_mutex_unlock(&ply3_live_ring_mu);
}

// One snapshot of the race (see the setting). force = 0: only if 0.5 s have
// passed since the last one and no other thread is writing.
static void ply3_progress(const Game *game, const Move *cands, int nc,
                          const double *cand_p, const bool *in, int s,
                          int done, int pick, int force) {
  if (!ply3_live_on) {
    return;
  }
  const double secs = ply3_live_secs();
  const int64_t ns = (int64_t)(secs * 1e9);
  if (!force && ns - atomic_load(&ply3_live_last_ns) < 500000000) {
    return;
  }
  int expect = 0;
  if (!atomic_compare_exchange_strong(&ply3_live_writing, &expect, 1)) {
    if (!force) {
      return;
    }
    while (!atomic_compare_exchange_strong(&ply3_live_writing, &expect, 1)) {
      expect = 0;
    }
  }
  atomic_store(&ply3_live_last_ns, ns);
  StringBuilder *sb = string_builder_create();
  // header: secs, worlds, lines, done, pick [, mode, bai stop reason]
  string_builder_add_formatted_string(
      sb, "progress\t%.2f\t%d\t%llu\t%d\t%d\t%s\t%s\n", secs, s,
      (unsigned long long)atomic_load(&ply3_live_lines), done, pick + 1,
      heat_pick_bai ? "bai" : "race",
      ply3_live_stop != NULL ? ply3_live_stop : "");
  for (int c = 0; c < nc; c++) {
    const int n = atomic_load(&ply3_live_n[c]);
    const double win =
        n > 0 ? (double)atomic_load(&ply3_live_sum[c]) / 1e6 / n : cand_p[c];
    const char *status = in[c] ? "in" : "out";
    if (heat_pick_bai && !done) {
      const int64_t last = atomic_load(&ply3_live_cand_ns[c]);
      if (last >= 0 && ns - last > PLY3_LIVE_IDLE_NS) {
        status = "idle";
      }
    }
    // cand: i, move, score, root win, playout win, lines, status, mean lead
    string_builder_add_formatted_string(sb, "cand\t%d\t", c + 1);
    string_builder_add_move(sb, game_get_board(game), &cands[c],
                            game_get_ld(game), false);
    string_builder_add_formatted_string(
        sb, "\t%d\t%.2f\t%.2f\t%d\t%s\t%.1f\n",
        equity_to_int(move_get_score(&cands[c])), 100.0 * cand_p[c],
        100.0 * win, n, status,
        n > 0 ? (double)atomic_load(&ply3_live_lead_sum[c]) / n : 0.0);
  }
  // "line\tcand\tvalue\topp_rack\treply\tfollow_up", newest first per candidate
  cpthread_mutex_lock(&ply3_live_ring_mu);
  for (int c = 0; c < nc; c++) {
    const Ply3LiveLines *l = &ply3_live_ring[c];
    for (int r = 0; r < PLY3_LIVE_LINES && r < l->n; r++) {
      const int k = (l->n - 1 - r) % PLY3_LIVE_LINES;
      string_builder_add_formatted_string(sb, "line\t%d\t%.2f\t%s\t%s\t%s\n",
                                          c + 1, 100.0 * l->v[k], l->rack[k],
                                          l->reply[k], l->next[k]);
    }
  }
  cpthread_mutex_unlock(&ply3_live_ring_mu);
  char tmp[1024];
  snprintf(tmp, sizeof(tmp), "%s.tmp", heat_pick_progress_path);
  FILE *f = fopen(tmp, "w");
  if (f != NULL) {
    fputs(string_builder_peek(sb), f);
    fclose(f);
    rename(tmp, heat_pick_progress_path);
  }
  string_builder_destroy(sb);
  // 2026-12-17 own2: "<progress>.own2" = "own2s\tnc" then per candidate with lines
  // "own2\ttext\tlines\tsq:pts,..." (pts = mean over its lines of the mover's first line move's
  // score when it puts a tile on the square; >= 0.05 written). Display only.
  {
    StringBuilder *ob = string_builder_create();
    string_builder_add_formatted_string(ob, "own2s\t%d\n", nc);
    for (int c = 0; c < nc; c++) {
      const int n = atomic_load(&ply3_live_n[c]);
      if (n <= 0) {
        continue;
      }
      string_builder_add_string(ob, "own2\t");
      string_builder_add_move(ob, game_get_board(game), &cands[c], game_get_ld(game), false);
      string_builder_add_formatted_string(ob, "\t%d\t", n);
      bool first = true;
      for (int sq = 0; sq < HEAT_SQUARES; sq++) {
        const double v = (double)atomic_load_explicit(&ply3_own2[c][sq], memory_order_relaxed) /
                         100.0 / n;
        if (v >= 0.05) {
          string_builder_add_formatted_string(ob, first ? "%d:%.2f" : ",%d:%.2f", sq, v);
          first = false;
        }
      }
      string_builder_add_char(ob, '\n');
    }
    char opath[1040];
    char otmp[1060];
    snprintf(opath, sizeof(opath), "%s.own2", heat_pick_progress_path);
    snprintf(otmp, sizeof(otmp), "%s.tmp", opath);
    FILE *of = fopen(otmp, "w");
    if (of != NULL) {
      fputs(string_builder_peek(ob), of);
      fclose(of);
      rename(otmp, opath);
    }
    string_builder_destroy(ob);
  }
  atomic_store(&ply3_live_writing, 0);
}

// ------------------------------------- playout lines on several threads

// One batch of lines: worlds s0..s1-1 for every candidate still in.
typedef struct {
  const Game *game;
  int mover;
  int opp;
  int nc;
  int max_s;
  int s0;
  int s1;
  const Move *cands;
  const double *cand_p;
  const bool *in;
  float *vals;
  const HeatKeptSampler *kept_sampler;
  const HeatKeptSampler *thrown_sampler;
  uint64_t seed;
  const double *sum_tab; // MAGPIE_HEAT_PICK_LINE=sum: win% by lead
  // MAGPIE_HEAT_PICK_LINE_ENDBAG: win% by lead per bag key end_lo..end_hi (the
  // bag at the mover's last move in the line), SUM_TAB_N doubles each
  const double *end_tab;
  int end_lo;
  int end_hi;
  _Atomic int next;
  _Atomic bool missing;
  _Atomic uint64_t lines;
} Ply3Batch;

static void ply3_thread_buffers(const Game *game) {
  if (ply3_all == NULL) {
    ply3_all = move_list_create(PLY3_MOVE_CAP);
    ply3_one = move_list_create(1);
    ply3_base = game_duplicate(game);
    ply3_world = game_duplicate(game);
    HEAT_TL_ML(ply3_all);
    HEAT_TL_ML(ply3_one);
    HEAT_TL_GAME(ply3_base);
    HEAT_TL_GAME(ply3_world);
  }
}

// Takes jobs (world s, candidate c) in order until none are left. World s's
// tiles come from (turn seed, s) alone, so every candidate meets the same
// world whichever thread plays it.
static void ply3_batch_work(void *arg) {
  Ply3Batch *b = arg;
  ply3_thread_buffers(b->game);
  tl_sum_tab = b->sum_tab;
  tl_end_tab = b->end_tab;
  tl_end_lo = b->end_lo;
  tl_end_hi = b->end_hi;
  const int total = (b->s1 - b->s0) * b->nc;
  int built_s = -1;
  for (;;) {
    const int j = atomic_fetch_add(&b->next, 1);
    if (j >= total || atomic_load(&b->missing)) {
      break;
    }
    const int s = b->s0 + j / b->nc;
    const int c = j % b->nc;
    if (!b->in[c]) {
      continue;
    }
    if (s != built_s) {
      uint64_t rng = heat_pick_mix(b->seed, (uint64_t)s + 1);
      ply3_world_build(ply3_base, b->game, b->opp, b->kept_sampler,
                       b->thrown_sampler, &rng);
      built_s = s;
    }
    bool missing = false;
    const double v = ply3_line(&b->cands[c], b->mover, b->cand_p[c], &missing);
    if (missing) {
      atomic_store(&b->missing, true);
      break;
    }
    b->vals[(size_t)c * (size_t)b->max_s + (size_t)s] = (float)v;
    atomic_fetch_add(&b->lines, 1);
    if (ply3_live_on) {
      atomic_fetch_add(&ply3_live_sum[c], (int64_t)llround(v * 1e6));
      atomic_fetch_add(&ply3_live_n[c], 1);
      atomic_fetch_add(&ply3_live_lines, 1);
      ply3_live_push_line(c, v);
      ply3_progress(b->game, b->cands, b->nc, b->cand_p, b->in, b->s0, 0, -1,
                    0);
    }
  }
}

// MAGPIE_HEAT_PICK_BAI: the race as magpie's best-arm identification. Arm c's
// n-th sample is candidate c's line in world n -- the world the race's round
// would build for line n -- so arms share worlds by ordinal (bai's paired
// test). Per arm: win% sum (fixed point 1e-9), lead sum, sample count.
// Tie stop (the race's _RACE_TIE rule, which magpie's bai lacks): every
// PLY3_BAI_CHECK lines one thread checks, on the blended samples paired by
// world, whether no candidate's mean difference from the leader +
// _RACE_Z standard errors reaches _RACE_TIE (each with >= _RACE_MIN pairs);
// then it interrupts bai, which returns its current best.
// 2026-12-18 (user: F12 ORDS vs F12 RODS ran 212,000 lines each to the line limit -> "can't
// it just store as much as it needs, the timer will stop it"): the tie check read only the
// first max_s (10,000) samples per arm, so its se stopped shrinking at ~0.195 pts and
// 2.576 se ~ the 0.5-pt tie bound -- a truly tied pair could never stop. Samples are now kept
// for every line, in blocks allocated as the race reaches them (PLY3_BAI_BLOCK floats, NAN =
// not written), and the check keeps running paired sums per (candidate, leader) pair, adding
// only the lines finished since its last look.
enum { PLY3_BAI_CHECK = 1000, PLY3_BAI_BLOCK = 16384, PLY3_BAI_BLOCKS = 4096 };
enum { PLY3_KL_BINS = 4001 };
typedef struct Ply3BaiPair {
  uint64_t upto;   // samples [0, upto) folded in
  double sum;
  double sum2;
  int64_t k;
  // RACE_MODE=kllucb: histogram of x = (arm - leader + 1) / 2 in [0, 1], each x rounded UP to
  // a multiple of 1 / (PLY3_KL_BINS - 1) (so the bound stays an upper bound; <= 0.05 win pts);
  // allocated on the pair's first fold
  uint32_t *hist;
  int64_t ucb_k;     // k when ucb_diff was computed (0 = never)
  double ucb_diff;   // cached KL upper bound on mean(arm - leader)
} Ply3BaiPair;
typedef struct Ply3Bai {
  Ply3Batch b;
  uint64_t gen;
  _Atomic int64_t win_sum[PLY3_MAX_K];
  _Atomic int64_t lead_sum[PLY3_MAX_K];
  _Atomic int64_t u_sum[PLY3_MAX_K];
  _Atomic uint64_t n[PLY3_MAX_K];
  // blended sample of (arm, world n): block (n / BLOCK) of arm at
  // ublocks[arm * PLY3_BAI_BLOCKS + n / BLOCK]; NULL block / NAN = not written
  float *_Atomic *ublocks;
  Ply3BaiPair *pairs;   // [c * nc + leader], the tie check's running sums
  // the last tie check's blocking pair (for the report): arm, leader, paired lines folded,
  // arm's x->n, mean (arm - leader) and mean + z se (NAN when k < race_min)
  int block_arm;
  int block_lead;
  int64_t block_k;
  uint64_t block_n;
  double block_mean;
  double block_bound;
  // RACE_MODE kllucb: the challenger the last tie check chose (-1 = none yet), read by
  // magpie's top-two scheduler through ply3_bai_challenger
  _Atomic int challenger;
  // 2026-12-19 live36: the last tie check's leader (-1 = none yet). kllucb: read by magpie's
  // scheduler through ply3_bai_leader, so the leader the bounds are taken against is the arm
  // sampled (zb_match1 g15 N1 GOA led on 2,044 lines while magpie's astar, the highest
  // COMMITTED mean, was another arm -> the tie bound never closed). Both modes: tie_lead =
  // the leader of the check that stopped the race = the arm the tie proves epsilon-good,
  // played instead of magpie's best arm.
  _Atomic int leader;
  int tie_lead;
  int magpie_best;    // bai_result_get_best_arm before the tie-leader swap (report)
  ThreadControl *tc;
  cpthread_mutex_t check_mu;
  _Atomic uint64_t since_check;
  _Atomic bool tied;
} Ply3Bai;

static void ply3_bai_uset(Ply3Bai *x, uint64_t arm, uint64_t n, float u) {
  const uint64_t blk = n / PLY3_BAI_BLOCK;
  if (blk >= PLY3_BAI_BLOCKS) {
    log_fatal("heatpick: BAI arm %llu reached %llu lines (block table full)",
              (unsigned long long)arm, (unsigned long long)n);
  }
  float *_Atomic *slot = &x->ublocks[arm * PLY3_BAI_BLOCKS + blk];
  float *p = atomic_load(slot);
  if (p == NULL) {
    float *fresh = malloc_or_die(sizeof(float) * PLY3_BAI_BLOCK);
    for (int i = 0; i < PLY3_BAI_BLOCK; i++) {
      fresh[i] = NAN;
    }
    float *expected = NULL;
    if (atomic_compare_exchange_strong(slot, &expected, fresh)) {
      p = fresh;
    } else {
      free(fresh);   // another thread made it first
      p = expected;
    }
  }
  p[n % PLY3_BAI_BLOCK] = u;
}

static float ply3_bai_uget(const Ply3Bai *x, int arm, uint64_t n) {
  const uint64_t blk = n / PLY3_BAI_BLOCK;
  if (blk >= PLY3_BAI_BLOCKS) {
    return NAN;
  }
  const float *p = atomic_load(&x->ublocks[(size_t)arm * PLY3_BAI_BLOCKS + blk]);
  return p != NULL ? p[n % PLY3_BAI_BLOCK] : NAN;
}

// K_inf(F, mu) for F on [0, 1] (Honda & Takemura 2010): max over lambda in [0, 1/(1 - mu))
// of sum_j p_j log(1 - lambda (x_j - mu)), concave in lambda (golden-section search).
// 0 when mean(F) >= mu. (Same as the 12-17 live26 KL build.)
static double ply3_kinf(const double *xs, const double *ps, int m, double mu) {
  if (mu >= 1.0) {
    return INFINITY;
  }
  const double phi = 0.6180339887498949;
  double lo = 0.0;
  double hi = (1.0 / (1.0 - mu)) * (1.0 - 1e-12);
  double best = 0.0;
  for (int iter = 0; iter < 48; iter++) {
    const double l1 = hi - phi * (hi - lo);
    const double l2 = lo + phi * (hi - lo);
    double f1 = 0.0;
    double f2 = 0.0;
    for (int j = 0; j < m; j++) {
      f1 += ps[j] * log(1.0 - l1 * (xs[j] - mu));
      f2 += ps[j] * log(1.0 - l2 * (xs[j] - mu));
    }
    if (f1 < f2) {
      lo = l1;
      best = f2 > best ? f2 : best;
    } else {
      hi = l2;
      best = f1 > best ? f1 : best;
    }
  }
  return best;
}

// The pair's KL-UCB on mean(arm - leader): the largest mu with k K_inf(F_k, mu) <= z^2 / 2 for
// x = (arm - leader + 1) / 2 (bisection, ends on the upper side), as 2 mu - 1.
static double ply3_kl_ucb_diff(const Ply3BaiPair *pr) {
  static _Thread_local double xs[PLY3_KL_BINS];
  static _Thread_local double ps[PLY3_KL_BINS];
  int m = 0;
  double mean = 0.0;
  const double kk = (double)pr->k;
  for (int j = 0; j < PLY3_KL_BINS; j++) {
    if (pr->hist[j] != 0) {
      xs[m] = (double)j / (double)(PLY3_KL_BINS - 1);
      ps[m] = (double)pr->hist[j] / kk;
      mean += xs[m] * ps[m];
      m++;
    }
  }
  const double beta = 0.5 * heat_pick_race_z * heat_pick_race_z;
  double lo = mean;
  double hi = 1.0;
  for (int it = 0; it < 40 && hi - lo > 1e-7; it++) {
    const double mid = 0.5 * (lo + hi);
    if (kk * ply3_kinf(xs, ps, m, mid) <= beta) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 2.0 * hi - 1.0;
}

static void ply3_bai_tie_check(Ply3Bai *x) {
  const int nc = x->b.nc;
  int lead = -1;
  double lead_u = 0.0;
  for (int c = 0; c < nc; c++) {
    const uint64_t n = atomic_load(&x->n[c]);
    if (n == 0) {
      return;
    }
    const double u = (double)atomic_load(&x->u_sum[c]) * 1e-9 / (double)n;
    if (lead < 0 || u > lead_u) {
      lead = c;
      lead_u = u;
    }
  }
  atomic_store(&x->leader, lead);     // 2026-12-19 live36 (ply3_bai_leader)
  // 2026-12-18 RACE_MODE: every arm's bound (no early return), the challenger, the stop
  bool all_tied = true;
  int chal = -1;
  double chal_v = 0.0;
  double worst = -INFINITY;
  for (int c = 0; c < nc; c++) {
    if (c == lead) {
      continue;
    }
    // 2026-12-18 (user "it still seems like it is taking an inordinate amount of time on chiz vs
    // dzho": report 07229, 130K lines each, se ~0.08 over all lines, still ran to the timeout):
    // x->n also counts speculative lines BAI throws away, so it can run ahead of the stored
    // lines and an n-based frontier skipped lines for good. Walk the stored lines instead: fold
    // ordinal i once both arms have it, stop at the first one not written yet.
    Ply3BaiPair *pr = &x->pairs[(size_t)c * (size_t)nc + (size_t)lead];
    for (uint64_t i = pr->upto;; i++) {
      const float a = ply3_bai_uget(x, c, i);
      const float b = ply3_bai_uget(x, lead, i);
      if (isnan(a) || isnan(b)) {
        pr->upto = i;
        break;
      }
      const double d = (double)a - (double)b;
      pr->sum += d;
      pr->sum2 += d * d;
      pr->k++;
      if (heat_pick_race_mode == 2) {
        if (pr->hist == NULL) {
          pr->hist = calloc_or_die(PLY3_KL_BINS, sizeof(uint32_t));
        }
        double xv = 0.5 * (d + 1.0);
        xv = xv < 0.0 ? 0.0 : (xv > 1.0 ? 1.0 : xv);
        int bin = (int)ceil(xv * (double)(PLY3_KL_BINS - 1));
        bin = bin > PLY3_KL_BINS - 1 ? PLY3_KL_BINS - 1 : bin;
        pr->hist[bin]++;
      }
    }
    const int64_t k = pr->k;
    double mean = NAN;
    double bound = INFINITY;   // too few paired lines: blocks, and is the first to sample
    if (k >= heat_pick_race_min && k >= 2) {
      mean = pr->sum / (double)k;
      if (heat_pick_race_mode == 2) {
        if (pr->ucb_k == 0 || k >= pr->ucb_k + pr->ucb_k / 50 + 1 ||
            k - pr->ucb_k >= 2000) {
          pr->ucb_diff = ply3_kl_ucb_diff(pr);
          pr->ucb_k = k;
        }
        bound = pr->ucb_diff;
      } else {
        double var = (pr->sum2 - (double)k * mean * mean) / (double)(k - 1);
        if (var < 0.0) {
          var = 0.0;
        }
        bound = mean + heat_pick_race_z * sqrt(var / (double)k);
      }
    }
    if (!(bound < heat_pick_race_tie)) {
      all_tied = false;
    }
    if (bound > worst) {
      worst = bound;
      x->block_arm = c;
      x->block_lead = lead;
      x->block_k = k;
      x->block_n = atomic_load(&x->n[c]);
      x->block_mean = mean;
      x->block_bound = k >= heat_pick_race_min ? bound : NAN;
    }
    if (heat_pick_race_mode == 2) {
      if (chal < 0 || bound > chal_v) {
        chal = c;
        chal_v = bound;
      }
    }
  }
  if (heat_pick_race_mode != 0) {
    atomic_store(&x->challenger, chal);
  }
  if (!all_tied) {
    return;
  }
  x->tie_lead = lead;                 // 2026-12-19 live36: the arm the tie proves eps-good
  atomic_store(&x->tied, true);
  thread_control_set_status(x->tc, THREAD_CONTROL_STATUS_USER_INTERRUPT);
}

// magpie's top-two scheduler asks for the challenger (BAIOptions.challenger_func)
static int ply3_bai_challenger(void *ctx, int astar_index) {
  Ply3Bai *x = ctx;
  const int c = atomic_load(&x->challenger);
  // 2026-12-19 live36: compared with OUR leader (the round's other half, ply3_bai_leader);
  // before the first tie check (leader -1) magpie's astar is the leader
  const int l = atomic_load(&x->leader);
  return c == (l >= 0 ? l : astar_index) ? -1 : c;
}

// 2026-12-19 live36 (BAIOptions.leader_func, kllucb): the tie check's leader leads the round
static int ply3_bai_leader(void *ctx, int astar_index) {
  (void)astar_index;
  Ply3Bai *x = ctx;
  return atomic_load(&x->leader);
}

static _Atomic uint64_t ply3_bai_gen = 0;
// The world this thread last built into ply3_base: (pick generation, n).
static _Thread_local uint64_t tl_bai_built_gen = 0;
static _Thread_local uint64_t tl_bai_built_n = 0;

static double ply3_bai_sample(void *ctx, uint64_t arm, uint64_t n,
                              int thread_index) {
  (void)thread_index;
  Ply3Bai *x = ctx;
  Ply3Batch *b = &x->b;
  ply3_thread_buffers(b->game);
  tl_sum_tab = b->sum_tab;
  tl_end_tab = b->end_tab;
  tl_end_lo = b->end_lo;
  tl_end_hi = b->end_hi;
  if (atomic_load(&b->missing)) {
    return 0.0;
  }
  if (tl_bai_built_gen != x->gen || tl_bai_built_n != n) {
    uint64_t rng = heat_pick_mix(b->seed, n + 1);
    ply3_world_build(ply3_base, b->game, b->opp, b->kept_sampler,
                     b->thrown_sampler, &rng);
    tl_bai_built_gen = x->gen;
    tl_bai_built_n = n;
  }
  bool missing = false;
  tl_line_lead = 0.0;
  const double v =
      ply3_line(&b->cands[arm], b->mover, b->cand_p[arm], &missing);
  if (missing) {
    atomic_store(&b->missing, true);
    return 0.0;
  }
  const double lead = tl_line_lead;
  if (n < (uint64_t)b->max_s) {
    b->vals[(size_t)arm * (size_t)b->max_s + (size_t)n] = (float)v;
  }
  atomic_fetch_add(&x->win_sum[arm], (int64_t)llround(v * 1e9));
  atomic_fetch_add(&x->lead_sum[arm], (int64_t)llround(lead));
  atomic_fetch_add(&x->n[arm], 1);
  atomic_fetch_add(&b->lines, 1);
  if (ply3_live_on) {
    atomic_fetch_add(&ply3_live_sum[arm], (int64_t)llround(v * 1e6));
    atomic_fetch_add(&ply3_live_lead_sum[arm], (int64_t)llround(lead));
    atomic_store(&ply3_live_cand_ns[arm], (int64_t)(ply3_live_secs() * 1e9));
    for (int k = 0; k < tl_own2_nsq; k++) {   // 2026-12-17 own2 (sum lines only)
      atomic_fetch_add_explicit(&ply3_own2[arm][tl_own2_sq[k]], (int64_t)tl_own2_pts * 100,
                                memory_order_relaxed);
    }
    atomic_fetch_add(&ply3_live_n[arm], 1);
    atomic_fetch_add(&ply3_live_lines, 1);
    ply3_live_push_line((int)arm, v);
    ply3_progress(b->game, b->cands, b->nc, b->cand_p, b->in, 0, 0, -1, 0);
  }
  const double u = sim_utility_blend(v, double_to_equity(lead), 1.0,
                                     heat_pick_bai_wspread, heat_pick_bai_scale);
  ply3_bai_uset(x, arm, n, (float)u);
  atomic_fetch_add(&x->u_sum[arm], (int64_t)llround(u * 1e9));
  if (atomic_fetch_add(&x->since_check, 1) % PLY3_BAI_CHECK ==
          PLY3_BAI_CHECK - 1 &&
      !atomic_load(&x->tied) && pthread_mutex_trylock(&x->check_mu) == 0) {
    ply3_bai_tie_check(x);
    cpthread_mutex_unlock(&x->check_mu);
  }
  return u;
}

// Runs bai over x's candidates; returns the best arm (-1 when a line had no
// model) and its stop status in *status.
static int ply3_run_bai(Ply3Bai *x, bai_result_status_t *status) {
  x->gen = atomic_fetch_add(&ply3_bai_gen, 1) + 1;
  for (int c = 0; c < x->b.nc; c++) {
    atomic_init(&x->win_sum[c], 0);
    atomic_init(&x->lead_sum[c], 0);
    atomic_init(&x->u_sum[c], 0);
    atomic_init(&x->n[c], 0);
  }
  const size_t nblk = (size_t)x->b.nc * PLY3_BAI_BLOCKS;
  x->ublocks = malloc_or_die(sizeof(float *_Atomic) * nblk);
  for (size_t i = 0; i < nblk; i++) {
    atomic_init(&x->ublocks[i], NULL);
  }
  const size_t npair = (size_t)x->b.nc * (size_t)x->b.nc;
  x->pairs = calloc_or_die(npair, sizeof(Ply3BaiPair));
  x->block_arm = -1;
  x->block_lead = -1;
  x->block_k = 0;
  x->block_n = 0;
  x->block_mean = NAN;
  x->block_bound = NAN;
  atomic_init(&x->challenger, -1);
  atomic_init(&x->leader, -1);         // 2026-12-19 live36
  x->tie_lead = -1;
  x->magpie_best = -1;
  cpthread_mutex_init(&x->check_mu);
  atomic_init(&x->since_check, 0);
  atomic_init(&x->tied, false);
  const RandomVariablesArgs rv_args = {.type = RANDOM_VARIABLES_CALLBACK,
                                       .num_rvs = (uint64_t)x->b.nc,
                                       .callback = ply3_bai_sample,
                                       .callback_ctx = x};
  RandomVariables *rvs = rvs_create(&rv_args);
  const BAIOptions opts = {
      .sampling_rule = BAI_SAMPLING_RULE_TOP_TWO_IDS,
      .threshold = BAI_THRESHOLD_GK16,
      .delta = heat_pick_bai_delta,
      .sample_limit = (uint64_t)x->b.nc * (uint64_t)x->b.max_s,
      .sample_minimum = (uint64_t)heat_pick_race_min,
      .time_limit_seconds = heat_pick_time_limit > 0 ? heat_pick_time_limit : 0,
      .num_threads = heat_pick_threads > 0 ? heat_pick_threads : 1,
      .parent_worker_thread_index = 0,
      .cutoff = 0.0,
      .arm_avoid_prune = NULL,
      .num_arm_avoid_prune = 0,
      .draws_per_sample = 1,
      // 2026-12-18 RACE_MODE kllucb: the tie check's challenger
      .challenger_func = heat_pick_race_mode != 0 ? ply3_bai_challenger : NULL,
      .challenger_ctx = x,
      // 2026-12-19 live36: kllucb samples its own leader (not magpie's astar)
      .leader_func = heat_pick_race_mode == 2 ? ply3_bai_leader : NULL};
  ThreadControl *tc = thread_control_create();
  x->tc = tc;
  BAIResult *res = bai_result_create();
  bai(&opts, rvs, tc, NULL, res);
  int best = atomic_load(&x->b.missing) ? -1 : bai_result_get_best_arm(res);
  // 2026-12-19 live36: a tie stop proves its OWN leader eps-good (every other arm's bound vs it
  // < _RACE_TIE), not magpie's best arm (highest committed mean) -> play the tie leader
  x->magpie_best = best;               // for the report's stop line
  if (best >= 0 && atomic_load(&x->tied) && x->tie_lead >= 0 && x->tie_lead != best) {
    best = x->tie_lead;
  }
  *status = bai_result_get_status(res);
  bai_result_destroy(res);
  thread_control_destroy(tc);
  x->tc = NULL;
  rvs_destroy(rvs);
  for (size_t i = 0; i < nblk; i++) {
    free(atomic_load(&x->ublocks[i]));
  }
  free(x->ublocks);
  x->ublocks = NULL;
  for (size_t i = 0; i < npair; i++) {
    free(x->pairs[i].hist);
  }
  free(x->pairs);
  x->pairs = NULL;
  return best;
}

// The pool: heat_pick_threads - 1 workers, started on first use, waiting for
// a batch (ply3_pool_gen changes), each running ply3_batch_work on it.
static cpthread_mutex_t ply3_pool_mu = CPTHREAD_MUTEX_INITIALIZER;
static cpthread_mutex_t ply3_pool_owner = CPTHREAD_MUTEX_INITIALIZER;
static cpthread_cond_t ply3_pool_cv;
static cpthread_cond_t ply3_pool_done;
static void (*ply3_pool_fn)(void *) = NULL;
static void *ply3_pool_ctx = NULL;
static uint64_t ply3_pool_gen = 0;
static int ply3_pool_active = 0;
static int ply3_pool_size = 0;

static void *ply3_pool_main(void *arg) {
  (void)arg;
  uint64_t seen = 0;
  for (;;) {
    cpthread_mutex_lock(&ply3_pool_mu);
    while (ply3_pool_gen == seen) {
      cpthread_cond_wait(&ply3_pool_cv, &ply3_pool_mu);
    }
    seen = ply3_pool_gen;
    void (*fn)(void *) = ply3_pool_fn;
    void *ctx = ply3_pool_ctx;
    cpthread_mutex_unlock(&ply3_pool_mu);
    fn(ctx);
    cpthread_mutex_lock(&ply3_pool_mu);
    if (--ply3_pool_active == 0) {
      cpthread_cond_signal(&ply3_pool_done);
    }
    cpthread_mutex_unlock(&ply3_pool_mu);
  }
  return NULL;
}

// Runs fn(ctx) on the caller and on every pool worker (fn shares out its own
// jobs). One pick owns the pool at a time; any other (autoplay's other games)
// runs fn alone.
static void pool_run(void (*fn)(void *), void *ctx) {
  const int workers = heat_pick_threads - 1;
  const bool pooled =
      workers > 0 && pthread_mutex_trylock(&ply3_pool_owner) == 0;
  if (pooled) {
    cpthread_mutex_lock(&ply3_pool_mu);
    if (ply3_pool_size == 0) {
      cpthread_cond_init(&ply3_pool_cv);
      cpthread_cond_init(&ply3_pool_done);
    }
    while (ply3_pool_size < workers) {
      pthread_t th;
      cpthread_create_with_stack(&th, ply3_pool_main, NULL,
                                 (size_t)16 * 1024 * 1024);
      cpthread_detach(th);
      ply3_pool_size++;
    }
    ply3_pool_fn = fn;
    ply3_pool_ctx = ctx;
    ply3_pool_active = ply3_pool_size;
    ply3_pool_gen++;
    cpthread_cond_broadcast(&ply3_pool_cv);
    cpthread_mutex_unlock(&ply3_pool_mu);
  }
  fn(ctx);
  if (pooled) {
    cpthread_mutex_lock(&ply3_pool_mu);
    while (ply3_pool_active > 0) {
      cpthread_cond_wait(&ply3_pool_done, &ply3_pool_mu);
    }
    cpthread_mutex_unlock(&ply3_pool_mu);
    cpthread_mutex_unlock(&ply3_pool_owner);
  }
}

// The Woogles bot's final choice (vbot_server.py) over the candidates, with
// the bag's spread model: when the best playout win% is < 1% or > 99%, or the
// best is a pass at < 10%, the candidate with the highest predicted spread
// among those whose playout win% equals the best's (2026-12-18); otherwise strategy 2's tie rule: among the candidates
// still in within heat_pick_tie_delta of the best, the highest predicted
// spread (ties: higher win%). Returns the candidate to play.
static int ply3_root_rules(const Game *game, const Move *cands, int best_c,
                           const double *value,
                           int nc, const bool *in, int skip_lo, int skip_hi) {
  const Bag *bag = game_get_bag(game);
  const int bag_key = bag_get_letters(bag) + RACK_SIZE;
  const VModelHier *smod = autoplay_vmh_spread_model(bag_key);
  if (smod == NULL) {
    return best_c;
  }
  const int on = game_get_player_on_turn_index(game);
  const Rack *rack = player_get_rack(game_get_player(game, on));
  const int dist_size = rack_get_dist_size(rack);
  int unseen[VMH_NT] = {0};
  for (int ml = 0; ml < dist_size && ml < VMH_NT; ml++) {
    unseen[ml] = bag_get_letter(bag, (MachineLetter)ml);
  }
  rack_increment_unseen_count(player_get_rack(game_get_player(game, 1 - on)),
                              unseen);
  uint8_t rack_idx[RACK_SIZE];
  int rack_len = 0;
  for (int ml = 0; ml < dist_size; ml++) {
    for (int t = 0; t < rack_get_letter(rack, (MachineLetter)ml); t++) {
      rack_idx[rack_len++] = (uint8_t)ml;
    }
  }
  static _Thread_local VmhTurnCache *spread_cache = NULL;
  if (spread_cache == NULL) {
    spread_cache = vmh_turn_cache_create();
    HEAT_TL_VC(spread_cache);
  }
  vmh_turn_begin(spread_cache, smod, rack_idx, rack_len, unseen,
                 heat_pick_vmh_static, heat_pick_vmh_static_ctx);
  heat_root_pool_apply(game, spread_cache, unseen);
  const int pre_diff =
      equity_to_int(player_get_score(game_get_player(game, on))) -
      equity_to_int(player_get_score(game_get_player(game, 1 - on)));
  double spread[PLY3_MAX_K];
  for (int c = 0; c < nc; c++) {
    const Move *m = &cands[c];
    if (move_get_type(m) == GAME_EVENT_PASS) {
      int d = pre_diff;
      if (smod->pass_sixpass) {
        uint8_t rc[VMH_NT] = {0};
        for (int t = 0; t < rack_len; t++) {
          rc[rack_idx[t]]++;
        }
        d = vmodel_hier_sixpass_diff(rc, unseen, pre_diff);
      }
      spread[c] = vmh_turn_predict(spread_cache, rack_idx, rack_len, 0, d);
      continue;
    }
    uint8_t leave_idx[RACK_SIZE];
    int leave_len = 0;
    const int kind =
        shift_move_leave(rack_idx, rack_len, m, leave_idx, &leave_len);
    if (kind < 0) {
      spread[c] = -1e9;
      continue;
    }
    const int diff =
        pre_diff + (kind == 2 ? equity_to_int(move_get_score(m)) : 0);
    spread[c] = vmh_turn_predict(spread_cache, leave_idx, leave_len, kind, diff);
  }
  // 2026-12-15: each candidate's spread-model prediction in the report (why a decided pick is
  // what it is; AEQUORIN 101 vs LIQUOR 35). Report only.
  if (heat_pick_rep) {
    for (int c = 0; c < nc; c++) {
      string_builder_add_string(heat_pick_rep, "ply3\tspread\t");
      string_builder_add_move(heat_pick_rep, game_get_board(game), &cands[c],
                              game_get_ld(game), false);
      string_builder_add_formatted_string(heat_pick_rep, "\t%.1f\t%.2f\t%s\n", spread[c],
                                          100.0 * value[c],
                                          c >= skip_lo && c < skip_hi ? "added" : "regular");
    }
  }
  const double bv = value[best_c];
  const bool decided =
      bv < heat_pick_lost_cut || bv > 0.99 ||
      (move_get_type(&cands[best_c]) == GAME_EVENT_PASS && bv < 0.10);
  int pick = best_c;
  if (decided) {
    // Decided as won: skip the candidates [skip_lo, skip_hi) (the root's
    // shift_add_union additions; see shift_union_lo).
    const bool won = bv > 0.5;
    // 2026-12-15 (user: "I am not sure why that move was filtered" -> "fix"): an added move is
    // skipped only when its playout win% is below the best of the regular candidates' -- the
    // 12-11 guard skipped every added move, AEQUORIN 101 (bag 6, +95) included
    double main_best = -1.0;
    for (int c = 0; c < nc; c++) {
      if ((c < skip_lo || c >= skip_hi) && value[c] > main_best) {
        main_best = value[c];
      }
    }
    for (int c = 0; c < nc; c++) {
      if (won && c >= skip_lo && c < skip_hi && value[c] < main_best - 1e-9) {
        continue;
      }
      // 2026-12-18 (report 07242: best E3 HEEL 100 %, spread picked E3 YEH at 98.09 % for +8
      // spread; user "shouldn't it only choose between the 100s if there are several"): the
      // spread model only chooses among the candidates whose playout win% equals the best's,
      // within the tie rule's delta (line values are model probabilities: "100.00" = 0.99998)
      // 2026-12-19 (user: "it still plays haywire moves down a ton"): the window applies to WON
      // games only. Lost, it kept just the long-shot fishing moves with the highest ~0.2 %
      // playout win% (report 611: A(RE) 10 keeping AEGINR at -189 over AG(ER) / (O)NAGRI; 15 of 24
      // lost picks in zb_match1d, mean 22.9 predicted points given up); lost -> best spread of all
      if (won && value[c] < bv - heat_pick_tie_delta - 1e-9) {
        continue;
      }
      if (spread[c] > spread[pick]) {
        pick = c;
      }
    }
    if (pick != best_c) {
      atomic_fetch_add(&heat_pick_rule_spread, 1);
    }
  } else if (bag_key >= 8) {
    const double floor_v = bv - heat_pick_tie_delta - 1e-9;
    for (int c = 0; c < nc; c++) {
      if (in[c] && value[c] >= floor_v &&
          (spread[c] > spread[pick] ||
           (spread[c] == spread[pick] && value[c] > value[pick]))) {
        pick = c;
      }
    }
    if (pick != best_c) {
      atomic_fetch_add(&heat_pick_rule_tie, 1);
    }
  }
  return pick;
}

// 2026-12-14 (user: "should the timeline also be broken down into heatmap candidates, bai,
// inference" -> ok): seconds from the pick's start to the race's start (the root census and the
// candidate list), set by ply3_pick; -1 when it returned before a race (rules / one candidate).
// heat_pick_analyze reports it with the total as "heatpick\ttimes".
static double heat_pick_census_secs = -1.0;

static const Move *ply3_pick(Game *game, const Move *opponent_last_move,
                             int unseen) {
  struct timespec t0;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  if (heat_pick_progress_path != NULL && heat_pick_rep != NULL) {
    ply3_live_t0 = t0;
  }
  const int mover = game_get_player_on_turn_index(game);
  const int opp = 1 - mover;
  if (ply3_root == NULL) {
    ply3_root = move_list_create(PLY3_MOVE_CAP);
    ply3_all = move_list_create(PLY3_MOVE_CAP);
    ply3_one = move_list_create(1);
    ply3_base = game_duplicate(game);
    ply3_world = game_duplicate(game);
    HEAT_TL_ML(ply3_root);
    HEAT_TL_ML(ply3_all);
    HEAT_TL_ML(ply3_one);
    HEAT_TL_GAME(ply3_base);
    HEAT_TL_GAME(ply3_world);
  }
  heat_pick_get_shared(game);
  const int k = heat_pick_k < PLY3_MAX_K ? heat_pick_k : PLY3_MAX_K;
  // Rules: what the production picker allows at the root -- a pass (and its
  // win%), exchanges -- and a winning pass-out, played at once.
  AutoplayRulesPick root_rules = {.win = -1.0,
                                  .pass_win = -1.0,
                                  .pass_allowed = false,
                                  .pass_wins_outright = false,
                                  .exch_allowed = true};
  if (heat_pick_rules) {
    const Move *rule_move = autoplay_vmh_rules_pick(game, ply3_all, &root_rules);
    if (rule_move && root_rules.pass_wins_outright &&
        move_get_type(rule_move) == GAME_EVENT_PASS) {
      atomic_fetch_add(&heat_pick_pass_out, 1);
      atomic_fetch_add(&heat_pick_turns, 1);
      move_copy(&ply3_cands[0], rule_move);
      if (heat_pick_rep) {
        string_builder_add_string(heat_pick_rep,
                                  "ply3\ta pass ends the game won: pass\n");
      }
      return &ply3_cands[0];
    }
  }
  // cand_p: each candidate's own value at the root (plain model win%, or the
  // shifted win% with the shifted root; the pass's model win%), the value of
  // a line that empties the bag before the mover's next model turn. The models
  // for bags 8-14 were trained on playouts finished by exact endgame solves.
  double cand_p[PLY3_MAX_K] = {0};
  int nc = 0;
  Equity top_eq = 0;
  int root_skip_lo = 0;
  int root_skip_hi = 0;
  shift_maps_n = 0;   // set again by shift_rank (census maps for <progress>.maps)
  setup_maps_n = 0;   // 2026-12-17: set again by the setup screen (own maps, same file)
  if (heat_pick_root_shift) {
    // Root: the top K of every move by shifted win% (the board's reply
    // distribution from the census).
    nc = shift_rank(game, opponent_last_move, unseen, k,
                    root_rules.exch_allowed, cand_p, &top_eq);
    if (nc < 0) {
      return NULL;
    }
    if (heat_pick_census_only) {
      // MAGPIE_HEAT_PICK_CENSUS_ONLY: the census (and its dump) is all that was asked
      if (heat_pick_rep) {
        string_builder_add_string(heat_pick_rep, "ply3\tcensus only: no race\n");
      }
      return NULL;
    }
    root_skip_lo = shift_union_lo;
    root_skip_hi = shift_union_hi;
    atomic_fetch_add(&heat_pick_shift_turns, 1);
  } else {
    // Root: the top K by the mover's model win%.
    ply3_generate(game, ply3_root, false);
    if (!ply3_score(game, ply3_root)) {
      atomic_fetch_add(&heat_pick_ply3_nomodel, 1);
      return NULL;
    }
    const int n_root = move_list_get_count(ply3_root);
    int top_equity = -1;
    for (int i = 0; i < n_root; i++) {
      const Move *m = move_list_get_move(ply3_root, i);
      if (move_get_type(m) != GAME_EVENT_PASS &&
          (top_equity < 0 ||
           move_get_equity(m) >
               move_get_equity(move_list_get_move(ply3_root, top_equity)))) {
        top_equity = i;
      }
    }
    top_eq = top_equity >= 0
                 ? move_get_equity(move_list_get_move(ply3_root, top_equity))
                 : 0;
    // 2026-12-14 (user: "couldn't it just pick 1000 moves and dump the
    // heatmap"): K_EQUITY / K_PLAIN add to the plain root too (no census).
    // ply3_take_top marks taken moves with ply3_p = -1, so the copy taken
    // before it lets shift_add_union skip them and value the added ones.
    double *plain0 = NULL;
    if (heat_pick_k_equity > 0 || heat_pick_k_plain > 0 || heat_pick_k_score > 0) {
      plain0 = malloc_or_die((size_t)(n_root > 0 ? n_root : 1) * sizeof(double));
      memcpy(plain0, ply3_p, (size_t)n_root * sizeof(double));
    }
    nc = ply3_take_top(n_root, k, root_rules.exch_allowed, cand_p);
    if (plain0 != NULL) {
      nc = shift_add_union(n_root, nc, root_rules.exch_allowed, cand_p, plain0,
                           plain0);
      free(plain0);
    }
  }
  if (nc == 0) {
    atomic_fetch_add(&heat_pick_ply3_nomodel, 1);
    return NULL;
  }
  if (heat_pick_rules && root_rules.pass_allowed && nc < PLY3_MAX_K) {
    move_set_as_pass(&ply3_cands[nc]);
    if (root_rules.pass_win < 0.0) {
      log_fatal("heatpick: the pass rules allow a pass but the pass head gave no value");
    }
    cand_p[nc] = root_rules.pass_win;
    nc++;
    atomic_fetch_add(&heat_pick_pass_cands, 1);
  }
  HeatKeptSampler *kept_sampler = NULL;
  HeatKeptSampler *thrown_sampler = NULL;
  heat_pick_samplers(game, opponent_last_move, unseen, &kept_sampler,
                     &thrown_sampler);
  if (kept_sampler || thrown_sampler) {
    atomic_fetch_add(&heat_pick_skewed, 1);
  }
  // MAGPIE_HEAT_PICK_LINE=sum: the current turn's model on an empty leave, win%
  // by the mover's lead, for every line to read.
  double sum_tab[SUM_TAB_HI - SUM_TAB_LO + 1];
  if (heat_pick_line_sum) {
    if (!ply3_score(game, ply3_root)) {
      atomic_fetch_add(&heat_pick_ply3_nomodel, 1);
      return NULL;
    }
    const uint8_t no_leave[RACK_SIZE] = {0};
    for (int d = SUM_TAB_LO; d <= SUM_TAB_HI; d++) {
      sum_tab[d - SUM_TAB_LO] =
          vmh_turn_predict(ply3_vc, no_leave, 0, 2, d);
    }
  }
  // MAGPIE_HEAT_PICK_LINE_ENDBAG: one table per bag key a line can end at (the
  // mover's last line move: at most 2 * LINE_TURNS moves of <= 7 tiles below the
  // root); a key with no bag model gets tab[0] = -1 (the line uses the root table)
  static _Thread_local double *end_buf = NULL;
  static _Thread_local int end_cap = 0;
  int end_lo = 0;
  int end_hi = -1;
  if (heat_pick_line_sum && heat_pick_line_endbag) {
    const int root_key = bag_get_letters(game_get_bag(game)) + RACK_SIZE;
    end_hi = root_key < HEAT_VMH_BAGS ? root_key : HEAT_VMH_BAGS - 1;
    end_lo = root_key - 2 * heat_pick_line_turns * RACK_SIZE;
    if (end_lo < RACK_SIZE + 1) {
      end_lo = RACK_SIZE + 1;
    }
    const int nk = end_hi >= end_lo ? end_hi - end_lo + 1 : 0;
    if (nk * SUM_TAB_N > end_cap) {
      end_cap = nk * SUM_TAB_N;
      end_buf = realloc_or_die(end_buf, sizeof(double) * (size_t)end_cap);
      HEAT_TL_MEM(end_buf);
    }
    for (int k = end_lo; k <= end_hi; k++) {
      double *tab = end_buf + (size_t)(k - end_lo) * SUM_TAB_N;
      if (heat_pick_vmh_by_bag[k] != NULL) {
        ply3_lead_table(game, heat_pick_vmh_by_bag[k], tab);
      } else {
        tab[0] = -1.0;
      }
    }
    if (heat_pick_rep) {
      // the slope check: win% at a few leads, root table vs each end bag
      static const int leads[] = {-50, -20, 0, 20, 50, 100};
      string_builder_add_formatted_string(heat_pick_rep, "endbag\troot\t%d", root_key);
      for (size_t j = 0; j < sizeof(leads) / sizeof(leads[0]); j++) {
        string_builder_add_formatted_string(heat_pick_rep, "\t%+d:%.3f", leads[j],
                                            sum_tab[leads[j] - SUM_TAB_LO]);
      }
      string_builder_add_string(heat_pick_rep, "\n");
      for (int k = end_hi; k >= end_lo; k--) {
        const double *tab = end_buf + (size_t)(k - end_lo) * SUM_TAB_N;
        if (tab[0] < 0.0) {
          continue;
        }
        string_builder_add_formatted_string(heat_pick_rep, "endbag\tbag\t%d", k);
        for (size_t j = 0; j < sizeof(leads) / sizeof(leads[0]); j++) {
          string_builder_add_formatted_string(heat_pick_rep, "\t%+d:%.3f", leads[j],
                                              tab[leads[j] - SUM_TAB_LO]);
        }
        string_builder_add_string(heat_pick_rep, "\n");
      }
    }
  }
  // The lines, every candidate still in played in the same worlds (common
  // random numbers): SAMPLES worlds each, or a race (heat_pick_race).
  const int max_s = heat_pick_samples;
  float *vals = malloc_or_die(sizeof(float) * (size_t)nc * (size_t)max_s);
  // 2026-12-18 (user "investigate the 4e35"): NAN = no line stored. BAI stores a line by its
  // world index, and a line started but not finished when the race stops leaves a hole below
  // n_s; the report's se_vs_best read that uninitialized memory (4e35). Display only.
  for (size_t i = 0; i < (size_t)nc * (size_t)max_s; i++) {
    vals[i] = NAN;
  }
  int n_s[PLY3_MAX_K] = {0};
  bool in[PLY3_MAX_K];
  for (int c = 0; c < nc; c++) {
    in[c] = true;
  }
  int n_in = nc;
  uint64_t seed = heat_pick_seed(game);
  if (heat_pick_seed_salt) {
    seed = heat_pick_mix(seed, heat_pick_seed_salt);
  }
  bool missing = false;
  uint64_t lines = 0;
  int s = 0;
  {
    struct timespec t_race;
    clock_gettime(CLOCK_MONOTONIC, &t_race);
    heat_pick_census_secs = (double)(t_race.tv_sec - t0.tv_sec) +
                            (double)(t_race.tv_nsec - t0.tv_nsec) / 1e9;
  }
  ply3_live_on = heat_pick_progress_path != NULL && heat_pick_rep != NULL;
  if (ply3_live_on) {
    ply3_live_reset(&t0);
    shift_write_maps(game, ply3_cands, nc);   // the census maps of the candidates (display)
  }
  ply3_progress(game, ply3_cands, nc, cand_p, in, s, 0, -1, 1);
  Ply3Bai *bx = NULL;
  int bai_best = -1;
  bai_result_status_t bai_status = BAI_RESULT_STATUS_NONE;
  if (heat_pick_bai) {
    bx = calloc_or_die(1, sizeof(Ply3Bai));
    bx->b.game = game;
    bx->b.mover = mover;
    bx->b.opp = opp;
    bx->b.nc = nc;
    bx->b.max_s = max_s;
    bx->b.s0 = 0;
    bx->b.s1 = max_s;
    bx->b.cands = ply3_cands;
    bx->b.cand_p = cand_p;
    bx->b.sum_tab = heat_pick_line_sum ? sum_tab : NULL;
    bx->b.end_tab = end_hi >= end_lo ? end_buf : NULL;
    bx->b.end_lo = end_lo;
    bx->b.end_hi = end_hi;
    bx->b.in = in;
    bx->b.vals = vals;
    bx->b.kept_sampler = kept_sampler;
    bx->b.thrown_sampler = thrown_sampler;
    bx->b.seed = seed;
    atomic_init(&bx->b.next, 0);
    atomic_init(&bx->b.missing, false);
    atomic_init(&bx->b.lines, 0);
    bai_best = ply3_run_bai(bx, &bai_status);
    missing = atomic_load(&bx->b.missing);
    lines = atomic_load(&bx->b.lines);
    for (int c = 0; c < nc; c++) {
      n_s[c] = (int)atomic_load(&bx->n[c]);
      if (n_s[c] > s) {
        s = n_s[c];
      }
    }
  } else
  while (s < max_s && !missing && !(heat_pick_race && n_in <= 1)) {
    // With threads, a batch has enough lines for every thread twice over.
    int batch = heat_pick_race_batch;
    if (heat_pick_threads > 1 && n_in > 0) {
      const int want = (2 * heat_pick_threads + n_in - 1) / n_in;
      if (want > batch) {
        batch = want;
      }
    }
    const int end = heat_pick_race && s + batch < max_s ? s + batch : max_s;
    Ply3Batch b = {.game = game,
                   .mover = mover,
                   .opp = opp,
                   .nc = nc,
                   .max_s = max_s,
                   .s0 = s,
                   .s1 = end,
                   .cands = ply3_cands,
                   .cand_p = cand_p,
                   .sum_tab = heat_pick_line_sum ? sum_tab : NULL,
                   .end_tab = end_hi >= end_lo ? end_buf : NULL,
                   .end_lo = end_lo,
                   .end_hi = end_hi,
                   .in = in,
                   .vals = vals,
                   .kept_sampler = kept_sampler,
                   .thrown_sampler = thrown_sampler,
                   .seed = seed};
    atomic_init(&b.next, 0);
    atomic_init(&b.missing, false);
    atomic_init(&b.lines, 0);
    pool_run(ply3_batch_work, &b);
    missing = atomic_load(&b.missing);
    lines += atomic_load(&b.lines);
    for (int c = 0; c < nc; c++) {
      if (in[c]) {
        n_s[c] = end;
      }
    }
    s = end;
    ply3_progress(game, ply3_cands, nc, cand_p, in, s, 0, -1, 1);
    if (heat_pick_race && heat_pick_time_limit > 0 && !missing) {
      struct timespec now;
      clock_gettime(CLOCK_MONOTONIC, &now);
      const double secs = (double)(now.tv_sec - t0.tv_sec) +
                          1e-9 * (double)(now.tv_nsec - t0.tv_nsec);
      if (secs >= heat_pick_time_limit) {
        atomic_fetch_add(&heat_pick_time_stops, 1);
        if (heat_pick_rep) {
          string_builder_add_formatted_string(
              heat_pick_rep, "ply3\ttime limit reached after %.1f s\n", secs);
        }
        break;
      }
    }
    if (!heat_pick_race || missing || s < heat_pick_race_min) {
      continue;
    }
    // The leader by its mean over the s worlds every candidate still in has
    // played; each other one is judged on its paired differences from it.
    int lead = -1;
    double lead_mean = 0.0;
    for (int c = 0; c < nc; c++) {
      if (!in[c]) {
        continue;
      }
      double sum = 0.0;
      for (int i = 0; i < s; i++) {
        sum += vals[(size_t)c * (size_t)max_s + (size_t)i];
      }
      if (lead < 0 || sum / s > lead_mean) {
        lead = c;
        lead_mean = sum / s;
      }
    }
    bool all_tied = true;
    for (int c = 0; c < nc; c++) {
      if (!in[c] || c == lead) {
        continue;
      }
      double sum = 0.0;
      double sum2 = 0.0;
      for (int i = 0; i < s; i++) {
        const double d = (double)vals[(size_t)c * (size_t)max_s + (size_t)i] -
                         (double)vals[(size_t)lead * (size_t)max_s + (size_t)i];
        sum += d;
        sum2 += d * d;
      }
      const double mean = sum / s;
      double var = (sum2 - s * mean * mean) / (s - 1);
      if (var < 0.0) {
        var = 0.0;
      }
      const double bound = heat_pick_race_z * sqrt(var / s);
      if (mean + bound < 0.0) {
        in[c] = false;
        n_in--;
      } else if (fabs(mean) + bound >= heat_pick_race_tie) {
        all_tied = false;
      }
    }
    if (all_tied) {
      break;
    }
  }
  heat_kept_sampler_destroy(kept_sampler);
  heat_kept_sampler_destroy(thrown_sampler);
  if (missing) {
    ply3_live_on = false;
    free(vals);
    free(bx);
    atomic_fetch_add(&heat_pick_ply3_nomodel, 1);
    return NULL;
  }
  double value[PLY3_MAX_K];
  double mean_lead[PLY3_MAX_K] = {0};
  for (int c = 0; c < nc; c++) {
    if (bx) {
      const uint64_t n = atomic_load(&bx->n[c]);
      value[c] = n > 0 ? (double)atomic_load(&bx->win_sum[c]) * 1e-9 / (double)n
                       : cand_p[c];
      mean_lead[c] =
          n > 0 ? (double)atomic_load(&bx->lead_sum[c]) / (double)n : 0.0;
      continue;
    }
    double sum = 0.0;
    for (int i = 0; i < n_s[c]; i++) {
      sum += vals[(size_t)c * (size_t)max_s + (size_t)i];
    }
    value[c] = n_s[c] > 0 ? sum / n_s[c] : cand_p[c];
  }
  int best_c = -1;
  for (int c = 0; c < nc; c++) {
    if (in[c] && (best_c < 0 || value[c] > value[best_c])) {
      best_c = c;
    }
  }
  if (bx && bai_best >= 0 && bai_best < nc) {
    best_c = bai_best;   // best by the blended sample (= by win% at weight 0)
  }
  const bool use_root_rules =
      heat_pick_rules && !(bx && heat_pick_bai_wspread > 0);
  const int pick =
      use_root_rules ? ply3_root_rules(game, ply3_cands, best_c, value, nc, in,
                                   root_skip_lo, root_skip_hi)
                 : best_c;
  if (bx) {
    ply3_live_stop =
        atomic_load(&bx->tied)                          ? "tie"
        : bai_status == BAI_RESULT_STATUS_THRESHOLD     ? "confident"
        : bai_status == BAI_RESULT_STATUS_SAMPLE_LIMIT  ? "line limit"
        : bai_status == BAI_RESULT_STATUS_TIMEOUT       ? "time limit"
                                                        : "other";
  }
  ply3_progress(game, ply3_cands, nc, cand_p, in, s, 1, pick, 1);
  ply3_live_on = false;
  if (heat_pick_rep) {
    string_builder_add_formatted_string(
        heat_pick_rep,
        "ply3\tcand\tmove\tscore\troot_win (%s)\tplayout_win\tlines\tstatus"
        "\tse_vs_best\n",
        heat_pick_root_shift ? "shifted" : "plain model");
    for (int c = 0; c < nc; c++) {
      string_builder_add_formatted_string(heat_pick_rep, "ply3\t%d\t", c + 1);
      heat_pick_rep_move(game, &ply3_cands[c]);
      // paired SE of (best - c) over the worlds both played, in % points
      double se = 0.0;
      const int nb = best_c >= 0 ? n_s[best_c] : 0;
      int np = n_s[c] < nb ? n_s[c] : nb;
      if (np > max_s) {
        np = max_s;   // BAI: only the first SAMPLES lines of an arm are kept
      }
      if (c != best_c && np > 1) {
        double sum = 0.0;
        double sum2 = 0.0;
        int npair = 0;   // worlds both lines were stored for (NAN = none)
        for (int i = 0; i < np; i++) {
          const float a = vals[(size_t)best_c * (size_t)max_s + i];
          const float b = vals[(size_t)c * (size_t)max_s + i];
          if (isnan(a) || isnan(b)) {
            continue;
          }
          const double d = (double)a - (double)b;
          sum += d;
          sum2 += d * d;
          npair++;
        }
        if (npair > 1) {
          const double mean = sum / npair;
          const double var = (sum2 - npair * mean * mean) / (npair - 1);
          se = var > 0 ? 100.0 * sqrt(var / npair) : 0.0;
        }
      }
      string_builder_add_formatted_string(
          heat_pick_rep, "\t%d\t%.2f\t%.2f\t%d\t%s%s%s\t%.3f\n",
          equity_to_int(move_get_score(&ply3_cands[c])), 100.0 * cand_p[c],
          100.0 * value[c], n_s[c], in[c] ? "in" : "out",
          c == best_c ? " best" : "", c == pick ? " PICK" : "", se);
    }
    string_builder_add_formatted_string(heat_pick_rep,
                                        "ply3\tlines played: %llu\n",
                                        (unsigned long long)lines);
    if (heat_pick_line_egsolve > 0) {
      // cumulative in this process (the heatpick command: this pick)
      const uint64_t eok = atomic_load(&heat_pick_egsolve_ok);
      const uint64_t efail = atomic_load(&heat_pick_egsolve_fail);
      string_builder_add_formatted_string(
          heat_pick_rep,
          "ply3\tendgame solves (process so far): %llu solved, %llu no depth "
          "(static playout), mean %.1f ms\n",
          (unsigned long long)eok, (unsigned long long)efail,
          eok + efail ? 1e-6 * (double)atomic_load(&heat_pick_egsolve_ns) /
                            (double)(eok + efail)
                      : 0.0);
    }
    if (heat_pick_line_endreal) {
      string_builder_add_formatted_string(
          heat_pick_rep,
          "ply3\treal end-state values (process so far): %llu lines by the end bag's model, "
          "%llu on the root table (pass or no model)\n",
          (unsigned long long)atomic_load(&heat_pick_endreal_lines),
          (unsigned long long)atomic_load(&heat_pick_endreal_miss));
    }
    if (bx) {
      static const char *const bai_status_names[] = {
          "none",    "threshold",       "win% cutoff", "sample limit",
          "timeout", "user interrupt", "movegen budget"};
      string_builder_add_formatted_string(
          heat_pick_rep, "ply3\tbai stop: %s, best arm %d%s\n",
          atomic_load(&bx->tied) ? "tie (race tie rule)"
          : (int)bai_status >= 0 && (int)bai_status < 7
              ? bai_status_names[bai_status]
              : "?",
          bai_best + 1,
          // 2026-12-19 live36: the tie leader replaced magpie's best arm
          bx->magpie_best >= 0 && bx->magpie_best != bai_best ? " (tie leader; BAI's was other)"
                                                               : "");
      if (bx->magpie_best >= 0 && bx->magpie_best != bai_best) {
        string_builder_add_formatted_string(heat_pick_rep, "ply3\tBAI best arm was %d\n",
                                            bx->magpie_best + 1);
      }
      if (!atomic_load(&bx->tied) && bx->block_arm >= 0) {
        // 2026-12-18: why the tie rule did not stop the race (last check)
        string_builder_add_formatted_string(
            heat_pick_rep,
            "ply3\ttie check blocked by cand %d vs leader %d: %lld paired lines (cand n %llu), "
            "mean %.3f pts, mean + z se %.3f pts (tie %.3f pts, min %d lines)\n",
            bx->block_arm + 1, bx->block_lead + 1, (long long)bx->block_k,
            (unsigned long long)bx->block_n, 100.0 * bx->block_mean, 100.0 * bx->block_bound,
            100.0 * heat_pick_race_tie, heat_pick_race_min);
      }
      string_builder_add_string(heat_pick_rep, "ply3\tbai mean lead:");
      for (int c = 0; c < nc; c++) {
        string_builder_add_formatted_string(heat_pick_rep, " %d:%.1f", c + 1,
                                            mean_lead[c]);
      }
      string_builder_add_string(heat_pick_rep, "\n");
    }
  }
  free(vals);
  free(bx);
  atomic_fetch_add(&heat_pick_lines, lines);
  atomic_fetch_add(&heat_pick_turns, 1);
  atomic_fetch_add(&heat_pick_candidates, (uint64_t)nc);
  if (move_get_equity(&ply3_cands[pick]) < top_eq) {
    atomic_fetch_add(&heat_pick_changed, 1);
  }
  return &ply3_cands[pick];
}

// The leave (as tile indices) and model kind (1 exchange, 2 tile placement) of
// a move of the rack rack_idx; -1 for anything else (pass).
static int shift_move_leave(const uint8_t *rack_idx, int rack_len,
                            const Move *m, uint8_t *leave_idx,
                            int *leave_len) {
  int kind;
  switch (move_get_type(m)) {
  case GAME_EVENT_EXCHANGE:
    kind = 1;
    break;
  case GAME_EVENT_TILE_PLACEMENT_MOVE:
    kind = 2;
    break;
  default:
    return -1;
  }
  uint8_t played[32] = {0};
  for (int k = 0; k < move_get_tiles_length(m); k++) {
    MachineLetter L = move_get_tile(m, k);
    if (kind != 1 && L == PLAYED_THROUGH_MARKER) {
      continue;
    }
    if (get_is_blanked(L)) {
      L = BLANK_MACHINE_LETTER;
    }
    played[L & 31]++;
  }
  *leave_len = 0;
  for (int k = 0; k < rack_len; k++) {
    const uint8_t t = rack_idx[k];
    if (played[t & 31]) {
      played[t & 31]--;
    } else {
      leave_idx[(*leave_len)++] = t;
    }
  }
  return kind;
}

// The census arguments for the opponent's racks after a candidate of game
// (the candidate is set by the caller).
static HeatCensusArgs shift_census_args(Game *game,
                                        HeatKeptSampler *kept_sampler,
                                        HeatKeptSampler *thrown_sampler) {
  const HeatCensusArgs args = {.game = game,
                               .candidate = NULL,
                               .kind = HEAT_KIND_OPP,
                               .number_of_threads = 1,
                               .shared = heat_pick_get_shared(game),
                               .sample_racks = heat_pick_racks,
                               .sample_seed = heat_pick_seed(game),
                               .summary_only = true,
                               .opp_kept_sampler = kept_sampler,
                               .opp_thrown_sampler = thrown_sampler};
  return args;
}

static void shift_ensure_buffers(void) {
  if (ply3_root == NULL) {
    ply3_root = move_list_create(PLY3_MOVE_CAP);
    HEAT_TL_ML(ply3_root);
  }
  if (heat_pick_result == NULL) {
    heat_pick_result = malloc_or_die(sizeof(HeatCensusResult));
    HEAT_TL_MEM(heat_pick_result);
  }
}

// The root ranking's censuses on the pool (MAGPIE_HEAT_PICK_THREADS): job t is
// move idx[t] of list; its reply-score histogram, E[reply score] and reply
// bingo share are copied out. Every census has the turn's seed, so the results
// do not depend on which thread runs it.
typedef struct {
  HeatCensusArgs args;
  MoveList *list;
  const int *idx;
  int n;
  double *hist;
  double *erep;
  double *pbingo;
  // each list move's plain model win% (rep_plain, by list index), or NULL: the
  // dashboard's top list is ranked by it (display only)
  const double *plain;
  _Atomic int next;
} ShiftJobs;

// MAGPIE_HEAT_PICK_PROGRESS during the root census (before the race): "root\t
// secs\tdone\ttotal" then the last moves finished, newest first, as "move\t
// text\tscore\te_reply\tp_reply_bingo". Same file, throttle and lock as the
// race's snapshots.
enum { SHIFT_LIVE_RING = 8 };
static bool shift_live_on = false;
static const Game *shift_live_game = NULL;
static _Atomic int shift_live_done;
static _Atomic int shift_live_ring[SHIFT_LIVE_RING];
static _Atomic int shift_live_pos;
static int shift_live_seq = 0; // census number, in the header and .moves
// 2026-12-14 (user: "the heatmap doesn't show up for every race candidate when they are on
// the board"): with the progress output on, the root census keeps every move's reply points
// map (HeatCensusResult.reply_pts, indexed by ply3_root move), and the race candidates' maps
// go to <progress>.maps before the race (the dashboard's own poolheat runs were too slow:
// 12 of 65 candidates mapped in time). Display only.
static float *shift_maps = NULL;
static unsigned char *shift_maps_have = NULL;
static size_t shift_maps_cap = 0; // moves
static int shift_maps_n = 0;      // ply3_root moves covered this pick (0 = none)
// 2026-12-17 (user: superimpose "the red and green heatmaps on the bai playouts" -> "try it"):
// with the progress output on, the setup screen keeps every screened move's OWN next-move points
// map (HeatCensusResult.reply_pts of the HEAT_KIND_SELF census, by ply3_root index), and
// shift_write_maps adds the race candidates' to <progress>.maps as "own" lines. Display only.
static float *setup_maps = NULL;
static unsigned char *setup_maps_have = NULL;
static size_t setup_maps_cap = 0; // moves
static int setup_maps_n = 0;      // ply3_root moves covered this pick (0 = none)

// 2026-12-17 (user: the held 1.5 s animations "don't show the top candidate word like before"):
// a stage's forced snapshots (its start and its end) are also kept in <progress><suffix>
// (".root_last" / ".setup_last"); the next stage overwrites the progress file within
// milliseconds, so on short late-game stages the viewer's 250 ms poll never saw the end
// snapshot's "lead" line. The last forced write = the stage's final one. Display only.
static void progress_keep(const char *suffix, const char *text) {
  char path[1024], tmp[1100];
  snprintf(path, sizeof(path), "%s%s", heat_pick_progress_path, suffix);
  snprintf(tmp, sizeof(tmp), "%s.tmp", path);
  FILE *f = fopen(tmp, "w");
  if (f != NULL) {
    fputs(text, f);
    fclose(f);
    rename(tmp, path);
  }
}

static void shift_progress(const ShiftJobs *j, int force) {
  const double secs = ply3_live_secs();
  const int64_t ns = (int64_t)(secs * 1e9);
  if (!force && ns - atomic_load(&ply3_live_last_ns) < 500000000) {
    return;
  }
  int expect = 0;
  if (!atomic_compare_exchange_strong(&ply3_live_writing, &expect, 1)) {
    if (!force) {
      return;
    }
    while (!atomic_compare_exchange_strong(&ply3_live_writing, &expect, 1)) {
      expect = 0;
    }
  }
  atomic_store(&ply3_live_last_ns, ns);
  StringBuilder *sb = string_builder_create();
  string_builder_add_formatted_string(sb, "root\t%.2f\t%d\t%d\t%d\n", secs,
                                      atomic_load(&shift_live_done), j->n,
                                      shift_live_seq);
  const int pos = atomic_load(&shift_live_pos);
  for (int r = 0; r < SHIFT_LIVE_RING && r < pos; r++) {
    const int t = atomic_load(&shift_live_ring[(pos - 1 - r) % SHIFT_LIVE_RING]);
    if (t < 0 || t >= j->n) {
      continue;
    }
    const Move *m = move_list_get_move(j->list, j->idx[t]);
    string_builder_add_string(sb, "move\t");
    string_builder_add_move(sb, game_get_board(shift_live_game), m,
                            game_get_ld(shift_live_game), false);
    string_builder_add_formatted_string(sb, "\t%d\t%.2f\t%.4f\n",
                                        equity_to_int(move_get_score(m)),
                                        j->erep[t], j->pbingo[t]);
  }
  // 2026-12-14 (user: "have them race according to expected hastybot score",
  // then "rank by score - opponent expected score"): the 10 scored moves with
  // the highest score - expected HastyBot reply so far, highest first, as
  // "top\ttext\tscore\te_reply\tp_reply_bingo\tnet" (display only).
  // 2026-12-14 (user: "can the model score be included in the census next to the score
  // difference" -> "actually sort on the model score"): ranked by the move's plain model
  // win% (j->plain; net when there is none), which is the 7th column.
  enum { SHIFT_LIVE_TOP = 10 };
  int top[SHIFT_LIVE_TOP];
  double top_net[SHIFT_LIVE_TOP];
  double top_key[SHIFT_LIVE_TOP];
  int n_top = 0;
  for (int t = 0; t < j->n; t++) {
    const double e = j->erep[t];
    if (e < 0) {
      continue;
    }
    const double net =
        equity_to_int(move_get_score(move_list_get_move(j->list, j->idx[t]))) - e;
    // 2026-12-17 (user: "maybe it should rank the top 10 on the bot score - expected hastybot
    // score instead of win %"): net again (the model win% stays the 7th column)
    const double key = net;
    int at = n_top;
    while (at > 0 && top_key[at - 1] < key) {
      at--;
    }
    if (at >= SHIFT_LIVE_TOP) {
      continue;
    }
    if (n_top < SHIFT_LIVE_TOP) {
      n_top++;
    }
    for (int s = n_top - 1; s > at; s--) {
      top[s] = top[s - 1];
      top_net[s] = top_net[s - 1];
      top_key[s] = top_key[s - 1];
    }
    top[at] = t;
    top_net[at] = net;
    top_key[at] = key;
  }
  for (int r = 0; r < n_top; r++) {
    const int t = top[r];
    const Move *m = move_list_get_move(j->list, j->idx[t]);
    string_builder_add_string(sb, "top\t");
    string_builder_add_move(sb, game_get_board(shift_live_game), m,
                            game_get_ld(shift_live_game), false);
    string_builder_add_formatted_string(
        sb, "\t%d\t%.2f\t%.4f\t%.2f\t%.2f\n", equity_to_int(move_get_score(m)),
        j->erep[t], j->pbingo[t], top_net[r],
        j->plain ? 100.0 * j->plain[j->idx[t]] : -1.0);
  }
  // 2026-12-17 (user: "do the highest score - expected hastybot reply"): the board's solid move
  // during the census = the finished move with the highest score - expected HastyBot reply, as
  // "lead\ttext\tscore\te_reply\tp_reply_bingo\tnet\tplain_win" (the top list above stays on
  // the model win%). Display only.
  {
    int lt = -1;
    double lnet = 0.0;
    for (int t = 0; t < j->n; t++) {
      if (j->erep[t] < 0) {
        continue;
      }
      const double net =
          equity_to_int(move_get_score(move_list_get_move(j->list, j->idx[t]))) - j->erep[t];
      if (lt < 0 || net > lnet) {
        lt = t;
        lnet = net;
      }
    }
    if (lt >= 0) {
      const Move *m = move_list_get_move(j->list, j->idx[lt]);
      string_builder_add_string(sb, "lead\t");
      string_builder_add_move(sb, game_get_board(shift_live_game), m,
                              game_get_ld(shift_live_game), false);
      string_builder_add_formatted_string(
          sb, "\t%d\t%.2f\t%.4f\t%.2f\t%.2f\t", equity_to_int(move_get_score(m)),
          j->erep[lt], j->pbingo[lt], lnet,
          j->plain ? 100.0 * j->plain[j->idx[lt]] : -1.0);
      // 2026-12-17 (user: "the red heatmaps aren't showing up with the candidate move on the
      // board"): the lead's HastyBot-reply map "sq:pts,..." (empty until its copy is done)
      const int i = j->idx[lt];
      if (i < shift_maps_n && shift_maps_have[i]) {
        const float *mp = shift_maps + (size_t)i * HEAT_SQUARES;
        bool first = true;
        for (int sq = 0; sq < HEAT_SQUARES; sq++) {
          if (mp[sq] >= 0.1f) {
            string_builder_add_formatted_string(sb, first ? "%d:%.1f" : ",%d:%.1f", sq,
                                                (double)mp[sq]);
            first = false;
          }
        }
      }
      string_builder_add_char(sb, '\n');
    }
  }
  char tmp[1024];
  snprintf(tmp, sizeof(tmp), "%s.tmp", heat_pick_progress_path);
  FILE *f = fopen(tmp, "w");
  if (f != NULL) {
    fputs(string_builder_peek(sb), f);
    fclose(f);
    rename(tmp, heat_pick_progress_path);
  }
  if (force) {
    progress_keep(".root_last", string_builder_peek(sb));
  }
  string_builder_destroy(sb);
  atomic_store(&ply3_live_writing, 0);
}

// 2026-12-17 (user: "it should have its own timeline step and also animate its own heatmap
// with tiles in another color, also the heatmap should be green gradient"): while the setup
// screen (MAGPIE_HEAT_PICK_K_SETUP, the mover's own next-turn census) runs, the progress file
// holds "setup\tsecs\tdone\ttotal\tseq", the last moves screened, newest first, as
// "move\ttext\tscore\te_own_next", and "map\ttext\tscore\te_own_next\tsq:pts,..." = the move
// the writing thread just screened with its own-next-move points map (squares row*15+col with
// >= 0.1 expected points of the mover's best next move). Same file, throttle and lock as the
// census and race snapshots. Display only.
static bool setup_live_on = false;
// 2026-12-17 (user: setup "only places like 10 moves on the board ... shouldn't it go through
// the movegen like the previous heatmap"): the census's expected HastyBot reply by ply3_root
// index, so each snapshot can name the best setup move so far ("lead" line, ranked like the
// setup screen: score + own next - reply) with its green map. Display only.
static const double *setup_opp_e = NULL;
// 2026-12-17 (user: the setup top 10 "should show similar numbers to the top 10 heatmap
// candidates"): each move's plain model win% by ply3_root index (rep_plain), for the stop lines
static const double *setup_plain = NULL;

static void setup_progress(const ShiftJobs *j, int force, int t_own,
                           const double *own) {
  const double secs = ply3_live_secs();
  const int64_t ns = (int64_t)(secs * 1e9);
  if (!force && ns - atomic_load(&ply3_live_last_ns) < 500000000) {
    return;
  }
  int expect = 0;
  if (!atomic_compare_exchange_strong(&ply3_live_writing, &expect, 1)) {
    if (!force) {
      return;
    }
    while (!atomic_compare_exchange_strong(&ply3_live_writing, &expect, 1)) {
      expect = 0;
    }
  }
  atomic_store(&ply3_live_last_ns, ns);
  StringBuilder *sb = string_builder_create();
  string_builder_add_formatted_string(sb, "setup\t%.2f\t%d\t%d\t%d\n", secs,
                                      atomic_load(&shift_live_done), j->n,
                                      shift_live_seq);
  const int pos = atomic_load(&shift_live_pos);
  for (int r = 0; r < SHIFT_LIVE_RING && r < pos; r++) {
    const int t = atomic_load(&shift_live_ring[(pos - 1 - r) % SHIFT_LIVE_RING]);
    if (t < 0 || t >= j->n) {
      continue;
    }
    const Move *m = move_list_get_move(j->list, j->idx[t]);
    string_builder_add_string(sb, "move\t");
    string_builder_add_move(sb, game_get_board(shift_live_game), m,
                            game_get_ld(shift_live_game), false);
    string_builder_add_formatted_string(sb, "\t%d\t%.2f\n",
                                        equity_to_int(move_get_score(m)), j->erep[t]);
  }
  if (t_own >= 0 && t_own < j->n && own != NULL) {
    const Move *m = move_list_get_move(j->list, j->idx[t_own]);
    string_builder_add_string(sb, "map\t");
    string_builder_add_move(sb, game_get_board(shift_live_game), m,
                            game_get_ld(shift_live_game), false);
    string_builder_add_formatted_string(sb, "\t%d\t%.2f\t",
                                        equity_to_int(move_get_score(m)), j->erep[t_own]);
    bool first = true;
    for (int sq = 0; sq < HEAT_SQUARES; sq++) {
      if (own[sq] >= 0.1) {
        string_builder_add_formatted_string(sb, first ? "%d:%.1f" : ",%d:%.1f", sq,
                                            own[sq]);
        first = false;
      }
    }
    string_builder_add_char(sb, '\n');
  }
  // "lead\ttext\tscore\te_own_next\te_reply\tnet\tsq:pts,..." = the finished setup move with the
  // highest score + own next - reply so far, and its own map when it has been copied
  // 2026-12-17 (user: rank the top 10 on score - expected reply, "similar for the green heatmap
  // candidates"): the 10 best by score + own next - reply, best first, as
  // "stop\ttext\tscore\te_own_next\te_reply\tnet" after the lead line
  enum { SETUP_LIVE_TOP = 10 };
  int stop[SETUP_LIVE_TOP];
  double stop_net[SETUP_LIVE_TOP];
  int n_stop = 0;
  if (setup_opp_e != NULL) {
    for (int t = 0; t < j->n; t++) {
      if (j->erep[t] < 0.0) {
        continue;
      }
      const double net = equity_to_int(move_get_score(move_list_get_move(j->list, j->idx[t]))) +
                         j->erep[t] - setup_opp_e[j->idx[t]];
      int at = n_stop;
      while (at > 0 && stop_net[at - 1] < net) {
        at--;
      }
      if (at >= SETUP_LIVE_TOP) {
        continue;
      }
      if (n_stop < SETUP_LIVE_TOP) {
        n_stop++;
      }
      for (int s = n_stop - 1; s > at; s--) {
        stop[s] = stop[s - 1];
        stop_net[s] = stop_net[s - 1];
      }
      stop[at] = t;
      stop_net[at] = net;
    }
    const int lt = n_stop > 0 ? stop[0] : -1;
    const double lnet = n_stop > 0 ? stop_net[0] : 0.0;
    if (lt >= 0) {
      const int i = j->idx[lt];
      const Move *m = move_list_get_move(j->list, i);
      string_builder_add_string(sb, "lead\t");
      string_builder_add_move(sb, game_get_board(shift_live_game), m,
                              game_get_ld(shift_live_game), false);
      string_builder_add_formatted_string(sb, "\t%d\t%.2f\t%.2f\t%.2f\t",
                                          equity_to_int(move_get_score(m)), j->erep[lt],
                                          setup_opp_e[i], lnet);
      if (i < setup_maps_n && setup_maps_have[i]) {
        const float *mp = setup_maps + (size_t)i * HEAT_SQUARES;
        bool first = true;
        for (int sq = 0; sq < HEAT_SQUARES; sq++) {
          if (mp[sq] >= 0.1f) {
            string_builder_add_formatted_string(sb, first ? "%d:%.1f" : ",%d:%.1f", sq,
                                                (double)mp[sq]);
            first = false;
          }
        }
      }
      string_builder_add_char(sb, '\n');
    }
    for (int r = 0; r < n_stop; r++) {
      const int i = j->idx[stop[r]];
      const Move *m = move_list_get_move(j->list, i);
      string_builder_add_string(sb, "stop\t");
      string_builder_add_move(sb, game_get_board(shift_live_game), m,
                              game_get_ld(shift_live_game), false);
      string_builder_add_formatted_string(sb, "\t%d\t%.2f\t%.2f\t%.2f\t%.2f\n",
                                          equity_to_int(move_get_score(m)), j->erep[stop[r]],
                                          setup_opp_e[i], stop_net[r],
                                          setup_plain ? 100.0 * setup_plain[i] : -1.0);
    }
  }
  char tmp[1024];
  snprintf(tmp, sizeof(tmp), "%s.tmp", heat_pick_progress_path);
  FILE *f = fopen(tmp, "w");
  if (f != NULL) {
    fputs(string_builder_peek(sb), f);
    fclose(f);
    rename(tmp, heat_pick_progress_path);
  }
  if (force) {
    progress_keep(".setup_last", string_builder_peek(sb));
  }
  string_builder_destroy(sb);
  atomic_store(&ply3_live_writing, 0);
}

// 2026-12-14 (user: "go in a specific order around the board starting in the
// top left"): with the progress file on, the census jobs run in board order
// (first square of the play, top-left first, across then down; exchanges
// last), and the whole ordered list is written once to "<progress>.moves" as
// "moves\tseq\tn" then "text\tscore" per job, so the viewer can draw every
// move as the done count passes it. Each census has the turn's seed, so the
// order does not change any value.
static const MoveList *shift_order_list = NULL;

static int shift_order_key(int i) {
  const Move *m = move_list_get_move(shift_order_list, i);
  if (move_get_type(m) != GAME_EVENT_TILE_PLACEMENT_MOVE) {
    return 1000000 + i;
  }
  return (move_get_row_start(m) * BOARD_DIM + move_get_col_start(m)) * 4 +
         move_get_dir(m);
}

static int shift_order_cmp(const void *a, const void *b) {
  const int ka = shift_order_key(*(const int *)a);
  const int kb = shift_order_key(*(const int *)b);
  if (ka != kb) {
    return ka < kb ? -1 : 1;
  }
  return *(const int *)a - *(const int *)b;
}

// 2026-12-17: suffix ".moves" (census) or ".setup_moves" (setup screen, same format)
static void shift_write_moves(const ShiftJobs *j, const char *suffix) {
  StringBuilder *sb = string_builder_create();
  string_builder_add_formatted_string(sb, "moves\t%d\t%d\n", shift_live_seq,
                                      j->n);
  for (int t = 0; t < j->n; t++) {
    const Move *m = move_list_get_move(j->list, j->idx[t]);
    string_builder_add_move(sb, game_get_board(shift_live_game), m,
                            game_get_ld(shift_live_game), false);
    string_builder_add_formatted_string(sb, "\t%d\n",
                                        equity_to_int(move_get_score(m)));
  }
  char path[1024];
  char tmp[1040];
  snprintf(path, sizeof(path), "%s%s", heat_pick_progress_path, suffix);
  snprintf(tmp, sizeof(tmp), "%s.tmp", path);
  FILE *f = fopen(tmp, "w");
  if (f != NULL) {
    fputs(string_builder_peek(sb), f);
    fclose(f);
    rename(tmp, path);
  }
  string_builder_destroy(sb);
}

// <progress>.maps (see shift_maps): "maps\tseq\tnc", then per race candidate with a
// census map "map\ttext\tsq:pts,sq:pts,..." (squares row*15+col with >= 0.1 expected
// points of HastyBot's best reply); text as in the race snapshot.
static void shift_write_maps(const Game *game, const Move *cands, int nc) {
  if (shift_maps_n <= 0 || heat_pick_progress_path == NULL) {
    return;
  }
  StringBuilder *sb = string_builder_create();
  string_builder_add_formatted_string(sb, "maps\t%d\t%d\n", shift_live_seq, nc);
  for (int c = 0; c < nc; c++) {
    if (move_get_type(&cands[c]) == GAME_EVENT_PASS) {
      continue;
    }
    // 2026-12-17: the candidate's ply3_root index once, then its census map ("map", red on
    // the dashboard) and its setup census own-next-move map ("own", green) when each exists
    const int n_look = shift_maps_n > setup_maps_n ? shift_maps_n : setup_maps_n;
    int found = -1;
    for (int i = 0; i < n_look; i++) {
      const bool have = (i < shift_maps_n && shift_maps_have[i]) ||
                        (i < setup_maps_n && setup_maps_have[i]);
      if (have &&
          compare_moves_without_equity(&cands[c], move_list_get_move(ply3_root, i),
                                       true) == -1) {
        found = i;
        break;
      }
    }
    if (found < 0) {
      continue;
    }
    for (int kind = 0; kind < 2; kind++) {
      const bool ok = kind == 0 ? (found < shift_maps_n && shift_maps_have[found])
                                : (found < setup_maps_n && setup_maps_have[found]);
      if (!ok) {
        continue;
      }
      string_builder_add_string(sb, kind == 0 ? "map\t" : "own\t");
      string_builder_add_move(sb, game_get_board(game), &cands[c], game_get_ld(game),
                              false);
      string_builder_add_char(sb, '\t');
      const float *m =
          (kind == 0 ? shift_maps : setup_maps) + (size_t)found * HEAT_SQUARES;
      bool first = true;
      for (int sq = 0; sq < HEAT_SQUARES; sq++) {
        if (m[sq] >= 0.1f) {
          string_builder_add_formatted_string(sb, first ? "%d:%.1f" : ",%d:%.1f", sq,
                                              (double)m[sq]);
          first = false;
        }
      }
      string_builder_add_char(sb, '\n');
    }
  }
  char path[1024];
  char tmp[1040];
  snprintf(path, sizeof(path), "%s.maps", heat_pick_progress_path);
  snprintf(tmp, sizeof(tmp), "%s.tmp", path);
  FILE *f = fopen(tmp, "w");
  if (f != NULL) {
    fputs(string_builder_peek(sb), f);
    fclose(f);
    rename(tmp, path);
  }
  string_builder_destroy(sb);
}

static void shift_jobs_work(void *arg) {
  ShiftJobs *j = arg;
  if (heat_pick_result == NULL) {
    heat_pick_result = malloc_or_die(sizeof(HeatCensusResult));
    HEAT_TL_MEM(heat_pick_result);
  }
  HeatCensusArgs args = j->args;
  for (;;) {
    const int t = atomic_fetch_add(&j->next, 1);
    if (t >= j->n) {
      break;
    }
    args.candidate = move_list_get_move(j->list, j->idx[t]);
    heat_census_run(&args, heat_pick_result, NULL);
    memcpy(j->hist + (size_t)t * HEAT_SCORE_HIST,
           heat_pick_result->reply_score_hist, sizeof(double) * HEAT_SCORE_HIST);
    // pbingo first: shift_progress takes erep[t] >= 0 as "job t done" (erep starts at -1)
    j->pbingo[t] = heat_pick_result->p_reply_bingo;
    j->erep[t] = heat_pick_result->e_reply_score;
    if (shift_maps_n > 0 && j->idx[t] < shift_maps_n) {
      float *dst = shift_maps + (size_t)j->idx[t] * HEAT_SQUARES;
      for (int sq = 0; sq < HEAT_SQUARES; sq++) {
        dst[sq] = (float)heat_pick_result->reply_pts[sq];
      }
      shift_maps_have[j->idx[t]] = 1;
    }
    // 2026-12-17: the setup screen's own-next-move map (setup_maps; the census's shift_maps_n
    // is 0 while it runs, so the opponent maps are not overwritten)
    if (setup_maps_n > 0 && j->args.kind == HEAT_KIND_SELF && j->idx[t] < setup_maps_n) {
      float *dst = setup_maps + (size_t)j->idx[t] * HEAT_SQUARES;
      for (int sq = 0; sq < HEAT_SQUARES; sq++) {
        dst[sq] = (float)heat_pick_result->reply_pts[sq];
      }
      setup_maps_have[j->idx[t]] = 1;
    }
    if (shift_live_on) {
      atomic_fetch_add(&shift_live_done, 1);
      const int p = atomic_fetch_add(&shift_live_pos, 1);
      atomic_store(&shift_live_ring[p % SHIFT_LIVE_RING], t);
      shift_progress(j, 0);
    } else if (setup_live_on) {
      // 2026-12-17: the setup screen's snapshot (setup_progress), with this thread's map
      atomic_fetch_add(&shift_live_done, 1);
      const int p = atomic_fetch_add(&shift_live_pos, 1);
      atomic_store(&shift_live_ring[p % SHIFT_LIVE_RING], t);
      setup_progress(j, 0, t, heat_pick_result->reply_pts);
    }
  }
}

// Index of the top static-equity move of ply3_root other than a pass, or -1.
// MAGPIE_HEAT_PICK_K_EQUITY / _K_PLAIN: after ply3_take_top, add the top
// heat_pick_k_equity moves of ply3_root by static equity and the top
// heat_pick_k_plain by plain model win% that are not candidates yet. shifted:
// each move's shifted value before ply3_take_top consumed ply3_p (a move is
// already a candidate when it had one and ply3_p is now -1); plain: each
// move's plain model win%. Returns the new candidate count.
static int shift_add_union(int n_root, int nc, bool exch_allowed,
                           double *cand_val, const double *plain,
                           const double *shifted) {
  if (heat_pick_k_equity <= 0 && heat_pick_k_plain <= 0 && heat_pick_k_score <= 0) {
    return nc;
  }
  const size_t n = (size_t)(n_root > 0 ? n_root : 1);
  bool *taken = calloc_or_die(n, sizeof(bool));
  bool *ranked = calloc_or_die(n, sizeof(bool));
  for (int i = 0; i < n_root; i++) {
    taken[i] = shifted[i] >= 0.0 && ply3_p[i] < 0.0;
  }
  // list 0: static equity, 1: plain model win%, 2 (K_SCORE): score, tile plays only
  for (int list = 0; list < 3; list++) {
    const int want = list == 0   ? heat_pick_k_equity
                     : list == 1 ? heat_pick_k_plain
                                 : heat_pick_k_score;
    for (int i = 0; i < n_root; i++) {
      ranked[i] = false;
    }
    for (int r = 0; r < want && nc < PLY3_MAX_K; r++) {
      int best = -1;
      for (int i = 0; i < n_root; i++) {
        const Move *m = move_list_get_move(ply3_root, i);
        const int type = move_get_type(m);
        if (ranked[i] || type == GAME_EVENT_PASS ||
            (!exch_allowed && type == GAME_EVENT_EXCHANGE) ||
            (list == 1 && plain[i] < 0.0) ||
            (list == 2 && type != GAME_EVENT_TILE_PLACEMENT_MOVE)) {
          continue;
        }
        const Move *bm = best >= 0 ? move_list_get_move(ply3_root, best) : NULL;
        if (best < 0 ||
            (list == 0   ? move_get_equity(m) > move_get_equity(bm)
             : list == 1 ? plain[i] > plain[best]
                         : move_get_score(m) > move_get_score(bm))) {
          best = i;
        }
      }
      if (best < 0) {
        break;
      }
      ranked[best] = true;
      if (taken[best]) {
        continue;
      }
      taken[best] = true;
      cand_val[nc] = shifted[best] >= 0.0 ? shifted[best]
                     : plain[best] >= 0.0 ? plain[best]
                                          : 0.5;
      move_copy(&ply3_cands[nc++], move_list_get_move(ply3_root, best));
      atomic_fetch_add(&heat_pick_union_added, 1);
    }
  }
  free(ranked);
  free(taken);
  return nc;
}

static bool shift_same_move(const Move *a, const Move *b) {
  if (move_get_type(a) != move_get_type(b) ||
      move_get_tiles_length(a) != move_get_tiles_length(b)) {
    return false;
  }
  if (move_get_type(a) == GAME_EVENT_TILE_PLACEMENT_MOVE &&
      (move_get_row_start(a) != move_get_row_start(b) ||
       move_get_col_start(a) != move_get_col_start(b) ||
       move_get_dir(a) != move_get_dir(b))) {
    return false;
  }
  for (int t = 0; t < move_get_tiles_length(a); t++) {
    if (move_get_tile(a, t) != move_get_tile(b, t)) {
      return false;
    }
  }
  return true;
}

// MAGPIE_HEAT_PICK_K_SETUP: after the union, the best heat_pick_k_setup
// screened moves by shift_setup_val that are not candidates yet join the race
// (cand_val = their shifted value). Returns the new candidate count.
static int shift_add_setup(const Game *game, int n_root, int nc,
                           double *cand_val, const double *shifted) {
  if (heat_pick_k_setup <= 0 || shift_setup_val == NULL) {
    return nc;
  }
  const size_t nr = (size_t)(n_root > 0 ? n_root : 1);
  bool *used = calloc_or_die(nr, sizeof(bool));
  for (int added = 0; added < heat_pick_k_setup && nc < PLY3_MAX_K;) {
    int best = -1;
    for (int i = 0; i < n_root; i++) {
      if (!used[i] && shift_setup_val[i] > -1e17 &&
          (best < 0 || shift_setup_val[i] > shift_setup_val[best])) {
        best = i;
      }
    }
    if (best < 0) {
      break;
    }
    used[best] = true;
    const Move *m = move_list_get_move(ply3_root, best);
    bool in = false;
    for (int c = 0; c < nc && !in; c++) {
      in = shift_same_move(&ply3_cands[c], m);
    }
    if (in) {
      continue;
    }
    cand_val[nc] = shifted[best] >= 0.0 ? shifted[best] : 0.5;
    move_copy(&ply3_cands[nc++], m);
    added++;
    atomic_fetch_add(&heat_pick_setup_added, 1);
    if (heat_pick_rep) {
      string_builder_add_string(heat_pick_rep, "setup\tadded\t");
      heat_pick_rep_move(game, m);
      string_builder_add_formatted_string(heat_pick_rep, "\tnet2 %.2f\n",
                                          shift_setup_val[best]);
    }
  }
  free(used);
  return nc;
}

static int shift_top_equity(void) {
  const int n_root = move_list_get_count(ply3_root);
  int top_equity = -1;
  for (int i = 0; i < n_root; i++) {
    const Move *m = move_list_get_move(ply3_root, i);
    if (move_get_type(m) != GAME_EVENT_PASS &&
        (top_equity < 0 ||
         move_get_equity(m) >
             move_get_equity(move_list_get_move(ply3_root, top_equity)))) {
      top_equity = i;
    }
  }
  return top_equity;
}

// Calibration: log the typical reply score at this bag for the top
// static-equity move, on HastyBot's boards; the turn is left to HastyBot.
static void shift_calibrate(Game *game, const Move *opponent_last_move,
                            int unseen) {
  shift_ensure_buffers();
  const int bag_key = bag_get_letters(game_get_bag(game)) + RACK_SIZE;
  ply3_generate(game, ply3_root, false);
  const int top_equity = shift_top_equity();
  if (top_equity < 0) {
    return;
  }
  HeatKeptSampler *kept_sampler = NULL;
  HeatKeptSampler *thrown_sampler = NULL;
  heat_pick_samplers(game, opponent_last_move, unseen, &kept_sampler,
                     &thrown_sampler);
  HeatCensusArgs args = shift_census_args(game, kept_sampler, thrown_sampler);
  args.candidate = move_list_get_move(ply3_root, top_equity);
  heat_census_run(&args, heat_pick_result, NULL);
  cpthread_mutex_lock(&heat_pick_mutex);
  fprintf(heat_pick_etyp_log, "%d,%.4f\n", bag_key,
          heat_pick_result->e_reply_score);
  cpthread_mutex_unlock(&heat_pick_mutex);
  heat_kept_sampler_destroy(kept_sampler);
  heat_kept_sampler_destroy(thrown_sampler);
}

// The mover's moves ranked by shifted win%: every move is scored by the
// mover's bag model; the census runs on all of them (or, with
// MAGPIE_HEAT_PICK_SCREEN=N > 0, on the model's top N), and each gets
//   sum over s of P(best reply scores s) * model win%(leave, lead - s + E_typ).
// The top k (at most PLY3_MAX_K) go to ply3_cands, their values to cand_val,
// best first. Returns how many, or -1 when the mover's bag has no model.
// top_eq_out: the top static equity of the position (for the change count).
static int shift_rank(Game *game, const Move *opponent_last_move, int unseen,
                      int k, bool exch_allowed, double *cand_val,
                      Equity *top_eq_out) {
  shift_ensure_buffers();
  // Loads the shared census data and hands over the bag models
  // (heat_pick_vmh_by_bag), which ply3_score reads.
  heat_pick_get_shared(game);
  const int mover = game_get_player_on_turn_index(game);
  const int bag_key = bag_get_letters(game_get_bag(game)) + RACK_SIZE;
  ply3_generate(game, ply3_root, false);
  const int n_root = move_list_get_count(ply3_root);
  const int top_equity = shift_top_equity();
  *top_eq_out = top_equity >= 0
                    ? move_get_equity(move_list_get_move(ply3_root, top_equity))
                    : 0;
  // Every move scored by the mover's bag model (this also readies ply3_cache
  // for the mover's position).
  if (!ply3_score(game, ply3_root)) {
    atomic_fetch_add(&heat_pick_ply3_nomodel, 1);
    return -1;
  }
  // MAGPIE_HEAT_PICK_K_PLAIN / _K_EQUITY: each move's plain model win% (and,
  // below, its shifted value) for shift_add_union.
  static _Thread_local double *un_plain = NULL;
  static _Thread_local double *un_shifted = NULL;
  static _Thread_local int un_cap = 0;
  const bool union_on = heat_pick_k_equity > 0 || heat_pick_k_plain > 0 || heat_pick_k_score > 0;
  if (union_on) {
    if (n_root > un_cap) {
      un_cap = n_root + 1024;
      un_plain = realloc_or_die(un_plain, sizeof(double) * (size_t)un_cap);
      un_shifted = realloc_or_die(un_shifted, sizeof(double) * (size_t)un_cap);
      HEAT_TL_MEM(un_plain);
      HEAT_TL_MEM(un_shifted);
    }
    for (int i = 0; i < n_root; i++) {
      un_plain[i] = ply3_p[i];
    }
  }
  // Report only: each move's plain model win%, census reply score and bingo
  // share, kept before the screen and the shifted values overwrite ply3_p.
  static _Thread_local double *rep_plain = NULL;
  static _Thread_local double *rep_erep = NULL;
  static _Thread_local double *rep_pbingo = NULL;
  static _Thread_local int rep_cap = 0;
  if (heat_pick_rep) {
    if (n_root > rep_cap) {
      rep_cap = n_root + 1024;
      rep_plain = realloc_or_die(rep_plain, sizeof(double) * (size_t)rep_cap);
      rep_erep = realloc_or_die(rep_erep, sizeof(double) * (size_t)rep_cap);
      rep_pbingo = realloc_or_die(rep_pbingo, sizeof(double) * (size_t)rep_cap);
      HEAT_TL_MEM(rep_plain);
      HEAT_TL_MEM(rep_erep);
      HEAT_TL_MEM(rep_pbingo);
    }
    for (int i = 0; i < n_root; i++) {
      rep_plain[i] = ply3_p[i];
      rep_erep[i] = -1.0;
      rep_pbingo[i] = -1.0;
    }
  }
  // The moves the census runs on: every scoreable one, or the model's top N.
  bool *keep = calloc_or_die((size_t)(n_root > 0 ? n_root : 1), sizeof(bool));
  int n_keep = 0;
  if (heat_pick_screen > 0) {
    while (n_keep < heat_pick_screen) {
      const int best = ply3_argmax(n_root);
      if (best < 0) {
        break;
      }
      keep[best] = true;
      ply3_p[best] = -1.0;
      n_keep++;
    }
  } else {
    for (int i = 0; i < n_root; i++) {
      if (ply3_p[i] >= 0.0) {
        keep[i] = true;
        n_keep++;
      }
    }
  }
  const Rack *rack = player_get_rack(game_get_player(game, mover));
  uint8_t rack_idx[RACK_SIZE];
  int rack_len = 0;
  for (int ml = 0; ml < rack_get_dist_size(rack); ml++) {
    for (int c = 0; c < rack_get_letter(rack, (MachineLetter)ml); c++) {
      rack_idx[rack_len++] = (uint8_t)ml;
    }
  }
  const int pre_diff =
      equity_to_int(player_get_score(game_get_player(game, mover))) -
      equity_to_int(player_get_score(game_get_player(game, 1 - mover)));
  int etyp = 0;
  if (bag_key < HEAT_VMH_BAGS && heat_pick_etyp_have[bag_key]) {
    etyp = (int)(heat_pick_etyp[bag_key] + 0.5);
  } else {
    atomic_fetch_add(&heat_pick_shift_noetyp, 1);
  }
  HeatKeptSampler *kept_sampler = NULL;
  HeatKeptSampler *thrown_sampler = NULL;
  heat_pick_samplers(game, opponent_last_move, unseen, &kept_sampler,
                     &thrown_sampler);
  if (kept_sampler || thrown_sampler) {
    atomic_fetch_add(&heat_pick_skewed, 1);
  }
  // The censuses of the kept moves with a leave (no pass), on the pool.
  int *idx = malloc_or_die(sizeof(int) * (size_t)(n_root > 0 ? n_root : 1));
  int n_jobs = 0;
  for (int i = 0; i < n_root; i++) {
    uint8_t leave_idx[RACK_SIZE];
    int leave_len = 0;
    if (keep[i] && shift_move_leave(rack_idx, rack_len,
                                    move_list_get_move(ply3_root, i),
                                    leave_idx, &leave_len) >= 0) {
      idx[n_jobs++] = i;
    }
  }
  const size_t nj = (size_t)(n_jobs > 0 ? n_jobs : 1);
  ShiftJobs jobs = {
      .args = shift_census_args(game, kept_sampler, thrown_sampler),
      .list = ply3_root,
      .idx = idx,
      .n = n_jobs,
      .hist = malloc_or_die(sizeof(double) * nj * HEAT_SCORE_HIST),
      .erep = malloc_or_die(sizeof(double) * nj),
      .pbingo = malloc_or_die(sizeof(double) * nj),
      .plain = heat_pick_rep ? rep_plain : NULL};
  atomic_init(&jobs.next, 0);
  for (int t = 0; t < n_jobs; t++) {
    jobs.erep[t] = -1.0; // not scored yet (shift_progress's top list)
  }
  shift_live_on = heat_pick_progress_path != NULL && heat_pick_rep != NULL;
  if (shift_live_on) {
    shift_live_game = game;
    shift_order_list = ply3_root;
    qsort(idx, (size_t)n_jobs, sizeof(int), shift_order_cmp);
    shift_live_seq++;
    shift_write_moves(&jobs, ".moves");
    atomic_store(&shift_live_done, 0);
    atomic_store(&shift_live_pos, 0);
    atomic_store(&ply3_live_last_ns, 0);
    atomic_store(&ply3_live_writing, 0);
    shift_progress(&jobs, 1);
  }
  shift_maps_n = 0;
  if (shift_live_on && n_root > 0) {
    if ((size_t)n_root > shift_maps_cap) {
      shift_maps_cap = (size_t)n_root + 1024;
      shift_maps = realloc_or_die(shift_maps, sizeof(float) * shift_maps_cap * HEAT_SQUARES);
      shift_maps_have = realloc_or_die(shift_maps_have, shift_maps_cap);
    }
    memset(shift_maps_have, 0, (size_t)n_root);
    shift_maps_n = n_root;
  }
  pool_run(shift_jobs_work, &jobs);
  if (shift_live_on) {
    shift_progress(&jobs, 1);
    shift_live_on = false;
  }
  // MAGPIE_HEAT_PICK_CENSUS_REPLYBAG: one model context per tile count drawn (0 =
  // exchange / pass: the bag is unchanged), on this position's rack and unseen tiles
  static _Thread_local VmhTurnCache *rb_cache[RACK_SIZE + 1];
  bool rb_ok[RACK_SIZE + 1] = {false};
  int rb_key[RACK_SIZE + 1] = {0};
  const bool rb_empty_board =
      heat_pick_census_replybag && board_get_tiles_played(game_get_board(game)) == 0;
  if (heat_pick_census_replybag) {
    const int bl = bag_get_letters(game_get_bag(game));
    for (int p = 0; p <= RACK_SIZE; p++) {
      const int k = (bl > p ? bl - p : 0) + RACK_SIZE;
      rb_key[p] = k;
      const VModelHier *mk = k < HEAT_VMH_BAGS ? heat_pick_vmh_by_bag[k] : NULL;
      if (mk && heat_pick_etyp_reply_have[k]) {
        if (rb_cache[p] == NULL) {
          rb_cache[p] = vmh_turn_cache_create();
          HEAT_TL_VC(rb_cache[p]);
        }
        heat_vc_begin(rb_cache[p], game, mk);
        rb_ok[p] = true;
      }
    }
  }
  // ply3_p now holds the shifted value of each censused move, -1 for the rest.
  for (int i = 0; i < n_root; i++) {
    ply3_p[i] = -1.0;
  }
  for (int t = 0; t < n_jobs; t++) {
    const int i = idx[t];
    const Move *m = move_list_get_move(ply3_root, i);
    uint8_t leave_idx[RACK_SIZE];
    int leave_len = 0;
    const int kind =
        shift_move_leave(rack_idx, rack_len, m, leave_idx, &leave_len);
    int diff = pre_diff;
    if (kind == 2) {
      diff += equity_to_int(move_get_score(m));
    }
    if (heat_pick_rep) {
      rep_erep[i] = jobs.erep[t];
      rep_pbingo[i] = jobs.pbingo[t];
    }
    const double *hist = jobs.hist + (size_t)t * HEAT_SCORE_HIST;
    if (heat_pick_census_replybag) {
      if (kind != 2 && rb_empty_board) {
        // the board stays empty: no spot to expose -> T1's own value
        ply3_p[i] = vmh_turn_predict(ply3_cache, leave_idx, leave_len, kind, diff);
        atomic_fetch_add_explicit(&heat_pick_replybag_moves, 1, memory_order_relaxed);
        continue;
      }
      const int drawn = kind == 2 ? rack_len - leave_len : 0;
      if (drawn >= 0 && drawn <= RACK_SIZE && rb_ok[drawn]) {
        const int typ = (int)(heat_pick_etyp_reply[rb_key[drawn]] + 0.5);
        double rv = 0;
        for (int bin = 0; bin < HEAT_SCORE_HIST; bin++) {
          const double share = hist[bin];
          if (share > 0) {
            rv += share * vmh_turn_predict(rb_cache[drawn], leave_idx, leave_len, kind,
                                           diff - bin + typ);
          }
        }
        ply3_p[i] = rv;
        atomic_fetch_add_explicit(&heat_pick_replybag_moves, 1, memory_order_relaxed);
        continue;
      }
      atomic_fetch_add_explicit(&heat_pick_replybag_fallback, 1, memory_order_relaxed);
    }
    double value = 0;
    for (int bin = 0; bin < HEAT_SCORE_HIST; bin++) {
      const double share = hist[bin];
      if (share > 0) {
        value += share * vmh_turn_predict(ply3_vc, leave_idx, leave_len,
                                          kind, diff - bin + etyp);
      }
    }
    ply3_p[i] = value;
  }
  if (heat_pick_census_replybag && heat_pick_rep) {
    // which model / typical each tile count drawn used ("-" = old formula)
    string_builder_add_string(heat_pick_rep, "replybag\tdrawn:bag:typical");
    for (int p = 0; p <= RACK_SIZE; p++) {
      if (rb_ok[p]) {
        string_builder_add_formatted_string(heat_pick_rep, "\t%d:%d:%.1f", p, rb_key[p],
                                            heat_pick_etyp_reply[rb_key[p]]);
      } else {
        string_builder_add_formatted_string(heat_pick_rep, "\t%d:%d:-", p, rb_key[p]);
      }
    }
    string_builder_add_string(heat_pick_rep, rb_empty_board ? "\tempty board: exch/pass = T1\n"
                                                            : "\n");
  }
  // MAGPIE_HEAT_PICK_CENSUS_DUMP (see the setting): every censused move's value
  if (heat_pick_census_dump) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s.tmp", heat_pick_census_dump);
    FILE *f = fopen(tmp, "w");
    if (f != NULL) {
      StringBuilder *sb = string_builder_create();
      for (int t = 0; t < n_jobs; t++) {
        const int i = idx[t];
        if (ply3_p[i] < 0) {
          continue;
        }
        const Move *m = move_list_get_move(ply3_root, i);
        string_builder_add_move(sb, game_get_board(game), m, game_get_ld(game), false);
        string_builder_add_formatted_string(sb, "\t%d\t%.3f\t%.2f\n",
                                            equity_to_int(move_get_score(m)),
                                            100.0 * ply3_p[i], jobs.erep[t]);
      }
      fputs(string_builder_peek(sb), f);
      string_builder_destroy(sb);
      fclose(f);
      rename(tmp, heat_pick_census_dump);
    }
  }
  // MAGPIE_HEAT_PICK_K_SETUP: the setup screen (see heat_pick_k_setup). Runs
  // here, while the samplers live; shift_add_setup uses shift_setup_val.
  heat_pick_setup_secs = 0.0;
  if (heat_pick_k_setup > 0 && union_on) {
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    if (n_root > shift_setup_cap) {
      shift_setup_cap = n_root + 1024;
      shift_setup_val = realloc_or_die(shift_setup_val,
                                       sizeof(double) * (size_t)shift_setup_cap);
    }
    const size_t nr = (size_t)(n_root > 0 ? n_root : 1);
    double *opp_e = malloc_or_die(sizeof(double) * nr);
    bool *screened = calloc_or_die(nr, sizeof(bool));
    for (int i = 0; i < n_root; i++) {
      shift_setup_val[i] = -1e18;
      opp_e[i] = -1.0;
    }
    for (int t = 0; t < n_jobs; t++) {
      opp_e[idx[t]] = jobs.erep[t];
    }
    // heat_pick_setup_screen <= 0: every censused tile play (like the census)
    const int screen_n =
        heat_pick_setup_screen > 0 ? heat_pick_setup_screen : n_root;
    int *sidx = malloc_or_die(sizeof(int) * (size_t)(screen_n > 0 ? screen_n : 1));
    int ns = 0;
    while (ns < screen_n) {
      int best = -1;
      for (int i = 0; i < n_root; i++) {
        if (screened[i] || ply3_p[i] < 0.0 || opp_e[i] < 0.0 ||
            move_get_type(move_list_get_move(ply3_root, i)) !=
                GAME_EVENT_TILE_PLACEMENT_MOVE) {
          continue;
        }
        if (best < 0 || ply3_p[i] > ply3_p[best]) {
          best = i;
        }
      }
      if (best < 0) {
        break;
      }
      screened[best] = true;
      sidx[ns++] = best;
    }
    // 2026-12-17 (user: "the setup animated moves seem to be going in random order"): with
    // the progress file on, screen in board order like the census (shift_order_cmp); values
    // are stored per move (shift_setup_val[i]) and each census has the turn's seed, so the
    // order changes nothing but the animation and the report line order.
    if (heat_pick_progress_path != NULL && ns > 1) {
      shift_order_list = ply3_root;
      qsort(sidx, (size_t)ns, sizeof(int), shift_order_cmp);
    }
    const size_t nsj = (size_t)(ns > 0 ? ns : 1);
    ShiftJobs sj = {
        .args = shift_census_args(game, kept_sampler, thrown_sampler),
        .list = ply3_root,
        .idx = sidx,
        .n = ns,
        .hist = malloc_or_die(sizeof(double) * nsj * HEAT_SCORE_HIST),
        .erep = malloc_or_die(sizeof(double) * nsj),
        .pbingo = malloc_or_die(sizeof(double) * nsj),
        .plain = NULL};
    sj.args.kind = HEAT_KIND_SELF;
    atomic_init(&sj.next, 0);
    // not the census's maps (shift_maps stays the opponent census's); 2026-12-17: its own
    // progress snapshots instead (setup_progress), for the dashboard's setup step
    for (int t = 0; t < ns; t++) {
      sj.erep[t] = -1.0;
    }
    const int maps_n = shift_maps_n;
    const bool live_on = shift_live_on;
    shift_maps_n = 0;
    shift_live_on = false;
    setup_live_on = heat_pick_progress_path != NULL && heat_pick_rep != NULL;
    if (setup_live_on) {
      shift_live_game = game;
      atomic_store(&shift_live_done, 0);
      atomic_store(&shift_live_pos, 0);
      atomic_store(&ply3_live_last_ns, 0);
      atomic_store(&ply3_live_writing, 0);
      // 2026-12-17: the whole board-ordered setup list for the viewer's sweep (like .moves),
      // and the reply values for the "lead" line
      setup_opp_e = opp_e;
      setup_plain = heat_pick_rep ? rep_plain : NULL;
      shift_write_moves(&sj, ".setup_moves");
      setup_progress(&sj, 1, -1, NULL);
      // 2026-12-17: keep every screened move's own map for the race candidates' .maps
      if (n_root > 0) {
        if ((size_t)n_root > setup_maps_cap) {
          setup_maps_cap = (size_t)n_root + 1024;
          setup_maps = realloc_or_die(setup_maps,
                                      sizeof(float) * setup_maps_cap * HEAT_SQUARES);
          setup_maps_have = realloc_or_die(setup_maps_have, setup_maps_cap);
        }
        memset(setup_maps_have, 0, (size_t)n_root);
        setup_maps_n = n_root;
      }
    }
    pool_run(shift_jobs_work, &sj);
    if (setup_live_on) {
      setup_progress(&sj, 1, -1, NULL);
      setup_live_on = false;
      setup_opp_e = NULL;
      setup_plain = NULL;
    }
    shift_maps_n = maps_n;
    shift_live_on = live_on;
    if (heat_pick_rep) {
      string_builder_add_string(
          heat_pick_rep, "setup\tscreen\tmove\tscore\te_own_next\te_reply\tnet2\n");
    }
    for (int t = 0; t < ns; t++) {
      const int i = sidx[t];
      const Move *m = move_list_get_move(ply3_root, i);
      shift_setup_val[i] =
          equity_to_int(move_get_score(m)) + sj.erep[t] - opp_e[i];
      if (heat_pick_rep) {
        string_builder_add_string(heat_pick_rep, "setup\tscreen\t");
        heat_pick_rep_move(game, m);
        string_builder_add_formatted_string(
            heat_pick_rep, "\t%d\t%.2f\t%.2f\t%.2f\n",
            equity_to_int(move_get_score(m)), sj.erep[t], opp_e[i],
            shift_setup_val[i]);
      }
    }
    free(sj.hist);
    free(sj.erep);
    free(sj.pbingo);
    free(sidx);
    free(screened);
    free(opp_e);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    heat_pick_setup_secs = (double)(ts1.tv_sec - ts0.tv_sec) +
                           (double)(ts1.tv_nsec - ts0.tv_nsec) / 1e9;
  }
  free(idx);
  free(jobs.hist);
  free(jobs.erep);
  free(jobs.pbingo);
  free(keep);
  heat_kept_sampler_destroy(kept_sampler);
  heat_kept_sampler_destroy(thrown_sampler);
  atomic_fetch_add(&heat_pick_shift_censused, (uint64_t)n_keep);
  if (heat_pick_rep) {
    // Every censused move, best shifted win% first. plain_rank = 1 + the
    // moves with a higher plain model win% (all scored moves count).
    double *sv = malloc_or_die(sizeof(double) * (size_t)(n_root > 0 ? n_root : 1));
    for (int i = 0; i < n_root; i++) {
      sv[i] = ply3_p[i];
    }
    string_builder_add_formatted_string(
        heat_pick_rep, "shift\trank\tmove\tscore\tplain_rank\tplain_win\t"
                       "shifted_win\te_reply\tp_reply_bingo\tetyp %d\n",
        etyp);
    for (int r = 1;; r++) {
      int best = -1;
      for (int i = 0; i < n_root; i++) {
        if (sv[i] >= 0.0 && (best < 0 || sv[i] > sv[best])) {
          best = i;
        }
      }
      if (best < 0) {
        break;
      }
      int prank = 1;
      for (int i = 0; i < n_root; i++) {
        prank += rep_plain[i] > rep_plain[best];
      }
      const Move *m = move_list_get_move(ply3_root, best);
      string_builder_add_formatted_string(heat_pick_rep, "shift\t%d\t", r);
      heat_pick_rep_move(game, m);
      string_builder_add_formatted_string(
          heat_pick_rep, "\t%d\t%d\t%.2f\t%.2f\t%.1f\t%.1f\n",
          equity_to_int(move_get_score(m)), prank, 100.0 * rep_plain[best],
          100.0 * sv[best], rep_erep[best], 100.0 * rep_pbingo[best]);
      sv[best] = -1.0;
    }
    free(sv);
  }
  shift_union_lo = shift_union_hi = 0;
  if (!union_on) {
    return ply3_take_top(n_root, k, exch_allowed, cand_val);
  }
  for (int i = 0; i < n_root; i++) {
    un_shifted[i] = ply3_p[i];
  }
  const int nc = ply3_take_top(n_root, k, exch_allowed, cand_val);
  int nu = shift_add_union(n_root, nc, exch_allowed, cand_val, un_plain,
                           un_shifted);
  // MAGPIE_HEAT_PICK_K_SETUP: setup candidates after the union lists; they are
  // added entries too, so the decided-won guard (shift_union_lo) covers them
  nu = shift_add_setup(game, n_root, nu, cand_val, un_shifted);
  shift_union_lo = nc;
  shift_union_hi = nu;
  return nu;
}

static const Move *shift_pick(Game *game, const Move *opponent_last_move,
                              int unseen) {
  if (heat_pick_etyp_log) {
    shift_calibrate(game, opponent_last_move, unseen);
    return NULL;
  }
  double cand_val[PLY3_MAX_K];
  Equity top_eq = 0;
  const int nc =
      shift_rank(game, opponent_last_move, unseen, 1, true, cand_val, &top_eq);
  if (nc <= 0) {
    return NULL;
  }
  atomic_fetch_add(&heat_pick_shift_turns, 1);
  atomic_fetch_add(&heat_pick_turns, 1);
  atomic_fetch_add(&heat_pick_candidates, 1);
  if (move_get_equity(&ply3_cands[0]) < top_eq) {
    atomic_fetch_add(&heat_pick_changed, 1);
  }
  return &ply3_cands[0];
}

const Move *heat_pick_move(Game *game, const Move *opponent_last_move) {
  const int mover = game_get_player_on_turn_index(game);
  const Rack *opponent_rack = player_get_rack(game_get_player(game, 1 - mover));
  const int unseen = bag_get_letters(game_get_bag(game)) +
                     rack_get_total_letters(opponent_rack);
  if (unseen <= RACK_SIZE) {
    return NULL;
  }
  if (heat_pick_ply3 || heat_pick_shift) {
    // 2026-12-17: the expected bag from this pick's opponent inference (heat_root_pool_apply)
    atomic_store(&heat_root_pool_used, 0);
    atomic_store(&heat_root_pool_world, 0);
    atomic_store(&heat_root_pool_other, 0);
    heat_root_pool_setup(game, opponent_last_move, unseen);
    const bool pool_on = heat_root_pool_on;
    const Move *r = heat_pick_ply3 ? ply3_pick(game, opponent_last_move, unseen)
                                   : shift_pick(game, opponent_last_move, unseen);
    heat_root_pool_on = false;
    if (pool_on) {
      printf("heatpick\tdraw pool use\troot model turns %d\tbot turns in worlds %d\tother %d\n",
             atomic_load(&heat_root_pool_used), atomic_load(&heat_root_pool_world),
             atomic_load(&heat_root_pool_other));
      fflush(stdout);
    }
    return r;
  }
  if (heat_pick_list == NULL) {
    heat_pick_list = move_list_create(heat_pick_k);
    HEAT_TL_ML(heat_pick_list);
    if (heat_pick_result == NULL) {
      heat_pick_result = malloc_or_die(sizeof(HeatCensusResult));
      HEAT_TL_MEM(heat_pick_result);
    }
  }
  const MoveGenArgs gen_args = {.game = game,
                                .move_list = heat_pick_list,
                                .move_record_type = MOVE_RECORD_ALL,
                                .move_sort_type = MOVE_SORT_EQUITY,
                                .override_kwg = NULL,
                                .eq_margin_movegen = 0,
                                .target_equity = EQUITY_MAX_VALUE,
                                .tiles_played_bv = NULL,
                                .initial_tiles_bv = 0};
  generate_moves(&gen_args);
  move_list_sort_moves(heat_pick_list);
  const int count = move_list_get_count(heat_pick_list);
  const HeatCensusShared *shared = heat_pick_get_shared(game);
  const uint64_t seed = heat_pick_seed(game);
  HeatKeptSampler *sampler = NULL;
  HeatKeptSampler *thrown_sampler = NULL;
  heat_pick_samplers(game, opponent_last_move, unseen, &sampler,
                     &thrown_sampler);
  if (sampler || thrown_sampler) {
    atomic_fetch_add(&heat_pick_skewed, 1);
  }
  int best_idx = -1;
  int first_idx = -1;
  int scored = 0;
  double best_value = 0;
  // vmh mode: each candidate's model value, and whether every candidate got
  // one (else the turn uses the equity values).
  double vmh_value[count > 0 ? count : 1];
  bool vmh_all = heat_pick_vmh;
  for (int move_idx = 0; move_idx < count; move_idx++) {
    const Move *move = move_list_get_move(heat_pick_list, move_idx);
    if (move_get_type(move) == GAME_EVENT_PASS) {
      continue;
    }
    if (first_idx < 0) {
      first_idx = move_idx;
    }
    const HeatCensusArgs args = {.game = game,
                                 .candidate = move,
                                 .kind = HEAT_KIND_OPP,
                                 .number_of_threads = 1,
                                 .shared = shared,
                                 .sample_racks = heat_pick_racks,
                                 .sample_seed = seed,
                                 .summary_only = true,
                                 .opp_kept_sampler = sampler,
                                 .opp_thrown_sampler = thrown_sampler,
                                 .opp_vmh_by_bag =
                                     heat_pick_vmh ? heat_pick_vmh_by_bag : NULL,
                                 .vmh_static = heat_pick_vmh_static,
                                 .vmh_static_ctx = heat_pick_vmh_static_ctx};
    heat_census_run(&args, heat_pick_result, NULL);
    vmh_value[move_idx] = -1.0;
    if (heat_pick_vmh) {
      if (heat_pick_result->vmh_scored) {
        vmh_value[move_idx] = 1.0 - heat_pick_result->e_reply_winp;
      } else {
        vmh_all = false;
      }
    }
    double value;
    if (heat_pick_both) {
      const double opp_score = heat_pick_result->e_reply_score;
      HeatCensusArgs self_args = args;
      self_args.kind = HEAT_KIND_SELF;
      heat_census_run(&self_args, heat_pick_result, NULL);
      value = equity_to_double(move_get_score(move)) -
              heat_pick_lambda * opp_score + heat_pick_result->e_reply_score;
    } else {
      value = equity_to_double(move_get_equity(move)) -
              heat_pick_lambda * heat_pick_result->e_reply_equity;
    }
    scored++;
    if (best_idx < 0 || value > best_value) {
      best_idx = move_idx;
      best_value = value;
    }
  }
  heat_kept_sampler_destroy(sampler);
  heat_kept_sampler_destroy(thrown_sampler);
  if (best_idx < 0) {
    return NULL;
  }
  if (heat_pick_vmh) {
    if (vmh_all) {
      best_idx = -1;
      for (int move_idx = 0; move_idx < count; move_idx++) {
        if (move_get_type(move_list_get_move(heat_pick_list, move_idx)) ==
            GAME_EVENT_PASS) {
          continue;
        }
        if (best_idx < 0 || vmh_value[move_idx] > vmh_value[best_idx]) {
          best_idx = move_idx;
        }
      }
      atomic_fetch_add(&heat_pick_vmh_turns, 1);
    } else {
      atomic_fetch_add(&heat_pick_vmh_fallback, 1);
    }
  }
  atomic_fetch_add(&heat_pick_turns, 1);
  atomic_fetch_add(&heat_pick_candidates, (uint64_t)scored);
  if (best_idx != first_idx) {
    atomic_fetch_add(&heat_pick_changed, 1);
  }
  return move_list_get_move(heat_pick_list, best_idx);
}

const Move *heat_pick_analyze(Game *game, const Move *opponent_last_move,
                              StringBuilder *sb) {
  if (!heat_pick_inited) {
    heat_pick_init();
  }
  if (!heat_pick_ply3 && !heat_pick_shift) {
    string_builder_add_string(
        sb, "heatpick: set MAGPIE_HEAT_PICK_MODE=ply3 or shift\n");
    return NULL;
  }
  if (!autoplay_vmh_load_env()) {
    string_builder_add_string(
        sb, "heatpick: no bag models (MAGPIE_VMODEL_BAGS with .vmh files)\n");
    return NULL;
  }
  // A loaded game may not know the opponent's rack (its tiles sit in the bag),
  // but the bag model is keyed by bag + RACK_SIZE as in a game: deal them a
  // rack from the bag. The picker treats it as unknown (the census and the
  // playouts draw the opponent's racks from the tiles unseen to the mover).
  const int opp = 1 - game_get_player_on_turn_index(game);
  if (rack_get_total_letters(player_get_rack(game_get_player(game, opp))) <
          RACK_SIZE &&
      bag_get_letters(game_get_bag(game)) > 0) {
    draw_to_full_rack(game, opp);
    string_builder_add_string(sb, "heatpick\topponent's rack unknown: dealt "
                                  "from the bag (unseen tiles unchanged)\n");
  }
  // 2026-12-14 check (empty board: T1-T6 + placement vs vbot_server.pick):
  // MAGPIE_HEAT_PICK_RULES_ONLY=1 prints the rules picker's move and stops.
  if (getenv("MAGPIE_HEAT_PICK_RULES_ONLY") != NULL) {
    MoveList *rl = move_list_create(PLY3_MOVE_CAP);
    AutoplayRulesPick info = {.win = -1.0, .pass_win = -1.0};
    const Move *rm = autoplay_vmh_rules_pick(game, rl, &info);
    string_builder_add_string(sb, "rules\t");
    if (rm) {
      string_builder_add_move(sb, game_get_board(game), rm, game_get_ld(game),
                              true);
    } else {
      string_builder_add_string(sb, "none");
    }
    string_builder_add_formatted_string(
        sb, "\twin %.4f\tpass_win %.4f\tturn_model %s\n", info.win,
        info.pass_win, autoplay_vmh_turn_model(game) ? "yes" : "no");
    move_list_destroy(rl);
    return NULL;
  }
  string_builder_add_formatted_string(
      sb,
      "heatpick\tbag key %d\tmode %s\troot %s\tK %d\tsamples %d\tracks %d\t"
      "screen %d\n",
      bag_get_letters(game_get_bag(game)) + RACK_SIZE,
      heat_pick_ply3 ? "ply3" : "shift", heat_pick_root_shift ? "shift" : "plain",
      heat_pick_k, heat_pick_samples, heat_pick_racks, heat_pick_screen);
  heat_pick_rep = sb;
  heat_pick_census_secs = -1.0;
  struct timespec t_start, t_end;
  // 2026-12-15 (timeline, user "bai including endgame solves vs not"): this
  // pick's bag-empty line solves = the process counters' difference
  const uint64_t eg_n0 = atomic_load(&heat_pick_egsolve_ok) +
                         atomic_load(&heat_pick_egsolve_fail);
  const uint64_t eg_ns0 = atomic_load(&heat_pick_egsolve_ns);
  clock_gettime(CLOCK_MONOTONIC, &t_start);
  const Move *pick = heat_pick_move(game, opponent_last_move);
  clock_gettime(CLOCK_MONOTONIC, &t_end);
  heat_pick_rep = NULL;
  string_builder_add_string(sb, "pick\t");
  if (pick) {
    string_builder_add_move(sb, game_get_board(game), pick, game_get_ld(game),
                            true);
  } else {
    string_builder_add_string(sb, "none (no model for this bag, or 7 or fewer "
                                  "tiles unseen)");
  }
  string_builder_add_char(sb, '\n');
  // 2026-12-14 (timeline split, user "ok"): total, census (start to race
  // start; -1 = no race) and race seconds, and the race kind.
  const double total = (double)(t_end.tv_sec - t_start.tv_sec) +
                       (double)(t_end.tv_nsec - t_start.tv_nsec) / 1e9;
  const double census = heat_pick_census_secs;
  // egsolve = solves this pick, egsolve_cpu = their summed thread seconds,
  // threads = race threads (egsolve_cpu / threads ≈ their share of the race)
  const uint64_t eg_n = atomic_load(&heat_pick_egsolve_ok) +
                        atomic_load(&heat_pick_egsolve_fail) - eg_n0;
  const double eg_cpu =
      1e-9 * (double)(atomic_load(&heat_pick_egsolve_ns) - eg_ns0);
  string_builder_add_formatted_string(
      sb, "heatpick\ttimes\ttotal %.3f\tcensus %.3f\trace %.3f\tmode %s\t"
          "setup %.3f\tegsolve %llu\tegsolve_cpu %.3f\tthreads %d\n",
      total, census, census >= 0 ? total - census : 0.0,
      heat_pick_bai ? "bai" : "race", heat_pick_setup_secs,
      (unsigned long long)eg_n, eg_cpu, heat_pick_threads);
  return pick;
}
