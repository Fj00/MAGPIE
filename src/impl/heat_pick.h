#ifndef HEAT_PICK_H
#define HEAT_PICK_H

#include "../ent/game.h"
#include "../ent/move.h"
#include "../util/string_util.h"

// A 2-ply move picker on the pool heat census (2026-12-05, user: "do the
// hastybot paired games"): among the top MAGPIE_HEAT_PICK_K moves by static
// equity (default 10), play the one with the highest
//   equity(move) - MAGPIE_HEAT_PICK_LAMBDA * E[opponent's best reply equity]
// (lambda default 1), the expectation over MAGPIE_HEAT_PICK_RACKS racks drawn
// from the tiles unseen to the mover (default 2000; 0 = every rack, exact),
// the same racks for every candidate. On for player MAGPIE_HEAT_PICK_PLAYER
// (0 or 1) when MAGPIE_HEAT_PICK=1; only while the bag has tiles (more than
// RACK_SIZE unseen), otherwise NULL and the caller plays as usual.

// Whether the picker plays for this player.
bool heat_pick_enabled_for(int player_index);

// The move to play (valid until this thread's next call), or NULL. Uses its
// own per-thread move list of the top K moves. opponent_last_move: the move
// the opponent just made, or NULL; with MAGPIE_HEAT_PICK_PRIOR=<leave counts
// csv> the opponent's racks are skewed to the leave they kept with it
// (heat_prior.h): 7 - tiles played (or exchanged) of them; none after a pass,
// a bingo or a 7-tile exchange.
const Move *heat_pick_move(Game *game, const Move *opponent_last_move);

// The heatpick command (2026-12-11): the picker on one position, for the
// player on turn, with the settings autoplay would read (MAGPIE_HEAT_PICK_MODE
// ply3 or shift, _ROOT, _K, _SAMPLES, _RACKS, _SCREEN, _OPP, _PRIOR, _ETYP;
// the models from MAGPIE_VMODEL_BAGS). Appends a per-candidate report and the
// pick to sb; returns the pick or NULL.
const Move *heat_pick_analyze(Game *game, const Move *opponent_last_move,
                              StringBuilder *sb);

// Registers a thread-local buffer (the ADDRESS of the thread-local pointer)
// to be freed with fn when the calling thread exits. For buffers allocated on
// short-lived threads (bai() starts new ones each call); a no-op cost on
// threads that never exit. Repeated calls with the same slot are ignored.
void heat_tl_track(void **slot, void (*fn)(void *));

#endif
