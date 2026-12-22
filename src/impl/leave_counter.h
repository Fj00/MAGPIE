#ifndef LEAVE_COUNTER_H
#define LEAVE_COUNTER_H

#include "../ent/game.h"
#include "../ent/move.h"

// Kept-leave counts from self-play (2026-12-05, user: "just run 1B games but
// record both leave types"). With MAGPIE_LEAVE_COUNT_OUT=<csv>, every tile
// placement and exchange played in autoplay adds one to
//   (bag = tiles unseen to the mover: bag + opponent's rack, type, leave)
// where type is play or exch and leave is what the mover keeps (empty for a
// bingo or a 7-tile exchange); passes are not counted. The counts are written
// as "bag,type,leave,count" (leave: blanks as ? first, then A-Z) when the
// process exits. English only.

// Adds the move about to be played on game (before it is played).
void leave_counter_record(const Game *game, const Move *move);

#endif
