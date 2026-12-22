#include "heat_prior.h"

#include "../def/letter_distribution_defs.h"
#include "../def/rack_defs.h"
#include "../ent/letter_distribution.h"
#include "../util/io_util.h"
#include "../util/string_util.h"
#include "census.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  HEAT_PRIOR_MAX_BAG = 100,
  HEAT_PRIOR_PLAY = 0,
  HEAT_PRIOR_EXCH = 1,
  HEAT_PRIOR_THROWN = 2,
  HEAT_PRIOR_TYPES = 3,
};

// Pseudo-counts of the play table's distribution added to the exchange
// table's counts.
#define HEAT_PRIOR_EXCH_PSEUDO 1000.0

typedef struct HeatPriorEntry {
  uint32_t rank;
  float count;
} HeatPriorEntry;

typedef struct HeatBagTable {
  HeatPriorEntry *entries;
  uint32_t count;
  uint32_t capacity;
  // Total count of the leaves (or thrown sets) of each size.
  double total_by_size[RACK_SIZE + 1];
} HeatBagTable;

struct HeatLeavePrior {
  const CensusLattice *lattice;
  int ld_size;
  uint8_t dist[MAX_ALPHABET_SIZE];
  HeatBagTable bags[HEAT_PRIOR_TYPES][HEAT_PRIOR_MAX_BAG + 1];
  bool has_exchange_table;
  bool has_thrown_table;
};

struct HeatKeptSampler {
  const HeatLeavePrior *prior;      // NULL for a sampler built from a list
  const CensusLattice *lattice;     // unranks the drawn multiset
  int kept;
  uint32_t *ranks;
  double *cumulative;
  uint32_t count;
  uint32_t capacity;
};

static int compare_prior_entries(const void *a, const void *b) {
  const uint32_t ra = ((const HeatPriorEntry *)a)->rank;
  const uint32_t rb = ((const HeatPriorEntry *)b)->rank;
  return (ra > rb) - (ra < rb);
}

static void heat_prior_add(HeatBagTable *table, uint32_t rank, int size,
                           double count) {
  if (table->count == table->capacity) {
    table->capacity = table->capacity * 2 + 1024;
    table->entries = realloc_or_die(table->entries,
                                    sizeof(HeatPriorEntry) * table->capacity);
  }
  table->entries[table->count++] =
      (HeatPriorEntry){.rank = rank, .count = (float)count};
  table->total_by_size[size] += count;
}

HeatLeavePrior *heat_leave_prior_load(const char *csv_path,
                                      const LetterDistribution *ld,
                                      const CensusLattice *lattice,
                                      ErrorStack *error_stack) {
  const int ld_size = ld_get_size(ld);
  if (ld_size != 27) {
    error_stack_push(error_stack, ERROR_STATUS_HEATMAP_UNSUPPORTED_GAME,
                     string_duplicate("heat leave prior: English only"));
    return NULL;
  }
  FILE *file = fopen(csv_path, "r");
  if (file == NULL) {
    error_stack_push(
        error_stack, ERROR_STATUS_HEATMAP_UNSUPPORTED_GAME,
        get_formatted_string("heat leave prior: cannot open %s", csv_path));
    return NULL;
  }
  HeatLeavePrior *prior = calloc_or_die(1, sizeof(HeatLeavePrior));
  prior->lattice = lattice;
  prior->ld_size = ld_size;
  for (int ml = 0; ml < ld_size; ml++) {
    prior->dist[ml] = (uint8_t)ld_get_dist(ld, (MachineLetter)ml);
  }
  char line[256];
  while (fgets(line, sizeof(line), file)) {
    // Fields: bag, [type,] leave, count.
    char *fields[4];
    int number_of_fields = 0;
    fields[number_of_fields++] = line;
    for (char *ch = line; *ch && number_of_fields < 4; ch++) {
      if (*ch == ',') {
        *ch = '\0';
        fields[number_of_fields++] = ch + 1;
      }
    }
    if (number_of_fields < 3 || line[0] < '0' || line[0] > '9') {
      continue;
    }
    int type = HEAT_PRIOR_PLAY;
    const char *leave = fields[1];
    const char *count_str = fields[2];
    if (number_of_fields == 4) {
      if (strcmp(fields[1], "exch") == 0) {
        type = HEAT_PRIOR_EXCH;
        prior->has_exchange_table = true;
      } else if (strcmp(fields[1], "thrown") == 0) {
        type = HEAT_PRIOR_THROWN;
        prior->has_thrown_table = true;
      } else if (strcmp(fields[1], "play") != 0) {
        continue;
      }
      leave = fields[2];
      count_str = fields[3];
    }
    const int bag = atoi(fields[0]);
    const int length = (int)strlen(leave);
    const int max_length = type == HEAT_PRIOR_THROWN ? RACK_SIZE : RACK_SIZE - 1;
    if (bag < 0 || bag > HEAT_PRIOR_MAX_BAG || length < 1 ||
        length > max_length) {
      continue;
    }
    uint8_t tally[MAX_ALPHABET_SIZE] = {0};
    bool ok = true;
    for (const char *ch = leave; *ch; ch++) {
      if (*ch == '?') {
        tally[BLANK_MACHINE_LETTER]++;
      } else if (*ch >= 'A' && *ch <= 'Z') {
        tally[*ch - 'A' + 1]++;
      } else {
        ok = false;
      }
    }
    const double count = atof(count_str);
    if (!ok || count <= 0) {
      continue;
    }
    heat_prior_add(&prior->bags[type][bag],
                   census_lattice_rank(lattice, tally), length, count);
  }
  fclose(file);
  for (int type = 0; type < HEAT_PRIOR_TYPES; type++) {
    for (int bag = 0; bag <= HEAT_PRIOR_MAX_BAG; bag++) {
      HeatBagTable *table = &prior->bags[type][bag];
      if (table->count == 0) {
        continue;
      }
      qsort(table->entries, table->count, sizeof(HeatPriorEntry),
            compare_prior_entries);
      uint32_t kept = 0;
      for (uint32_t idx = 0; idx < table->count; idx++) {
        if (kept > 0 &&
            table->entries[kept - 1].rank == table->entries[idx].rank) {
          table->entries[kept - 1].count += table->entries[idx].count;
        } else {
          table->entries[kept++] = table->entries[idx];
        }
      }
      table->count = kept;
    }
  }
  return prior;
}

void heat_leave_prior_destroy(HeatLeavePrior *prior) {
  if (prior == NULL) {
    return;
  }
  for (int type = 0; type < HEAT_PRIOR_TYPES; type++) {
    for (int bag = 0; bag <= HEAT_PRIOR_MAX_BAG; bag++) {
      free(prior->bags[type][bag].entries);
    }
  }
  free(prior);
}

// The table of type for bag, or of the nearest bag that has one.
static const HeatBagTable *heat_prior_table(const HeatLeavePrior *prior,
                                            int type, int bag) {
  for (int delta = 0; delta <= HEAT_PRIOR_MAX_BAG; delta++) {
    for (int sign = -1; sign <= 1; sign += 2) {
      const int b = bag + sign * delta;
      if (b >= 0 && b <= HEAT_PRIOR_MAX_BAG &&
          prior->bags[type][b].count > 0) {
        return &prior->bags[type][b];
      }
    }
  }
  return NULL;
}

static double heat_prior_count(const HeatBagTable *table, uint32_t rank) {
  if (table == NULL) {
    return 0.0;
  }
  uint32_t lo = 0;
  uint32_t hi = table->count;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2;
    if (table->entries[mid].rank < rank) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo < table->count && table->entries[lo].rank == rank
             ? (double)table->entries[lo].count
             : 0.0;
}

static double heat_prior_choose(int n, int k) {
  if (k < 0 || k > n) {
    return 0;
  }
  double result = 1;
  for (int idx = 1; idx <= k; idx++) {
    result = result * (double)(n - k + idx) / (double)idx;
  }
  return result;
}

typedef struct HeatSamplerBuild {
  HeatKeptSampler *sampler;
  const HeatBagTable *play_table;
  // NULL unless after an exchange with an exchange table.
  const HeatBagTable *exch_table;
  double play_total;
  const uint8_t *pool;
  uint8_t tally[MAX_ALPHABET_SIZE];
  double total;
} HeatSamplerBuild;

static void heat_sampler_enumerate(HeatSamplerBuild *build, int ml, int left,
                                   double ratio) {
  const HeatLeavePrior *prior = build->sampler->prior;
  if (left == 0) {
    const uint32_t rank = census_lattice_rank(prior->lattice, build->tally);
    double count = heat_prior_count(build->play_table, rank);
    if (build->exch_table != NULL) {
      count = heat_prior_count(build->exch_table, rank) +
              (build->play_total > 0
                   ? HEAT_PRIOR_EXCH_PSEUDO * count / build->play_total
                   : 0.0);
    }
    if (count <= 0) {
      return;
    }
    HeatKeptSampler *sampler = build->sampler;
    if (sampler->count == sampler->capacity) {
      sampler->capacity = sampler->capacity * 2 + 4096;
      sampler->ranks =
          realloc_or_die(sampler->ranks, sizeof(uint32_t) * sampler->capacity);
      sampler->cumulative = realloc_or_die(
          sampler->cumulative, sizeof(double) * sampler->capacity);
    }
    build->total += count * ratio;
    sampler->ranks[sampler->count] = rank;
    sampler->cumulative[sampler->count] = build->total;
    sampler->count++;
    return;
  }
  if (ml == prior->ld_size) {
    return;
  }
  const int available = build->pool[ml];
  for (int count = 0; count <= available && count <= left; count++) {
    build->tally[ml] = (uint8_t)count;
    // ways to draw it from the pool over ways from the full distribution
    const double factor = heat_prior_choose(available, count) /
                          heat_prior_choose(prior->dist[ml], count);
    heat_sampler_enumerate(build, ml + 1, left - count, ratio * factor);
  }
  build->tally[ml] = 0;
}

HeatKeptSampler *heat_kept_sampler_create(const HeatLeavePrior *prior,
                                          const uint8_t *pool, int kept,
                                          int bag, bool after_exchange) {
  if (prior == NULL || kept < 1 || kept >= RACK_SIZE) {
    return NULL;
  }
  const HeatBagTable *play_table = heat_prior_table(prior, HEAT_PRIOR_PLAY, bag);
  if (play_table == NULL) {
    return NULL;
  }
  HeatKeptSampler *sampler = calloc_or_die(1, sizeof(HeatKeptSampler));
  sampler->prior = prior;
  sampler->lattice = prior->lattice;
  sampler->kept =kept;
  HeatSamplerBuild build = {.sampler = sampler,
                            .play_table = play_table,
                            .exch_table = NULL,
                            .play_total = play_table->total_by_size[kept],
                            .pool = pool,
                            .total = 0};
  if (after_exchange && prior->has_exchange_table) {
    build.exch_table = heat_prior_table(prior, HEAT_PRIOR_EXCH, bag);
  }
  heat_sampler_enumerate(&build, 0, kept, 1.0);
  if (sampler->count == 0 || build.total <= 0) {
    heat_kept_sampler_destroy(sampler);
    return NULL;
  }
  return sampler;
}

HeatKeptSampler *heat_thrown_sampler_create(const HeatLeavePrior *prior,
                                            const uint8_t *pool, int thrown,
                                            int bag) {
  if (prior == NULL || !prior->has_thrown_table || thrown < 1 ||
      thrown > RACK_SIZE) {
    return NULL;
  }
  const HeatBagTable *table = heat_prior_table(prior, HEAT_PRIOR_THROWN, bag);
  if (table == NULL) {
    return NULL;
  }
  HeatKeptSampler *sampler = calloc_or_die(1, sizeof(HeatKeptSampler));
  sampler->prior = prior;
  sampler->lattice = prior->lattice;
  sampler->kept =thrown;
  HeatSamplerBuild build = {.sampler = sampler,
                            .play_table = table,
                            .exch_table = NULL,
                            .play_total = table->total_by_size[thrown],
                            .pool = pool,
                            .total = 0};
  heat_sampler_enumerate(&build, 0, thrown, 1.0);
  if (sampler->count == 0 || build.total <= 0) {
    heat_kept_sampler_destroy(sampler);
    return NULL;
  }
  return sampler;
}

HeatKeptSampler *heat_kept_sampler_create_from_list(
    const CensusLattice *lattice, const uint8_t *tallies, const double *weights,
    int n, int kept, const uint8_t *pool, int ld_size) {
  if (lattice == NULL || n <= 0 || kept < 1 || kept >= RACK_SIZE) {
    return NULL;
  }
  HeatKeptSampler *sampler = calloc_or_die(1, sizeof(HeatKeptSampler));
  sampler->prior = NULL;
  sampler->lattice = lattice;
  sampler->kept = kept;
  sampler->capacity = (uint32_t)n;
  sampler->ranks = malloc_or_die(sizeof(uint32_t) * (size_t)n);
  sampler->cumulative = malloc_or_die(sizeof(double) * (size_t)n);
  double total = 0.0;
  for (int i = 0; i < n; i++) {
    const uint8_t *t = tallies + (size_t)i * MAX_ALPHABET_SIZE;
    int size = 0;
    bool fits = weights[i] > 0.0;
    for (int ml = 0; ml < MAX_ALPHABET_SIZE && fits; ml++) {
      size += t[ml];
      if (t[ml] > 0 && (ml >= ld_size || t[ml] > pool[ml])) {
        fits = false;
      }
    }
    if (!fits || size != kept) {
      continue;
    }
    total += weights[i];
    sampler->ranks[sampler->count] = census_lattice_rank(lattice, t);
    sampler->cumulative[sampler->count] = total;
    sampler->count++;
  }
  if (sampler->count == 0 || total <= 0) {
    heat_kept_sampler_destroy(sampler);
    return NULL;
  }
  return sampler;
}

void heat_kept_sampler_destroy(HeatKeptSampler *sampler) {
  if (sampler == NULL) {
    return;
  }
  free(sampler->ranks);
  free(sampler->cumulative);
  free(sampler);
}

int heat_kept_sampler_get_kept(const HeatKeptSampler *sampler) {
  return sampler->kept;
}

void heat_kept_sampler_draw(const HeatKeptSampler *sampler, uint64_t bits,
                            uint8_t *tally) {
  const double total = sampler->cumulative[sampler->count - 1];
  const double target = (double)(bits >> 11) * 0x1.0p-53 * total;
  uint32_t lo = 0;
  uint32_t hi = sampler->count - 1;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2;
    if (sampler->cumulative[mid] <= target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  memset(tally, 0, MAX_ALPHABET_SIZE);
  census_lattice_unrank(sampler->lattice, sampler->ranks[lo], tally);
}
