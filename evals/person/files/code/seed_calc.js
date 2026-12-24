// How many seeds to sow for a target number of plants.
const GERMINATION_RATE = 0.7; // from last year's trays
const SPARE = 1.2; // twenty per cent extra for slugs

export function seedsFor(plants) {
  return Math.ceil((plants / GERMINATION_RATE) * SPARE);
}
