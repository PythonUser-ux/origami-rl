// Python's random.Random (the Mersenne Twister, MT19937), rewritten exactly.
//
// Why exactly? The Python engine uses random.Random(seed) to shuffle the deck. If this
// generator gives the very same numbers, the same seed gives the very same game in
// Python and in TypeScript: so the tests can replay Python games here, move by move,
// and check that both engines always agree.
//
// Only what the engine uses is here: seeding with an integer, shuffle, choice,
// randrange(n) (Python's _randbelow) and the state as plain numbers (to save a game).

const N = 624;
const M = 397;

export class PyRandom {
  private mt = new Uint32Array(N);
  private index = N + 1;

  constructor(seed: number) {
    // Python: an int seed becomes its absolute value split into 32-bit words.
    let value = BigInt(Math.abs(Math.trunc(seed)));
    const key: number[] = [];
    while (value > 0n) {
      key.push(Number(value & 0xffffffffn));
      value >>= 32n;
    }
    if (key.length === 0) key.push(0);
    this.initByArray(key);
  }

  private initGenrand(s: number): void {
    const mt = this.mt;
    mt[0] = s >>> 0;
    for (let i = 1; i < N; i++) {
      const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
      // 1812433253 * prev + i, in 32 bits (split the multiplication to stay exact)
      mt[i] = (Math.imul(1812433253, prev) + i) >>> 0;
    }
    this.index = N;
  }

  private initByArray(key: number[]): void {
    const mt = this.mt;
    this.initGenrand(19650218);
    let i = 1;
    let j = 0;
    for (let k = Math.max(N, key.length); k > 0; k--) {
      const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = ((mt[i] ^ Math.imul(prev, 1664525)) + key[j] + j) >>> 0;
      i++;
      j++;
      if (i >= N) {
        mt[0] = mt[N - 1];
        i = 1;
      }
      if (j >= key.length) j = 0;
    }
    for (let k = N - 1; k > 0; k--) {
      const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = ((mt[i] ^ Math.imul(prev, 1566083941)) - i) >>> 0;
      i++;
      if (i >= N) {
        mt[0] = mt[N - 1];
        i = 1;
      }
    }
    mt[0] = 0x80000000;
  }

  /** The next 32 random bits (genrand_uint32). */
  private next32(): number {
    const mt = this.mt;
    if (this.index >= N) {
      for (let k = 0; k < N; k++) {
        const y = (mt[k] & 0x80000000) | (mt[(k + 1) % N] & 0x7fffffff);
        mt[k] = mt[(k + M) % N] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.index = 0;
    }
    let y = mt[this.index++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  /** Python's getrandbits(k), for k <= 32. */
  private bits(k: number): number {
    return k === 0 ? 0 : this.next32() >>> (32 - k);
  }

  /** Python's _randbelow(n): a whole number 0 <= r < n, with no bias. */
  randbelow(n: number): number {
    if (n <= 0) throw new Error("randbelow needs n > 0");
    const k = 32 - Math.clz32(n); // n.bit_length()
    let r = this.bits(k);
    while (r >= n) r = this.bits(k);
    return r;
  }

  randrange(n: number): number {
    return this.randbelow(n);
  }

  choice<T>(items: T[]): T {
    return items[this.randbelow(items.length)];
  }

  /** Python's shuffle: from the last position down, swap with a random earlier one. */
  shuffle<T>(items: T[]): void {
    for (let i = items.length - 1; i > 0; i--) {
      const j = this.randbelow(i + 1);
      [items[i], items[j]] = [items[j], items[i]];
    }
  }

  /** The whole state as plain numbers (to save a game in the database) and back. */
  save(): number[] {
    return [...this.mt, this.index];
  }

  static load(saved: number[]): PyRandom {
    const rng = new PyRandom(0);
    rng.mt.set(saved.slice(0, N));
    rng.index = saved[N];
    return rng;
  }
}
