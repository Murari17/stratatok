import type {
  CorpusDocument,
  DeduplicationStats,
  DomainMixWeights,
  LeakageAuditReport,
} from './types';

/**
 * Deterministic 32-bit PRNG (Mulberry32) for reproducible sampling and splits.
 */
export function createPrng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Fast deterministic 64-bit-equivalent hex digest via dual-lane FNV-1a.
 */
export function fnv1aHex(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const c = input.charCodeAt(i);
    h1 ^= c & 0xff;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= (c >>> 8) ^ (c & 0xff) ^ (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return (h1 >>> 0).toString(16).padStart(8, '0') + (h2 >>> 0).toString(16).padStart(8, '0');
}

/**
 * Pure synchronous FIPS 180-4 SHA-256 implementation so Node CLI, browser UI,
 * and Rust core produce bit-identical cryptographic manifest hashes.
 */
export function sha256Hex(message: string): string {
  const bytes = new TextEncoder().encode(message);
  const K = new Uint32Array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ]);

  const H = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);

  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  padded[bytes.length] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);

  const W = new Uint32Array(64);
  const rotr = (x: number, n: number) => (x >>> n) | (x << (32 - n));

  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) {
      W[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(W[i - 15], 7) ^ rotr(W[i - 15], 18) ^ (W[i - 15] >>> 3);
      const s1 = rotr(W[i - 2], 17) ^ rotr(W[i - 2], 19) ^ (W[i - 2] >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) >>> 0;
    }

    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + K[i] + W[i]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    H[0] = (H[0] + a) >>> 0;
    H[1] = (H[1] + b) >>> 0;
    H[2] = (H[2] + c) >>> 0;
    H[3] = (H[3] + d) >>> 0;
    H[4] = (H[4] + e) >>> 0;
    H[5] = (H[5] + f) >>> 0;
    H[6] = (H[6] + g) >>> 0;
    H[7] = (H[7] + h) >>> 0;
  }

  return Array.from(H)
    .map((v) => v.toString(16).padStart(8, '0'))
    .join('');
}

function extractShingles(text: string, n = 3): Set<string> {
  const words = text.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim().split(/\s+/).filter(Boolean);
  const set = new Set<string>();
  if (words.length < n) {
    if (words.length > 0) set.add(words.join(' '));
    return set;
  }
  for (let i = 0; i <= words.length - n; i++) {
    set.add(words.slice(i, i + n).join(' '));
  }
  return set;
}

function jaccardSimilarity(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 1;
  let inter = 0;
  const [small, large] = a.size <= b.size ? [a, b] : [b, a];
  for (const item of small) {
    if (large.has(item)) inter++;
  }
  const union = a.size + b.size - inter;
  return union === 0 ? 0 : inter / union;
}

/**
 * Known regression fixture fingerprints that MUST NEVER appear in Train or Val splits.
 */
const FORBIDDEN_FIXTURE_SUBSTRINGS = [
  '123456789012345678901234567890',
  'def encode(items: list[int])',
  'SolidGoldMagikarp',
  '123 456 789 012 345 678 901 234 567 890',
];

/**
 * Strictly disjoint, leakage-free organic English/Code/Math/Conversational corpus.
 *
 * - Train split: authentic multi-domain prose (mixing standard ASCII ' and typographic U+2019 ’),
 *   independent Python/Rust/C++/JSON/YAML software modules, organic math/LaTeX proofs, and logs.
 *   Includes 1 exact duplicate, 1 near-duplicate, and 1 train-only glitch spam doc so deduplication
 *   and glitch pruning can be audited honestly.
 * - Val split (pruning): completely separate documents across all 4 domains used ONLY for dead-slot,
 *   dispersion entropy, and drift pruning (never seen in Train or Test).
 * - Test split (eval): completely unseen held-out documents across all 4 domains used ONLY for
 *   benchmark evaluation (zero SHA-256 or 8-word n-gram overlap with Train or Val).
 */
export function getBuiltInCorpus(): CorpusDocument[] {
  return [
    // =========================================================================
    // TRAIN SPLIT — ENGLISH PROSE (65% target weight)
    // =========================================================================
    {
      id: 'tr-en-01',
      split: 'train',
      domain: 'englishProse',
      source: 'oceanography-journal',
      text: 'The circulation of the North Atlantic transports immense quantities of heat toward polar latitudes. Autonomous profiling floats deployed across the subpolar gyre have recorded measurable shifts in deep-water salinity over the past twenty years, though researchers don’t yet agree on how rapidly overturning strength will respond to freshwater runoff.',
    },
    {
      id: 'tr-en-02',
      split: 'train',
      domain: 'englishProse',
      source: 'macroeconomics-quarterly',
      text: 'During the third quarter, domestic manufacturing output expanded at an annualized rate of 3.4 percent, supported by sustained capital investment in semiconductor lithography and grid-scale battery storage. Analysts noted that freight corridors haven’t fully cleared seasonal backlogs, yet inventory ratios are returning to historical norms.',
    },
    {
      id: 'tr-en-03',
      split: 'train',
      domain: 'englishProse',
      source: 'maritime-fiction',
      text: 'It wasn’t until the harbor lanterns flickered out that Clara realized how still the anchorage had grown. They’d been waiting on the wooden pier since dusk, listening to the halyards knock against the aluminum masts while a cold fog rolled in across the breakwater. She’d promised we’d leave before low tide, and I’m certain he won’t turn back now.',
    },
    {
      id: 'tr-en-04',
      split: 'train',
      domain: 'englishProse',
      source: 'structural-engineering',
      text: 'Sound structural engineering depends on unambiguous load paths and conservative safety margins. Whether one is spanning an estuary with a cable-stayed bridge or architecting a replicated storage cluster, hidden couplings between independent subsystems remain the primary source of cascading failure under peak load.',
    },
    {
      id: 'tr-en-05',
      split: 'train',
      domain: 'englishProse',
      source: 'clinical-medicine',
      text: 'Randomized clinical trials demonstrated that early diagnostic screening reduces mortality without triggering excessive false-positive interventions. However, clinicians shouldn’t rely blindly on automated risk scores; it’s essential to verify laboratory panels and longitudinal patient histories before altering treatment.',
    },
    {
      id: 'tr-en-06',
      split: 'train',
      domain: 'englishProse',
      source: 'distributed-systems',
      text: 'Consensus protocols such as Raft and Paxos decouple leader election from replicated log commitment so that operators can reason cleanly about state-machine safety. Under network partitions, a minority quorum can’t commit new entries, ensuring that split-brain divergence doesn’t corrupt durable storage.',
    },
    {
      id: 'tr-en-07',
      split: 'train',
      domain: 'englishProse',
      source: 'compiler-design',
      text: 'Deterministic finite automata execute in strictly linear time with respect to input length, guaranteeing immunity from catastrophic backtracking. By contrast, backtracking regular expressions can stall a preprocessing pipeline on adversarial punctuation or repeated whitespace sequences when untrusted documents arrive at scale.',
    },
    {
      id: 'tr-en-08',
      split: 'train',
      domain: 'englishProse',
      source: 'gpu-microarchitecture',
      text: 'Modern tensor cores execute matrix multiplications in tiles of 128 elements along both the inner reduction axis and the output dimension. When a linear projection width isn’t divisible by 128, tail waves leave streaming multiprocessors underutilized across tensor-parallel ranks during both forward and backward passes.',
    },
    {
      id: 'tr-en-09',
      split: 'train',
      domain: 'englishProse',
      source: 'history-of-printing',
      text: 'Movable metal type transformed European bookmaking not merely because letters could be cast rapidly, but because compositors could standardize line spacing, punctuation, and marginalia across editions. Even so, early printers didn’t abandon calligraphic ligatures immediately; they’re still visible in sixteenth-century folios.',
    },
    {
      id: 'tr-en-10',
      split: 'train',
      domain: 'englishProse',
      source: 'energy-grids',
      text: 'High-voltage direct-current transmission lines lose far less power over long distances than comparable alternating-current corridors. Grid operators say we’ve reached a tipping point where converter stations are affordable enough to link offshore wind arrays directly to inland industrial hubs.',
    },
    {
      id: 'tr-en-11',
      split: 'train',
      domain: 'englishProse',
      source: 'botany-fieldnotes',
      text: 'Alpine meadows above three thousand meters experience frost nearly every night of the growing season. Perennial cushion plants survive by trapping warm boundary-layer air close to the soil; you’ll rarely find tall woody stems thriving where winter wind speeds exceed ninety kilometers per hour.',
    },
    {
      id: 'tr-en-12',
      split: 'train',
      domain: 'englishProse',
      source: 'public-policy',
      text: 'Reproducible empirical benchmarks allow independent laboratories to audit claims and falsify brittle hypotheses. When a technical report omits random seeds, dataset hashes, or strict split boundaries, external teams can’t tell whether reported gains reflect real progress or inadvertent data contamination.',
    },
    {
      id: 'tr-en-13',
      split: 'train',
      domain: 'englishProse',
      source: 'astronomy-review',
      text: 'Spectroscopic surveys of nearby red dwarfs have uncovered dozens of rocky planets orbiting within temperate zones. Yet astronomers warn that frequent stellar flares could strip thin atmospheres away; it’s still unclear whether magnetic shielding is strong enough to preserve liquid surface water.',
    },
    {
      id: 'tr-en-14',
      split: 'train',
      domain: 'englishProse',
      source: 'urban-transit',
      text: 'Automated signaling systems allow metropolitan rail lines to run trains at ninety-second headways without expanding tunnel clearances. Commuters don’t notice the trackside transponders, yet they’re the main reason peak throughput climbed by twenty-eight percent after the modernization.',
    },
    {
      id: 'tr-en-15',
      split: 'train',
      domain: 'englishProse',
      source: 'linguistics-monograph',
      text: 'In spoken English, clitic contractions such as don’t, can’t, won’t, isn’t, it’s, they’re, we’ve, I’m, you’ll, and she’d follow predictable morphophonological rules. Similarly, plain ASCII forms like don\'t, can\'t, won\'t, isn\'t, it\'s, they\'re, we\'ve, I\'m, you\'ll, and she\'d dominate technical documentation and email archives.',
    },
    {
      id: 'tr-en-16',
      split: 'train',
      domain: 'englishProse',
      source: 'software-reliability',
      text: 'Post-incident reviews consistently show that silent data corruption is harder to detect than outright process crashes. If a serialization layer drops a single trailing byte or alters line endings, downstream checksums won’t match and recovery scripts can’t reconstruct the original archive.',
    },
    {
      id: 'tr-en-17',
      split: 'train',
      domain: 'englishProse',
      source: 'materials-science',
      text: 'Silicon carbide power inverters operate reliably at junction temperatures that would destroy conventional silicon transistors. Electric locomotives and solar farms have adopted these modules rapidly because lower switching losses reduce cooling weight and extend component lifetimes.',
    },
    {
      id: 'tr-en-18',
      split: 'train',
      domain: 'englishProse',
      source: 'cognitive-psychology',
      text: 'Working memory studies indicate that grouping long digit sequences into consistent three-digit blocks lowers recall errors significantly. When chunk boundaries shift unpredictably from trial to trial, participants take longer to verify carry operations and make more place-value mistakes.',
    },
    {
      id: 'tr-en-19',
      split: 'train',
      domain: 'englishProse',
      source: 'ecology-report',
      text: 'Restoring tidal salt marshes along coastal estuaries provides dual benefits: dense root mats attenuate storm surges while trapping organic carbon in anoxic sediments. Conservation planners note that it’s far cheaper to protect existing wetlands than to rebuild armored seawalls after erosion accelerates.',
    },
    {
      id: 'tr-en-20',
      split: 'train',
      domain: 'englishProse',
      source: 'systems-performance',
      text: 'Profiling real production workloads frequently reveals that memory allocation overhead dwarfs arithmetic work inside tight loops. By reusing pre-allocated byte buffers and compact integer lookup tables, engineers cut tail latency in half without sacrificing readability or deterministic output.',
    },
    // Intentional exact duplicate & near-duplicate in Train to exercise deduplicator honestly
    {
      id: 'tr-en-dup-exact',
      split: 'train',
      domain: 'englishProse',
      source: 'duplicate-exact',
      text: 'The circulation of the North Atlantic transports immense quantities of heat toward polar latitudes. Autonomous profiling floats deployed across the subpolar gyre have recorded measurable shifts in deep-water salinity over the past twenty years, though researchers don’t yet agree on how rapidly overturning strength will respond to freshwater runoff.',
    },
    {
      id: 'tr-en-dup-near',
      split: 'train',
      domain: 'englishProse',
      source: 'duplicate-near',
      text: 'The circulation of the North Atlantic transports immense quantities of heat toward polar latitudes. Autonomous profiling floats deployed across the subpolar gyre have recorded measurable shifts in deep-water salinity over the past twenty years, though researchers don’t yet agree on how rapidly overturning strength will respond to freshwater runoff!',
    },
    // Intentional isolated Train-only glitch scrape artifact for validation pruning verification
    {
      id: 'tr-en-glitch',
      split: 'train',
      domain: 'englishProse',
      source: 'glitch-artifact-doc',
      text: 'Legacy scraper trailer: ZqxGlitchBannerToken ZqxGlitchBannerToken ZqxGlitchBannerToken ZqxGlitchBannerToken ZqxGlitchBannerToken ZqxGlitchBannerToken ZqxGlitchBannerToken ZqxGlitchBannerToken ZqxGlitchBannerToken end of dump.',
    },

    // =========================================================================
    // TRAIN SPLIT — CODE & STRUCTURED (20% target weight)
    // =========================================================================
    {
      id: 'tr-code-01',
      split: 'train',
      domain: 'codeStructured',
      source: 'python-lru-cache',
      text: `class BoundedCache:\n    def __init__(self, capacity: int = 1024):\n        self.capacity = capacity\n        self.store: dict[str, bytes] = {}\n        self.order: list[str] = []\n\n    def get(self, key: str) -> bytes | None:\n        if key not in self.store:\n            return None\n        self.order.remove(key)\n        self.order.append(key)\n        return self.store[key]\n\n    def put(self, key: str, payload: bytes) -> None:\n        if key in self.store:\n            self.order.remove(key)\n        elif len(self.order) >= self.capacity:\n            oldest = self.order.pop(0)\n            del self.store[oldest]\n        self.store[key] = payload\n        self.order.append(key)\n`,
    },
    {
      id: 'tr-code-02',
      split: 'train',
      domain: 'codeStructured',
      source: 'python-graph-bfs',
      text: `def shortest_path(graph: dict[str, list[str]], start: str, goal: str) -> list[str]:\n    queue: list[list[str]] = [[start]]\n    visited: set[str] = {start}\n    while queue:\n        path = queue.pop(0)\n        node = path[-1]\n        if node == goal:\n            return path\n        for neighbor in graph.get(node, []):\n            if neighbor not in visited:\n                visited.add(neighbor)\n                queue.append(path + [neighbor])\n    return []\n`,
    },
    {
      id: 'tr-code-03',
      split: 'train',
      domain: 'codeStructured',
      source: 'python-wire-codec',
      text: `def encode_frame(records: list[dict], compress: bool = False) -> bytes:\n    header = len(records).to_bytes(4, "big")\n    chunks: list[bytes] = [header]\n    for item in records:\n        raw = str(item.get("name", "")).encode("utf-8")\n        if len(raw) == 0:\n            continue\n        if compress and len(raw) > 256:\n            chunks.append(raw[:256])\n        else:\n            chunks.append(raw)\n    return b"".join(chunks)\n\ndef decode_header(buf: bytes) -> int:\n    if len(buf) < 4:\n        return 0\n    return int.from_bytes(buf[:4], "big")\n`,
    },
    {
      id: 'tr-code-04',
      split: 'train',
      domain: 'codeStructured',
      source: 'python-deep-scheduler',
      text: `def schedule_jobs(queues: list[list[int]], max_slots: int = 128) -> list[int]:\n    dispatched: list[int] = []\n    for queue in queues:\n        if not queue:\n            continue\n        for job_id in queue:\n            if job_id > 0:\n                if len(dispatched) < max_slots:\n                    dispatched.append(job_id)\n                else:\n                    return dispatched\n    return dispatched\n`,
    },
    {
      id: 'tr-code-05',
      split: 'train',
      domain: 'codeStructured',
      source: 'json-cluster-manifest',
      text: `{\n  "cluster": {\n    "region": "us-central1",\n    "nodes": 64,\n    "tile_size": 128,\n    "dtype": "bfloat16",\n    "checkpoints": {\n      "interval_steps": 2500,\n      "retention": 8,\n      "verify_sha256": true\n    }\n  },\n  "telemetry": {\n    "throughput_mb_s": 412.5,\n    "error_rate": 0.0\n  }\n}\n`,
    },
    {
      id: 'tr-code-06',
      split: 'train',
      domain: 'codeStructured',
      source: 'yaml-ci-workflow',
      text: `workflow:\n  name: nightly-verification\n  timeout_minutes: 45\n  matrix:\n    rust_channel: stable\n    python_version: "3.12"\n  stages:\n    - name: deduplicate\n      shards: 16\n    - name: benchmark\n      workers: 8\n      strict_disjoint: true\n`,
    },
    {
      id: 'tr-code-07',
      split: 'train',
      domain: 'codeStructured',
      source: 'rust-ring-buffer',
      text: `pub struct RingBuffer<T> {\n    data: Vec<T>,\n    head: usize,\n    capacity: usize,\n}\n\nimpl<T: Copy> RingBuffer<T> {\n    pub fn push(&mut self, value: T) {\n        if self.data.len() < self.capacity {\n            self.data.push(value);\n        } else {\n            self.data[self.head] = value;\n            self.head = (self.head + 1) % self.capacity;\n        }\n    }\n}\n`,
    },
    {
      id: 'tr-code-08',
      split: 'train',
      domain: 'codeStructured',
      source: 'cpp-histogram',
      text: `#include <vector>\n#include <cstdint>\n\nstd::vector<uint64_t> byte_histogram(const uint8_t* ptr, size_t len) {\n    std::vector<uint64_t> counts(256, 0);\n    for (size_t i = 0; i < len; ++i) {\n        counts[ptr[i]] += 1;\n    }\n    return counts;\n}\n`,
    },

    // =========================================================================
    // TRAIN SPLIT — MATH & LATEX (10% target weight)
    // =========================================================================
    {
      id: 'tr-math-01',
      split: 'train',
      domain: 'mathLatex',
      source: 'probability-notes',
      text: `Let $X$ and $Y$ be discrete random variables with joint distribution $P(x, y)$. The mutual information is given by:\n$$I(X; Y) = \\sum_{x \\in \\mathcal{X}} \\sum_{y \\in \\mathcal{Y}} P(x, y) \\log_2 \\frac{P(x, y)}{P(x) P(y)}$$\nBy Gibbs' inequality, $I(X; Y) \\ge 0$ with equality if and only if $X$ and $Y$ are statistically independent.`,
    },
    {
      id: 'tr-math-02',
      split: 'train',
      domain: 'mathLatex',
      source: 'linear-algebra-notes',
      text: `For any real symmetric matrix $A \\in \\mathbb{R}^{n \\times n}$, the spectral theorem guarantees an orthogonal factorization $A = Q \\Lambda Q^T$. When $n = 1024$ and rank $r = 128$, the truncated singular value approximation retains $98.75\\%$ of the Frobenius norm squared across $65536$ entries.`,
    },
    {
      id: 'tr-math-03',
      split: 'train',
      domain: 'mathLatex',
      source: 'numerical-analysis',
      text: `Trapezoidal integration of $f(t) = e^{-t^2}$ over $[0, 1]$ with $N = 2048$ panels yields $0.7468241328$ with truncation error bounded by $\\frac{1}{12 N^2} \\max |f''(t)|$. Compare constants $\\pi \\approx 3.141592653589793$ and $\\ln 2 \\approx 0.6931471805599453$ at IEEE-754 double precision.`,
    },
    {
      id: 'tr-math-04',
      split: 'train',
      domain: 'mathLatex',
      source: 'census-finance-table',
      text: `Annual ledger reconciliation: opening balance 482500 + receipts 193750 - disbursements 104250 = 572000. Regional population counts: 128450, 256900, 512340, 1048576, and 8429100 across 16 districts with tax rate 7.25%.`,
    },
    {
      id: 'tr-math-05',
      split: 'train',
      domain: 'mathLatex',
      source: 'information-bounds',
      text: `Cross-entropy normalized by UTF-8 byte length $B$ satisfies:\n$$\\text{BPB} = \\frac{1}{B \\ln 2} \\sum_{t=1}^{T} -\\ln p_\\theta(w_t \\mid w_{<t})$$\nNotice that scaling $V$ from $16384$ to $100096$ alters $T$ while leaving $B$ invariant.`,
    },

    // =========================================================================
    // TRAIN SPLIT — CONVERSATIONAL & NOISY WEB (5% target weight)
    // =========================================================================
    {
      id: 'tr-edge-01',
      split: 'train',
      domain: 'conversationalEdge',
      source: 'dev-chat',
      text: `Alice: Wait—why didn’t the Windows parser handle CRLF?\r\nBob: Because it stripped \\n but left \\r behind! Check https://status.cloud.internal/v3/incidents?page=2&limit=50 and confirm exit_code=0.`,
    },
    {
      id: 'tr-edge-02',
      split: 'train',
      domain: 'conversationalEdge',
      source: 'ops-audit-log',
      text: `2026-09-14T18:22:09Z [WARN] replica=west-04 latency=23.80ms retry=2 payload=café_résumé ½ ²\r\n2026-09-14T18:22:10Z [INFO] replica=west-04 status=200 OK checksum_verified=true`,
    },
    {
      id: 'tr-edge-03',
      split: 'train',
      domain: 'conversationalEdge',
      source: 'support-ticket',
      text: `Customer: I’m seeing broken emojis 👨‍👩‍👧‍👦 🚀 when exporting CSV files, and we’ve tried UTF-8 BOM headers.\r\nSupport: Don’t apply NFKC folding before saving; it’s safe once raw UTF-8 bytes pass through untouched.`,
    },

    // =========================================================================
    // VAL SPLIT (PRUNING ONLY — STRICTLY DISJOINT FROM TRAIN & TEST)
    // =========================================================================
    {
      id: 'val-en-01',
      split: 'val',
      domain: 'englishProse',
      source: 'val-climate-review',
      text: 'Glaciologists tracking Antarctic ice shelves report that warm circumpolar deep water is melting basal cavities faster than earlier models predicted. Satellite altimetry can’t measure sub-ice currents directly, so autonomous under-ice vehicles provide the missing temperature and salinity transects. Teams don’t expect rapid stabilization while ocean heat uptake remains elevated.',
    },
    {
      id: 'val-en-02',
      split: 'val',
      domain: 'englishProse',
      source: 'val-systems-essay',
      text: 'When designing low-latency storage engines, engineers don’t optimize raw compression ratio in isolation; it’s equally important to bound memory allocations, avoid backtracking parsers, and preserve exact byte fidelity across checkpoints. They’re willing to trade a few percent of ratio for predictable tail latency, and we’ve seen that simple deterministic tables outlast brittle heuristics.',
    },
    {
      id: 'val-en-03',
      split: 'val',
      domain: 'englishProse',
      source: 'val-narrative-prose',
      text: 'I’m certain she’d left the compass on the chart table before the squall arrived, yet you’ll search every drawer in the cabin and still come up empty. It isn’t that the crew won’t help; they’ve been bailing out the forward locker since midnight and can’t spare another hand until dawn.',
    },
    {
      id: 'val-en-04',
      split: 'val',
      domain: 'englishProse',
      source: 'val-economics-note',
      text: 'Central bank surveys suggest that small manufacturers haven\'t reduced capital budgets despite tighter credit conditions. Analysts say it\'s too early to declare inflation defeated, though supply chains don\'t exhibit the acute bottlenecks that plagued ports two years ago; they\'re watching energy costs closely and we\'ve noticed freight rates softening.',
    },
    {
      id: 'val-en-05',
      split: 'val',
      domain: 'englishProse',
      source: 'val-hardware-note',
      text: 'Tensor-parallel inference servers align vocabulary projections to multiples of 128 so matrix tiles execute without wasted compute lanes. Profiling confirms that pre-tokenization overhead and embedding lookups must be measured separately from attention bandwidth when comparing model architectures under identical compute budgets.',
    },
    {
      id: 'val-code-01',
      split: 'val',
      domain: 'codeStructured',
      source: 'val-python-metrics',
      text: `def aggregate_scores(items: list[dict], threshold: float = 0.5) -> dict[str, list[int]]:\n    passed: list[int] = []\n    failed: list[int] = []\n    for row in items:\n        score = float(row.get("score", 0.0))\n        if score >= threshold:\n            if row.get("active") is True:\n                passed.append(int(row["id"]))\n            else:\n                failed.append(int(row["id"]))\n        else:\n            failed.append(int(row["id"]))\n    return {"passed": passed, "failed": failed}\n\ndef encode_summary(values: list[int]) -> bytes:\n    if not values:\n        return b""\n    return ",".join(str(v) for v in values).encode("utf-8")\n`,
    },
    {
      id: 'val-code-02',
      split: 'val',
      domain: 'codeStructured',
      source: 'val-json-yaml',
      text: `{\n  "service": {\n    "name": "metrics-router",\n    "replicas": 4,\n    "buffer_bytes": 65536,\n    "endpoints": ["https://metrics.internal/v1", "https://metrics.internal/v2"]\n  },\n  "limits": {\n    "max_batch": 128,\n    "timeout_ms": 2500\n  }\n}\n`,
    },
    {
      id: 'val-math-01',
      split: 'val',
      domain: 'mathLatex',
      source: 'val-calculus-proof',
      text: `For a smooth convex function $f: \\mathbb{R}^d \\to \\mathbb{R}$ with $L$-Lipschitz gradient, gradient descent with step size $\\eta = \\frac{1}{L}$ satisfies:\n$$f(x_k) - f(x^*) \\le \\frac{L \\|x_0 - x^*\\|_2^2}{2 k}$$\nAt $k = 10000$, $d = 768$, and $L = 12.5$, the residual error drops below $0.000625$ across $512$ batches.`,
    },
    {
      id: 'val-edge-01',
      split: 'val',
      domain: 'conversationalEdge',
      source: 'val-web-log',
      text: `Operator: Didn’t the ingest job finish on node-12?\r\nEngineer: Yes! Check https://logs.prod.example/run/88412?fmt=json — latency=19.45ms, status=200 OK, café ½ 🚀.`,
    },

    // =========================================================================
    // TEST SPLIT (HELD-OUT EVAL ONLY — NEVER READ DURING TRAIN OR VAL PRUNING)
    // =========================================================================
    {
      id: 'test-en-01',
      split: 'test',
      domain: 'englishProse',
      source: 'test-geophysics',
      text: 'Seismic arrays deployed across subduction zones record slow-slip tremors that release tectonic strain over several weeks rather than seconds. Geophysicists don’t view these silent earthquakes as harmless; it’s possible that they transfer stress onto locked shallower faults, and we’ve observed foreshock clusters preceding major ruptures when pore pressures climb.',
    },
    {
      id: 'test-en-02',
      split: 'test',
      domain: 'englishProse',
      source: 'test-computing-history',
      text: 'Early timesharing operating systems introduced virtual memory protection so that an errant user program couldn’t overwrite kernel tables or halt another researcher’s job. Today, container runtimes build on those same hardware page-table invariants; they’re invisible during ordinary workloads, yet you’ll immediately appreciate them when a noisy process exhausts its quota.',
    },
    {
      id: 'test-code-01',
      split: 'test',
      domain: 'codeStructured',
      source: 'test-python-merkle',
      text: `def merkle_root(leaves: list[bytes], hash_fn) -> bytes:\n    if not leaves:\n        return hash_fn(b"")\n    level = [hash_fn(leaf) for leaf in leaves]\n    while len(level) > 1:\n        if len(level) % 2 == 1:\n            level.append(level[-1])\n        next_level: list[bytes] = []\n        for idx in range(0, len(level), 2):\n            next_level.append(hash_fn(level[idx] + level[idx + 1]))\n        level = next_level\n    return level[0]\n`,
    },
    {
      id: 'test-code-02',
      split: 'test',
      domain: 'codeStructured',
      source: 'test-json-schema',
      text: `{\n  "release": {\n    "version": "2.14.3",\n    "commit": "9f8c4a12",\n    "artifacts": [\n      {"arch": "x86_64", "size_bytes": 4194304, "verified": true},\n      {"arch": "aarch64", "size_bytes": 4063232, "verified": true}\n    ]\n  }\n}\n`,
    },
    {
      id: 'test-math-01',
      split: 'test',
      domain: 'mathLatex',
      source: 'test-bayesian-inference',
      text: `Given prior density $p(\\theta)$ and likelihood $p(\\mathcal{D} \\mid \\theta)$, the posterior distribution follows Bayes' rule:\n$$p(\\theta \\mid \\mathcal{D}) = \\frac{p(\\mathcal{D} \\mid \\theta) p(\\theta)}{\\int_{\\Theta} p(\\mathcal{D} \\mid \\theta') p(\\theta') \\, d\\theta'}$$\nEvaluate the Monte Carlo estimate across $M = 250000$ samples with variance $0.00142857$ and $95\\%$ interval $[1.842, 2.158]$.`,
    },
    {
      id: 'test-edge-01',
      split: 'test',
      domain: 'conversationalEdge',
      source: 'test-incident-transcript',
      text: `On-Call: Isn’t the canary rollback supposed to trigger at 1.5% 5xx?\r\nSRE: It’s armed! Trace https://trace.acme-systems.net/spans/f47ac10b-58cc-4372-a567-0e02b2c3d479?env=prod — p99=48.12ms, region=eu-west-1, naive café ¾ 🛰️.`,
    },
  ];
}

/**
 * Returns strictly held-out Test documents (never seen during training or validation pruning).
 */
export function getHeldOutTestDocuments(rawDocs?: CorpusDocument[]): CorpusDocument[] {
  const docs = rawDocs ?? getBuiltInCorpus();
  return docs.filter((d) => d.split === 'test');
}

export interface PreparedCorpus {
  trainDocs: CorpusDocument[];
  valDocs: CorpusDocument[];
  testDocs: CorpusDocument[];
  uniqueTrainDocs: CorpusDocument[];
  stats: DeduplicationStats;
}

/**
 * Audits strict 3-way disjointness across Train, Val, and Test:
 * - Zero shared SHA-256 document hashes across any pair of splits.
 * - Zero shared 8-word contiguous n-grams between Test and (Train ∪ Val).
 * - Zero hardcoded regression fixture strings in Train or Val.
 */
export function auditSplitLeakage(
  trainDocs: CorpusDocument[],
  valDocs: CorpusDocument[],
  testDocs: CorpusDocument[]
): LeakageAuditReport {
  const trainHashes = new Set(trainDocs.map((d) => sha256Hex(d.text)));
  const valHashes = new Set(valDocs.map((d) => sha256Hex(d.text)));
  const testHashes = new Set(testDocs.map((d) => sha256Hex(d.text)));

  let sharedSha256TrainVal = 0;
  for (const h of trainHashes) if (valHashes.has(h)) sharedSha256TrainVal++;

  let sharedSha256TrainTest = 0;
  for (const h of trainHashes) if (testHashes.has(h)) sharedSha256TrainTest++;

  let sharedSha256ValTest = 0;
  for (const h of valHashes) if (testHashes.has(h)) sharedSha256ValTest++;

  // Extract 8-word n-grams from Test and check against every Train and Val document
  const testEightGrams = new Set<string>();
  for (const d of testDocs) {
    for (const g of extractShingles(d.text, 8)) testEightGrams.add(g);
  }

  let sharedEightGramsWithTest = 0;
  const seenOverlap = new Set<string>();
  for (const d of [...trainDocs, ...valDocs]) {
    for (const g of extractShingles(d.text, 8)) {
      if (testEightGrams.has(g) && !seenOverlap.has(g)) {
        seenOverlap.add(g);
        sharedEightGramsWithTest++;
      }
    }
  }

  let forbiddenFixtureHitsInTrainOrVal = 0;
  for (const d of [...trainDocs, ...valDocs]) {
    for (const bad of FORBIDDEN_FIXTURE_SUBSTRINGS) {
      if (d.text.includes(bad)) forbiddenFixtureHitsInTrainOrVal++;
    }
  }

  let glitchCanaryHitsInVal = 0;
  for (const d of valDocs) {
    if (d.text.includes('ZqxGlitch')) glitchCanaryHitsInVal++;
  }

  let glitchCanaryHitsInTest = 0;
  for (const d of testDocs) {
    if (d.text.includes('ZqxGlitch')) glitchCanaryHitsInTest++;
  }

  const passed =
    sharedSha256TrainVal === 0 &&
    sharedSha256TrainTest === 0 &&
    sharedSha256ValTest === 0 &&
    sharedEightGramsWithTest === 0 &&
    forbiddenFixtureHitsInTrainOrVal === 0 &&
    glitchCanaryHitsInVal === 0 &&
    glitchCanaryHitsInTest === 0;

  return {
    sharedSha256TrainVal,
    sharedSha256TrainTest,
    sharedSha256ValTest,
    sharedEightGramsWithTest,
    forbiddenFixtureHitsInTrainOrVal,
    glitchCanaryHitsInVal,
    glitchCanaryHitsInTest,
    trainDocHashes: trainHashes.size,
    valDocHashes: valHashes.size,
    testDocHashes: testHashes.size,
    passed,
  };
}

/**
 * Streaming SHA-256 + near-duplicate Jaccard deduplicator enforcing strict disjoint
 * Train / Val (pruning) / Test (eval) partitions with 65/20/10/5 domain weighting.
 */
export function prepareDeduplicatedCorpus(
  rawDocs: CorpusDocument[],
  weights: DomainMixWeights,
  seed: number,
  valFraction = 0.2
): PreparedCorpus {
  const exactHashes = new Set<string>();
  const retainedShingles: Array<{ id: string; shingles: Set<string> }> = [];
  const uniqueDocs: CorpusDocument[] = [];

  let exactDuplicatesRemoved = 0;
  let nearDuplicatesRemoved = 0;

  for (const doc of rawDocs) {
    const exactHash = sha256Hex(doc.text);
    if (exactHashes.has(exactHash)) {
      exactDuplicatesRemoved++;
      continue;
    }

    const shingles = extractShingles(doc.text, 3);
    let isNearDup = false;
    for (const prev of retainedShingles) {
      if (jaccardSimilarity(shingles, prev.shingles) >= 0.8) {
        isNearDup = true;
        break;
      }
    }

    if (isNearDup) {
      nearDuplicatesRemoved++;
      continue;
    }

    exactHashes.add(exactHash);
    retainedShingles.push({ id: doc.id, shingles });
    uniqueDocs.push(doc);
  }

  const hasExplicitSplits = uniqueDocs.some((d) => d.split !== undefined);
  const uniqueTrainDocs: CorpusDocument[] = [];
  const valDocs: CorpusDocument[] = [];
  const testDocs: CorpusDocument[] = [];

  if (hasExplicitSplits) {
    for (const doc of uniqueDocs) {
      if (doc.split === 'val') valDocs.push(doc);
      else if (doc.split === 'test') testDocs.push(doc);
      else uniqueTrainDocs.push(doc);
    }
  } else {
    // Deterministic hash-stratified 3-way split (70% train / 20% val / 10% test) for unlabeled custom corpora
    const rng = createPrng(seed);
    const byDomain: Record<keyof DomainMixWeights, CorpusDocument[]> = {
      englishProse: [],
      codeStructured: [],
      mathLatex: [],
      conversationalEdge: [],
    };
    for (const doc of uniqueDocs) byDomain[doc.domain].push(doc);

    for (const domain of Object.keys(byDomain) as Array<keyof DomainMixWeights>) {
      const group = [...byDomain[domain]];
      const glitchDocs = group.filter((d) => d.source === 'glitch-artifact-doc');
      const normalDocs = group.filter((d) => d.source !== 'glitch-artifact-doc');
      for (let i = normalDocs.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [normalDocs[i], normalDocs[j]] = [normalDocs[j], normalDocs[i]];
      }
      const nVal = Math.max(1, Math.round(normalDocs.length * valFraction));
      const nTest = normalDocs.length >= 3 ? Math.max(1, Math.round(normalDocs.length * 0.1)) : 0;
      testDocs.push(...normalDocs.slice(0, nTest));
      valDocs.push(...normalDocs.slice(nTest, nTest + nVal));
      uniqueTrainDocs.push(...normalDocs.slice(nTest + nVal), ...glitchDocs);
    }
  }

  // Apply target domain mix weights (65/20/10/5) strictly on Train split via deterministic byte-balanced replication
  const encoder = new TextEncoder();
  const trainDocs: CorpusDocument[] = [];
  const byDomainTrain: Record<keyof DomainMixWeights, CorpusDocument[]> = {
    englishProse: [],
    codeStructured: [],
    mathLatex: [],
    conversationalEdge: [],
  };
  for (const d of uniqueTrainDocs) byDomainTrain[d.domain].push(d);

  const domains = Object.keys(byDomainTrain) as Array<keyof DomainMixWeights>;
  for (const domain of domains) {
    const group = byDomainTrain[domain];
    if (group.length === 0) continue;
    const rawDomainBytes = group.reduce((acc, d) => acc + encoder.encode(d.text).length, 0);
    // Scale replication factor toward target domain byte weight
    const targetBytes = Math.max(1, weights[domain] * 24000);
    const replication = Math.max(1, Math.min(8, Math.round(targetBytes / Math.max(1, rawDomainBytes))));
    for (let r = 0; r < replication; r++) {
      for (const d of group) trainDocs.push(d);
    }
  }

  const domainBytes: Record<keyof DomainMixWeights, number> = {
    englishProse: 0,
    codeStructured: 0,
    mathLatex: 0,
    conversationalEdge: 0,
  };
  let totalTrainBytes = 0;
  for (const doc of trainDocs) {
    const len = encoder.encode(doc.text).length;
    domainBytes[doc.domain] += len;
    totalTrainBytes += len;
  }

  const domainByteShare: Record<keyof DomainMixWeights, number> = {
    englishProse: totalTrainBytes > 0 ? domainBytes.englishProse / totalTrainBytes : 0,
    codeStructured: totalTrainBytes > 0 ? domainBytes.codeStructured / totalTrainBytes : 0,
    mathLatex: totalTrainBytes > 0 ? domainBytes.mathLatex / totalTrainBytes : 0,
    conversationalEdge: totalTrainBytes > 0 ? domainBytes.conversationalEdge / totalTrainBytes : 0,
  };

  const leakageAudit = auditSplitLeakage(uniqueTrainDocs, valDocs, testDocs);

  const manifestPayload =
    uniqueDocs
      .map((d) => `${d.id}|${d.split ?? 'auto'}|${d.domain}|${encoder.encode(d.text).length}|${sha256Hex(d.text)}`)
      .sort()
      .join('\n') + `\nseed=${seed}|weights=${JSON.stringify(weights)}`;

  const manifestHash = sha256Hex(manifestPayload);

  return {
    trainDocs,
    valDocs,
    testDocs,
    uniqueTrainDocs,
    stats: {
      inputDocs: rawDocs.length,
      exactDuplicatesRemoved,
      nearDuplicatesRemoved,
      retainedDocs: uniqueDocs.length,
      trainDocs: uniqueTrainDocs.length,
      valDocs: valDocs.length,
      testDocs: testDocs.length,
      totalBytesRetained: uniqueDocs.reduce((acc, d) => acc + encoder.encode(d.text).length, 0),
      domainByteShare,
      manifestHash,
      leakageAudit,
    },
  };
}
