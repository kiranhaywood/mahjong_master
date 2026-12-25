# Riichi Mahjong engine — Codex implementation handoff

**Specification:** v1.1 (handoff of agreed v1.0 design)  
**Target:** C++23, Tenhou four-player ranked hanchan, open tanyao and red fives (`四般南喰赤`).  
**Status:** Design specification, not an implemented or benchmarked engine.

## 1. Project mandate

Build a high-throughput, rule-correct offline Riichi Mahjong simulator for reinforcement learning and self-play. This is not a Tenhou client, online bot, or replay application. Implement the selected ruleset only; do not add configurable variants. Prefer original C++ implementations, with existing projects used as correctness references where useful. External libraries are acceptable if they provide substantial benefit (e.g., ML inference later), but do not introduce dependencies casually.

User priorities, in order:

1. Correctly implement the complete selected Tenhou ruleset and expose only legal actions.
2. Maximize complete-match simulation throughput, including observation generation.
3. Keep the authoritative state fixed-size, contiguous, pointer-free, and at or below 320 bytes as the initial budget. Do not compress a field merely to save bytes if it hurts throughput. Auxiliary scratch, shared tables, and batch buffers are external; measure their memory too.
4. Benchmark CPU and GPU approaches where appropriate. CPU-first is the proposed implementation order, not a permanent hardware restriction.

Full replay, UI, network timing, Tenhou ladder accounts, model architecture, training algorithm and reward design are out of scope for this stage. The final state is not intended to reconstruct a match. Do not implement online automation. The model must not learn the rules by selecting illegal actions.

## 2. Authoritative state and exact memory layout

Baseline layout: 320 bytes on the usual ABI, with byte-addressable wall tiles, embedded melds, compressed public history and cached structural waits. Keep all persistent information required for a stable decision boundary in the state; temporary responses and random generation belong to the external simulator. A paused partial response collection is not a standalone state snapshot: the corresponding external batch context is also needed until the transition commits.

```cpp
#include <cstddef>
#include <cstdint>
#include <type_traits>

struct GameState {
    std::uint64_t waits[4];       // 0: 32 bytes
    std::int16_t scores[4];       // 32: 8
    std::uint16_t match_metadata;// 40: 2
    std::uint16_t wall_metadata; // 42: 2
    std::uint8_t turn_metadata;  // 44: 1
    std::uint8_t riichi_status;   // 45: 1
    std::uint8_t furiten_status;  // 46: 1
    std::uint8_t extra_tile;      // 47: 1
    std::uint8_t wall[84];        // 48: 84
    std::uint8_t hands[4][13];   // 132: 52
    std::uint8_t history[120];   // 184: 120
    std::uint8_t tsumogiri[11];  // 304: 11
    std::uint8_t history_pos;    // 315: 1
    std::uint8_t discard_count;  // 316: 1
    std::uint8_t last_discard_pos;// 317: 1
    std::uint8_t trigger_tile;   // 318: 1
    std::uint8_t context_flags;  // 319: 1
};

static_assert(sizeof(GameState) == 320);
static_assert(std::is_trivially_copyable_v<GameState>);
static_assert(std::is_standard_layout_v<GameState>);
static_assert(offsetof(GameState, waits) == 0);
static_assert(offsetof(GameState, wall) == 48);
static_assert(offsetof(GameState, hands) == 132);
static_assert(offsetof(GameState, history) == 184);
static_assert(offsetof(GameState, context_flags) == 319);
```

| Component | Bytes |
|---|---:|
| Four wait masks | 32 |
| Scores and match metadata | 10 |
| Wall metadata | 2 |
| Turn, riichi, furiten, extra tile | 4 |
| Wall | 84 |
| Hands | 52 |
| Public history and counters | 133 |
| Response context | 3 |
| **Total** | **320** |

Manual packing, not implementation-defined C++ bit fields. Use unsigned masks and shifts; assert or validate before narrowing. Do not use `#pragma pack` or unaligned 64-bit access. Ordinary baseline alignment is 8 on the tested ABI; optional `alignas(64)` or aligned array allocation is a benchmark variant. A 320-byte state covers exactly five 64-byte cache lines only when its start is 64-byte aligned. Do not serialize raw structs as a cross-platform format. Initialize relevant state before reading it; unused history storage need not be cleared on reuse, but never inspect bytes beyond its valid length.

## 3. Tiles and player indexing

Use `uint8_t` for every stored tile. Low six bits encode identity: bits 4–5 suit, bits 0–3 rank. Upper bits 6–7 are hand-specific metadata only; wall tiles and `extra_tile` must have upper bits clear.

| Suit | Suit code | Normal IDs | Red-five ID |
|---|---:|---|---:|
| Manzu | 0 | 1–9 | 13 |
| Pinzu | 1 | 17–25 | 29 |
| Souzu | 2 | 33–41 | 45 |
| Honors | 3 | 49–55 | — |

Honor IDs: East 49, South 50, West 51, North 52, White 53, Green 54, Red 55. `EMPTY=63` (not a valid tile). Other unused identities serve as history instructions; see §8. There are 37 valid identities and 34 normalized tile types. Every ordinary numbered rank has four copies except rank 5, which has three ordinary copies and one red copy in each suit. Honors have four copies each. Do not assign unique IDs to interchangeable physical copies.

```cpp
constexpr unsigned id(unsigned t)    { return t & 63u; }
constexpr unsigned suit(unsigned t)  { return (t >> 4) & 3u; }
constexpr unsigned rank(unsigned t)  { return t & 15u; }
constexpr unsigned meta(unsigned t)  { return t >> 6; }
constexpr bool red(unsigned t)        { return suit(t) < 3 && rank(t) == 13; }
constexpr unsigned normal(unsigned t) { return red(t) ? (id(t) - 8u) : id(t); }
```

Check that a value is a valid tile before applying tile algorithms or indexing lookup tables. For hand-evaluation tables, convert normalized IDs to dense 0–33 indices if convenient. For 64-bit masks, use the sparse normalized IDs directly.

Player IDs 0–3 are fixed in East-1 seating order. Turn order increments modulo four; only the next player may chi a discard. Initial ID order breaks final-score ties. Do not permute the authoritative state for the AI.

## 4. Match and turn metadata

### Match (`uint16_t`)

| Bits | Field | Valid values |
|---|---|---|
| 0–3 | round index | 0–11: E1–E4, S1–S4, W1–W4 |
| 4–9 | honba | 0–63 |
| 10–15 | riichi sticks | 0–63 |

Scores are signed 16-bit values in units of 100 points; initial score 250. A riichi stick is 10 score units. Use wide signed intermediates for payments and check before narrowing. `dealer=round&3`, `round_wind=round>>2`, `seat_wind=(player+4-dealer)&3`. Winds in tile space are `49+wind`. Round progression follows the rules, not unconditional incrementing. Never carry overflow into an adjacent field. The user explicitly accepts a fatal error on honba or riichi count exceeding 63, rather than a larger state or overflow fallback. Do not silently truncate.

### Turn (`uint8_t`)

Bits 0–1 = actor/trigger player; bits 2–7 = phase. Proposed explicit phase IDs (implementation choice):

| ID | Phase | Meaning of player |
|---:|---|---|
| 0 | StartHand | Dealer, before initial draw |
| 1 | Draw | Player about to draw (automatic) |
| 2 | AfterDraw | Player deciding after live draw |
| 3 | AfterRinshan | Player deciding after replacement draw |
| 4 | AfterCall | Caller deciding mandatory discard |
| 5 | DiscardResponse | Discarder, not responding player |
| 6 | KakanResponse | Player proposing added kan |
| 7 | EndHand | Last actor, no action legal |
| 8 | EndGame | Last actor, no action legal |

Reserve phase IDs 9–63. Automatic phases may be collapsed internally if invariants are preserved. No AI decision in StartHand, Draw or terminal phases. EndHand is after complete settlement; preserve the finished hand only until the next deal overwrites it. Return outcome externally. EndGame is terminal.

## 5. Wall, draw context and tile ownership

The state stores 84 wall tiles and 52 initial hand slots. At a new hand, shuffle a canonical 136-tile multiset uniformly using external RNG; deal 13 to each player, then perform the dealer's first draw from the live wall. The chosen initial arrangement does not need to reproduce Tenhou's proprietary shuffle or physical dealing order, but must have the correct distribution. Fixed test fixtures may inject a known wall/deal.

| `wall` indices | Contents |
|---|---|
| 0–69 | Live wall, draw in increasing index order |
| 70–73 | Rinshan replacements, draw in increasing index order |
| 74–78 | Dora indicators in reveal order |
| 79–83 | Ura-dora paired to corresponding dora indicators |

Metadata: bits 0–6 live position (0–70), 7–9 committed replacement count (0–4), 10–12 revealed dora count (1–5), 13–15 reserved zero. Initialize `wall_metadata = 1u << 10`.

```
live_pos = wall_metadata & 127
rinshan  = (wall_metadata >> 7) & 7
dora     = (wall_metadata >> 10) & 7
live_end = 70 - rinshan               // exclusive
remaining = live_end - live_pos
pending_dora = 1 + rinshan - dora
```

Ordinary draw: require live_pos < live_end, copy `wall[live_pos]` into `extra_tile`, increment low field, set phase. Incrementing the packed integer directly is safe after this check. Committed kan: require legal conditions, consume one rinshan slot, shorten live wall by one, draw replacement atomically; kan count equals rinshan count at every stable boundary. A robbed kakan does not consume a replacement or shorten the wall. Retired live-wall tail entries are inert dead-wall replenishment tiles. Neither consumed draws nor retired tails may be drawn again. The array remains immutable throughout a hand.

Do not treat the array as a current ownership ledger: already drawn values are historical copies. Tile conservation checks count current hands (expand implicit kans), the active extra tile when valid, unclaimed discards, and unconsumed wall/dead-wall tiles exactly once. Called discard entries are historical, not additional physical tiles. Include retired tail tiles in the dead wall; exclude consumed rinshan entries. Handle winning-tile accounting at terminal boundaries explicitly (ron tile is shared conceptually, not duplicated physically for double ron).

Dora is dynamic: compute the indicator successor, not a stored dora flag. Numbered ranks cycle 1–9, winds E/S/W/N cycle separately, dragons White/Green/Red cycle separately. Normalize red indicator ranks first. Red five adds its own bonus in addition to all applicable ordinary and ura indicators. Ura only for eligible riichi winners; indicators may repeat, so bonuses stack. Delayed reveal timing must be correct even for consecutive kans (see §10).

## 6. Hands, melds and extra tile

Each player's 13 bytes store a contiguous prefix of melds (3 bytes each, in declaration order), followed by concealed tiles. The ordinary concealed suffix is unsorted. At a stable 13-logical-tile state all 13 slots are valid, with exactly `13-3*meld_count` concealed tiles. During the acting player's 14-logical-tile decision, `extra_tile` stores the additional concealed tile. Each kan counts as three logical tiles but four physical tiles. Empty sentinel is for initialization or explicitly documented temporary states only. Do not leave holes at stable decision boundaries.

For every meld:

| Slot | Low 6 bits | High 2 bits |
|---|---|---|
| 0 | Called tile for open meld; representative tile for ankan | 1=chi/pon, 2=open kan, 3=ankan |
| 1 | Another constituent tile | Absolute source player 0–3 (ankan uses self) |
| 2 | Another constituent tile | Bit 6: upgraded from pon; bit 7: reserved zero |

Concealed tiles have metadata 0. Parse melds in increments of three, examining the first slot of each group only. Stop at first concealed tile. At most four melds. Distinguish chi from pon by normalized type equality versus sequence. For chi, put the two supplied tiles in ascending normalized rank order after the called tile; for identical tiles, choose deterministic red ordering where needed. For pon and open kan retain the actual called tile (including red status). Ankan has no source; use self consistently. For kans, omit one ordinary copy of the fourth tile; preserve the red five among explicit tiles. For a kakan, upgrade the existing pon in its original location and preserve its called tile/source. If the added tile is red, replace one stored ordinary non-called constituent with the red copy. History stores the added tile explicitly, so original pon composition remains recoverable.

For ordinary discard from a concealed slot, replace that slot with `extra_tile`, clear `extra_tile`, invalidate wait cache. For discard of the actual freshly drawn `extra_tile`, clear it and log tsumogiri. Do not merge equal-tile discard actions if doing so erases the visible tsumogiri/tedashi distinction; identical normal held tiles can share a canonical slot choice. Never allow discarding a meld constituent.

After chi/pon, insert the 3-byte meld, compact the concealed suffix, and move one remaining concealed tile into `extra_tile` to keep the 13+1 representation. Its origin is post-call, not a draw; discarding it is tedashi. Open kan consumes the called discard and three held tiles, then atomically draws rinshan. Ankan consumes four matching concealed tiles, kakan consumes one matching tile and upgrades existing pon. Both leave 13 logical tiles before replacement, then 14 afterward. Include the existing extra tile when manipulating the acting player's concealed tiles. Prefer small bounded moves over sorting. Closed hand means no open melds; ankan does not open the hand.

## 7. Player status and response context

### Riichi (`riichi_status`, 2 bits per player at shift `2*p`)

| Value | Meaning |
|---|---|
| 0 | No declaration |
| 1 | Declaration pending, deposit not yet charged |
| 2 | Accepted, ippatsu active |
| 3 | Accepted, ippatsu expired |

Eligibility to declare is computed; double riichi is computed from declaration history and opening interruptions. On declaration, append the declaration marker before its discard and set pending. A ron on that discard cancels the deposit. When no ron wins, apply the accepted deposit and update status; a committed call on that discard can interrupt ippatsu immediately. Expire ippatsu after the permitted uninterrupted cycle or at an interrupting call/kan at the rule-specific time. A robbed kakan must not prematurely erase ippatsu. A riichi player generally may only discard their drawn tile, subject to legal win/ankan and other rule checks.

### Furiten (`furiten_status`)

Low four bits: temporary furiten by player. High four: persistent riichi furiten by player. Discard-based furiten is computed by intersecting structural waits with the player's normalized own discard types, including claimed discards. It applies with or without riichi. Process missed structural winning opportunities (including no-yaku cases where Tenhou treats the opportunity as furiten) even when no legal Ron action is offered. Clear temporary furiten at the player's discard per Tenhou; do not clear merely because an out-of-order call happened or because another player drew. Persistent riichi furiten never clears during the hand. Implement and test the interaction of a riichi acceptance with furiten flags; no hidden passes in public history.

### Response context (3 bytes)

- `last_discard_pos`: byte offset of last discard in `history`; 255 sentinel. Must point to a decoded discard, not a payload.
- `trigger_tile`: untagged tile being responded to (discard or proposed kakan); 63 sentinel outside response phases. For kakan the actor plus tile identifies the unique pon to upgrade. The existing hand/extra tile still contains the proposed tile until commitment.
- `context_flags`: proposed exact allocation: bit 0 = current or most recent discard comes from final live draw (houtei context); bit 1 = current or most recent discard follows a rinshan draw; bits 2–7 reserved zero. Set from phase and wall *at the transition*; do not infer haitei from remaining wall alone after a rinshan draw. Clear on new turn/hand as appropriate. The phase identifies the origin of a current extra tile. If validation proves more state is required for rule correctness, use reserved bits before increasing state size.

During a discard-response window the discarded tile is already recorded, the hand is 13 logical tiles, and the active player is the discarder. During KakanResponse keep the proposed upgrade uncommitted and preserve the previous draw context in flags if needed. All respondents use the same state before any responses commit. No responses are written into public history before resolution. External scratch holds decisions, masks, proposed action details when needed, and the request mapping. If cloning a mid-batch simulation, clone scratch as well or restart the unresolved request from the stable state; do not pretend the 320 bytes alone contains partially collected answers.

## 8. Public event history (133 bytes)

The history is a chronological record of committed public events within the current hand, not a complete replay log. It is reset on each new hand. Record all discards even if claimed, meld declarations and upgrades, riichi declaration timing, and dora revelation timing. Do not record opponents' concealed draws, private passes, or uncommitted losing call requests. Terminal results are external.

Each event header is `code | (player << 6)`; low six bits are a tile ID or an otherwise unused instruction, high two bits identify the absolute player. The following is the final opcode assignment. Payloads are raw six-bit tile IDs in a separate byte (upper two bits zero); the decoder consumes them as payload, not as independent events.

| Code (low 6) | Meaning | Total bytes |
|---|---|---:|
| Any valid tile ID | Discard of that identity | 1 |
| 0 / 10 / 11 | Chi, called tile lowest / middle / highest; no red consumed from caller | 1 |
| 12 / 14 / 15 | Same chi positions, caller supplies a red five | 1 |
| 16 | Pon; no red consumed from caller | 1 |
| 26 | Pon; caller supplies red five | 1 |
| 27 | Daiminkan | 1 |
| 28 | Ankan; payload = normalized tile identity | 2 |
| 30 | Kakan; payload = actual added tile identity, including red | 2 |
| 31 | Riichi declaration, immediately before declaration discard | 1 |
| 32 | Reveal next dora indicator | 1 |
| Others | Reserved; reject during decoding | — |

Called tile and its source come from the most recent triggering discard, allowing the decoder to reconstruct chi/pon/daiminkan. For chi, calculate the sequence start from the called rank and its position; red-supplied flag identifies whether the caller's five is red. The called tile's red identity is already in history. A kan of fives necessarily contains the one red copy: for ankan and daiminkan infer red from the normalized rank and the tile multiset; for kakan use its exact added identity plus the existing pon. Do not allow impossible red combinations. Preserve chronological call order, including original pon before kakan.

A dora-reveal event's player may be defined as the current actor who triggered the reveal; use that convention consistently. Its identity is the next indicator in wall order, so history + wall are needed to decode it. The public projection must not read beyond the publicly revealed indicator prefix. Append the event exactly when the indicator becomes visible, not at the initial kan declaration if revelation is delayed.

A robbed kakan is publicly proposed but not a committed meld; expose its trigger via response context before settlement. The terminal result reports the failed proposal and winning tile. There is no need to append an extra terminal event because the hand is over and replay is out of scope.

Each discard has one separate tsumogiri bit in `tsumogiri[discard_index >> 3]`, using bit `discard_index & 7`. Set or clear that bit explicitly on append, including when reusing a buffer. `discard_count` counts discard events, not total headers or bytes. Tsumogiri is true only for discarding the actual most recent drawn extra tile, not a tile of the same identity from the held hand, and never on the compulsory discard after chi/pon.

`history_pos` is the next free byte index; `last_discard_pos` points to the latest discard header. Bounds-check before an append, not after. No sentinel or scan is needed to find the end. Decoders walk `[0, history_pos)` only, recognizing variable-length instructions; never infer that every byte is an event.

Conservative capacity proof for this format: at most 70 total live/rinshan draws, because each replacement consumes one live-wall entitlement; at most 16 additional discards after chi/pon (each player has at most four meld positions). Thus at most 86 discards. There are at most 16 initial meld creations plus at most four upgrades = 20 meld headers; at most four committed kans need the extra payload (loose bound; not all require it). At most four riichi markers and four additional dora markers. Total at most `86+20+4+4+4=118` bytes. Allocate 120 bytes and 11 tsumogiri bytes (88 bits). This is an intentionally conservative bound for committed events only, not a claim that all maxima can occur together. Any new opcode or changed event semantics requires redoing the bound. Capacity overflow is an implementation error and must fail explicitly, not truncate data.

Derived from public history: chronological per-player discard rivers, called status, normalized discard sets, call order and original source, opening interruptions, first discards, riichi declaration order, double-riichi eligibility, nagashi eligibility and pao triggers. Scan a decoded log; do not treat payloads as discards. Do not add permanent discard caches until end-to-end profiling shows benefit.

## 9. Wait cache and hand evaluation

`waits[p]` is a 64-bit sparse mask indexed by normalized tile ID; bit 63 indicates invalid. Valid masks must have all non-tile bits zero. Red five and ordinary five share a structural wait bit. Initialize every cache to `1ULL<<63`. For a 13-logical-tile hand, compute and cache all structurally completing tile types. This does not imply legal ron: score/yaku, furiten, chankan restrictions, physical availability of the triggering tile and context still matter.

Invalidate on every change to the 13-slot hand or melds, including upgrades. A normal draw into `extra_tile` need not invalidate an unchanged 13-slot base, but the cached mask describes the base only; never mistake it for the full 14-tile state. A post-call 14-tile state may also have a different base due to compaction. Compute temporary complete-hand checks from all logical tiles; evaluate waits of candidate post-discard hands or pre/post-riichi-kan hands in scratch. Test cache-enabled and uncached results for equality. Cache keys must not depend on opponent tiles or the visible wall if called structural waits.

Implement correct standard hand decomposition, seven pairs and thirteen orphans; handle closed/open and kan-adjusted concealed length. Keep formal tenpai separate from actual legal win if necessary. Tenhou permits some formal tenpai on unavailable tiles, including certain apparent fifth-copy waits when not all four copies are concealed. Do not prune waits solely because all copies are visible; verify precise formal-tenpai/furiten semantics against rule fixtures before relying on a single mask for all purposes. Riichi ankan eligibility must compare waits under Tenhou's rule, and reject prohibited non-drawn-tile kans (okurikan).

Recommended evaluator implementation: shared precomputed suit/honor lookup tables for hand patterns/shanten, using incremental base-5 indices in temporary evaluation buffers. For a suit, `index=sum(count[r]*5^r)`, 0 <= r < 9; normalize red fives into the count of five. Shared tables are outside each GameState. They must retain sufficient meld/pair/shanten information; a single per-suit shanten value is generally insufficient. Compute special-hand shanten separately. Start with a simple independently testable reference evaluator, then optimize tables and wait masks. Benchmark cached/uncached and consider permanent count/base-5 caches only if throughput warrants changing the layout. The agreed initial cache is the 32-byte wait cache, not four full count arrays.

## 10. Rules contract and difficult interactions

Authority: [Tenhou official manual, ranked four-player rules](https://tenhou.net/man/) (checked 2026-12-24). English reference: [Tenhou rules](https://riichi.wiki/Tenhou_rules). Implement the selected four-player rules, not generic riichi defaults or three-player rules. Verify ambiguous cases against official text and trusted recorded fixtures; do not invent defaults. This checklist is a requirements summary, not a substitute for the complete rules and scoring implementation.

- Deal 13 each, four-player turn order, one red five per suit; open tanyao and atozuke enabled; kuikae forbidden (same-tile swaps and applicable opposite-end chi swaps).
- Only next player may chi; eligible opponents may pon/daiminkan/ron. Collect independently, then prioritize wins over calls, pon/kan over chi; resolve the permitted multiple wins and precise abortive conditions. No calls on the final live-wall discard except eligible ron.
- Riichi requires a closed qualifying tenpai hand, sufficient score (>=1000), and Tenhou's remaining-turn condition; verify the exact remaining-wall threshold from fixtures. Furiten riichi is allowed. Deposit only after surviving declaration discard. One han minimum at all honba values; dora alone is not a yaku.
- Concealed kan keeps the hand closed, may reveal dora immediately, and cannot be robbed even by thirteen orphans in Tenhou. Added kan may be robbed; resolve ron before committing or clearing ippatsu. Open/added-kan dora is revealed on the subsequent discard or immediately before a following rinshan draw, as specified by Tenhou. Consecutive kans, robbery, rinshan wins and delayed reveals need dedicated tests.
- Haitei/houtei depend on actual draw/discard context, not merely remaining count. Rinshan tsumo includes tsumo fu. Do not award haitei for a replacement draw. Preserve uninterrupted first-draw eligibility for tenhou, chiihou, double riichi and nine-terminal abort.
- Implement all standard Tenhou yaku, fu, han, limit hands and payment calculations. Seven pairs is 25 fu; double seat/round wind pair is 4 fu; multiple different yakuman can stack, special wait variants do not double a single yakuman, counted yakuman starts at 13 han, and kiriage mangan is off. Score a ron-completed triplet as open for fu and relevant yaku without treating the whole hand as open. Select the highest-scoring legal decomposition. Exclude nonstandard local yaku.
- Honba: 300 points extra per ron, or 100 from each opponent for tsumo. Deposits go to winning player under applicable priority. Double ron is permitted; honba/deposits go to the winner nearest in turn order from the discarder, and dealer continuation occurs if dealer is among winners. Triple ron aborts rather than paying three wins. Verify exact timing of pending riichi acceptance in abortive combinations.
- Pao applies to daisangen and daisuushii, not suukantsu. Derive liability from call chronology and source; implement Tenhou's responsibility payment for combined yakuman and honba rather than assuming only the triggering yakuman is paid by the responsible player. Test tsumo, ron by liable player, ron by another player, and combined yakuman.
- Exhaustive draw: standard 3000-point tenpai/noten settlement, dealer repeats if formally tenpai. Nagashi mangan replaces ordinary tenpai settlement; claimed discards disqualify, but making a call oneself does not. Follow Tenhou's dealer continuation rule for this outcome. Test multiple qualifying players.
- Five abortive draws: nine distinct terminals/honors on eligible uninterrupted first draw, four identical initial wind discards without interruption, four accepted riichi, triple ron, four kans across multiple players. Each retains dealership; implement precise timing/precedence (including possibility of ron on fourth-kan discard). Four kans by one player do not cause the multiple-player abort; prohibit additional replacement draws.
- Match progression: start 25,000 each; return target 30,000. Dealer wins or abortive draws repeat with honba increment; exhaustive draw increments honba even if dealer rotates. Non-dealer win resets honba; dealer repeat takes precedence over sudden-death termination unless agari-yame/tenpai-yame applies. End on negative score (zero is not bust). E1–S4, extend into West if needed, no advance beyond W4; distinguish last permitted hand from dealer continuation. Verify exact last-dealer and extension logic against the official sudden-death table. At end, give remaining deposits to top player; rank ties in original seat order. Final placement-adjusted points use +20/+10/-10/-20 uma and 20,000-point oka to first; preserve 100-point precision, no obsolete rounding to nearest 1,000. Training reward is deferred. The official FAQ also mentions a ceiling/tenpen condition without spelling out its threshold for this selected mode; verify applicability before adding a ceiling rule rather than guessing.

## 11. Simulator interface and external memory

Design a deterministic state-transition API given a state, a complete action or response set, and external RNG for new deals. Suggested interface (names are proposals, not existing code):

```cpp
// Separate bounded value types; no heap allocation in the hot path.
struct Action;          // kind, slot/tile/meld choice as needed
struct LegalActions;    // caller-owned bounded buffer
struct DecisionRequest; // game index, actor/respondent, phase, legal actions
struct ResponseSet;     // independently collected responses for one trigger
struct HandResult;      // type, winners, loser, payments, han/fu/yaku etc.
struct MatchResult;     // scores, final placement, adjusted score
struct EvalScratch;     // counts, base-5 indices, evaluation temporary data

// Conceptual operations:
// initialize_match(state, rng)
// start_hand(state, rng)
// enumerate_actions(const state, player, legal, scratch)
// apply_self_action(state, action, result, scratch)
// resolve_responses(state, responses, result, scratch)
// advance_automatic(state, rng, result, scratch)
// encode_observation(const state, player, legal, output, scratch)
```

Make action IDs unambiguous: distinguish hand-slot discard from extra-tile discard, riichi discard, chi sequence and red choice, pon red choice, all three kans, pass, ron, tsumo and nine-terminal abort. Return only legal actions. Identical normal copies can use one canonical slot; preserve red and tsumogiri choices. Use bounded stack/preallocated buffers and an explicit capacity proof for legal-action arrays; no `std::vector` growth or dynamic allocation per decision. No hidden information in public action lists. Do not expose a respondent's private action list or response to other players.

Atomic operations: after a self action, return the next stable phase or terminal result. During simultaneous response collection, do not mutate the authoritative state based on any individual response; once all required decisions are collected, process furiten/pass effects and winning/call priorities consistently, then commit. Automatic transitions, settlement and kan+replacement draw can be atomic; scoring emits a result before the next hand overwrites state. EndHand/EndGame transitions must not apply payments twice. External buffers can store in-flight responses while many games wait for batched neural network inference. The user accepts external RNG and temporary buffers; a stable state alone determines the remainder of the current hand given future actions, but future hands require RNG.

## 12. AI observation contract (not final neural architecture)

Never feed raw GameState bytes to the playing policy. Rotate player-indexed data relative to the observing player: `relative=(absolute+4-self)&3`, inverse `(relative+self)&3`. Preserve turn order, actual seat winds, round wind and original tie-break priority. All own-action and source-player outputs must map back consistently. Policy features should contain:

- Own concealed tiles and current extra tile if applicable; public melds of all players, public rivers, global chronological events, call/riichi/dora timing and tsumogiri.
- Visible dora indicators and derived bonus values, normalized tile counts and red-five flags; no future wall tiles or hidden ura indicators.
- Round/hand, honba, deposits, scores and relative score differences, seat/round-wind features, dealer position and yakuhai value per player/tile.
- Public turn/response context and own private status/legal actions, including own furiten. Never reveal opponents' concealed tiles, wait caches, private furiten or uncommitted responses. Opponent public concealed hand size is allowed.

Use tile-aligned features rather than numeric tile IDs as ordinal values: numbered suits grouped into 3 x 9 positions with feature channels; red five at rank 5 with a separate feature. Honor types handled separately, with explicit wind/dragon/yakuhai features. Consider shared suit weights and suit-permutation augmentation later. Provide both aggregated discards and chronological events. Observation layout, network architecture, objective and reward shaping remain future design tasks. Support an optional privileged critic during training via a separate full-state encoder; the actor must never receive hidden information even during training. Add tests that altering hidden information without changing a player's observation or legal moves does not alter that player's encoded observation.

## 13. Implementation sequence and acceptance criteria

Do not skip directly to GPU optimization or training. Build a correct reference path and verify equivalence of optimized paths.

Suggested repository organization: `include/mahjong/` public types and API; `src/` tile/wall, hand, history, evaluation, scoring, transitions, observation; `tests/` deterministic fixtures and randomized checks; `bench/` throughput benchmarks; CMake build. Choose a small, idiomatic C++23 layout if a different repository convention already exists. No dependencies beyond the standard library initially unless justified.

| Milestone | Deliverable and gate |
|---|---|
| 1 | Exact layout, masks, tile normalization, wall/deal generation, history codec, basic hand/meld helpers; compile size and offset assertions |
| 2 | Independent hand completion, structural waits, formal tenpai and shanten evaluator; compare optimized and reference versions |
| 3 | Turn transitions and legal action generation, discard/call/kan handling, riichi/furiten/ippatsu, history updates and cache invalidation |
| 4 | Full yaku/fu/han scoring and settlement, rare draw conditions, dealer continuation and match termination |
| 5 | Complete offline matches with random-legal or simple heuristic policies, observation encoder, batched external request/response API |
| 6 | End-to-end correctness tests, performance profiling, then measured optimizations and possible GPU simulator |

Minimum test coverage before claiming playable:

- Exhaustive valid/invalid tile IDs, red normalization, dora wrap cycles, all packed-field boundaries and fatal overflow. Check exact history opcode disjointness and encode/decode round trips, including every chi position and red choice.
- Wall/deal multiplicity, no duplicate tile ownership, total live/rinshan draws <=70, dead-wall shrink, no fifth replacement. Test copy/advance, all legal call types, every kan type and kakan upgrade with red involved.
- First-draw and post-call 13/14-logical-tile transitions, discarded held tile replacement, same-ID tsumogiri vs tedashi, meld source and order, kuikae, concealed kan not opening hand.
- Call priority, double/triple ron, unsuccessful response collection, robbed kakan, delayed dora and consecutive kans, ippatsu timing, riichi acceptance and deposit cancellation, temporary vs persistent and discard furiten (including claimed tiles), no-yaku waits, riichi kan wait preservation.
- Every yaku/scoring family, payment rounding, dealer and nondealer ron/tsumo, 4 fu double winds, seven pairs, limits, pao and multiple winners, honba/deposit rules, all five aborts, nagashi, formal-tenpai exhaustive draw, all-last, West extension, zero/bust, final ties and unclaimed sticks.
- Structural wait cache vs independent evaluator after every type of hand change. Randomly generated valid hands and legal matches; use sanitizers in development. Verify cache invalidation, bounds, logical hand sizes, normalized tile conservation, red conservation, and score conservation (`sum(scores) + 10*riichi_sticks == 1000` in 100-point units before final placement adjustment). Score conservation must account for terminal stick distribution and never apply uma/oka to in-game scores.
- Compare behavior to authoritative Tenhou rules and trustworthy fixture data; public logs, if used as test fixtures, are not a product replay feature. Do not declare full Tenhou compliance until discrepancies are resolved. The user deferred a dedicated debug-mode feature; inexpensive checked invariants and tests remain necessary for correctness.

## 14. Performance decisions and benchmark plan

The 320-byte state is a proposed baseline, not a proved speed optimum. At 10,000 concurrent matches its state storage is 3.2 MB; inference tensors, scratch and shared tables are additional. Measure with identical seeds, equivalent action policies, fixed workload and optimized builds. Report CPU/GPU hardware, compiler flags, warm-up, batch size, elapsed time and memory. Prioritize complete hanchans/sec, decisions/sec, observation encoding throughput and latency; microbenchmarks are diagnostic only.

Compare:

1. Byte-aligned wall (baseline) versus six-bit packed wall (saves 21 bytes). Evaluate full workloads, not just extraction instructions.
2. Wait-cache baseline versus no permanent cache, eager versus lazy refresh; optional cached tile counts/base-5 indices and discarded-type masks if scans are hot.
3. Hand evaluation table sizes/cache behavior, meld count scans versus extra cached fields, dora computation versus transient lookup table.
4. Chronological log decoding versus temporary aggregation. Preserve chronology even if a faster auxiliary representation is added.
5. Native alignment versus 64-byte alignment, array-of-structures versus structure-of-arrays batch representations, CPU multithreading and GPU simulation. Keep the logical state contract intact even if GPU execution uses a transposed batch layout.
6. End-to-end simulation with inference batching, including transfer and encoding costs. A GPU simulator may not outperform a CPU engine for branching control flow; do not assume either wins.

Any layout change must have a documented correctness/performance justification, updated size assertions and updated specification. Preserve the user's preference for throughput over compression. Do not expand the permanent baseline beyond the 320-byte budget without explicit approval. Shared tables and external batch/scratch buffers are permitted.

## 15. Handoff status and open verification items

Agreed design decisions: exclusive selected ruleset, throughput-first, fixed 320-byte budget, byte wall baseline, suit/rank tile IDs without physical copy identities, unsorted hands, embedded melds with compressed kans, shared actual extra tile, ordered compressed public history with tsumogiri, no replay, wait caching, external simultaneous responses and RNG, legal-action enforcement, player-relative observation and optional privileged critic. Rewards/training algorithms deferred.

The exact opcode and context-bit assignments above refine previously tentative fields; they are proposed implementation contracts, not measured optimizations. No simulator or scoring engine is implemented in this handoff. Particular areas requiring rule fixtures are exact remaining-turn riichi eligibility, furiten on structurally complete no-yaku waits and unusual formal tenpai, consecutive delayed kan-dora/ippatsu timing, abortive-draw precedence, nagashi and pao settlement, end-of-match ceiling applicability. If a required state cannot be derived, use reserved bits or documented external transient context; do not silently omit a rule to preserve the byte count.

Primary reference: https://tenhou.net/man/ (ranked four-player rules and scoring notes). English cross-reference: https://riichi.wiki/Tenhou_rules. Optional implementation references (not dependencies): https://github.com/Equim-chan/Mortal and https://github.com/Cryolite/nyanten. Use as comparison points for correctness and performance only.

**First Codex task:** Inspect the existing repository if there is one. Implement milestone 1 with tests and build instructions. Report actual `sizeof(GameState)`, alignment and offsets; then proceed through milestones in dependency order. Do not claim working full-game simulation until the rules and acceptance tests pass. Record changes to the specification as the implementation proves or disproves assumptions.
