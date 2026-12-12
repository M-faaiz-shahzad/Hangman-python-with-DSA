#!/usr/bin/env python3
"""
================================================================================
HANGMAN WITH SMART AI - Single-File Python Console Game (DSA Project)
================================================================================
Run:
    python hangman.py

Dependencies:
    None. Uses only the Python 3 standard library (random, sys, typing).
    The entire English dictionary is embedded inside this file.

Data Structures Used:
    1. Trie (Prefix Tree)
       - Each TrieNode stores child pointers in a Python dict (hash map):
         char -> TrieNode.
       - insert(word):        O(L) time, O(L) worst-case space
       - search(word):        O(L) time, O(1) space
       - starts_with(prefix): O(P + K) time (P = prefix len, K = subtree edges)
    2. Hash Map (dict)
       - Maps each candidate letter -> number of matching dictionary words
         containing that letter at least once (document-frequency scoring).
       - Lookup / increment:  O(1) average time
    3. Hash Set (set)
       - Tracks already-guessed letters and unique letters inside each word
         so repeated letters in a single word are not double-counted.
       - Membership test:     O(1) average time

Algorithms Used:
    1. Constraint-Based DFS with Branch Pruning
       - Walks the Trie up to depth L (secret word length).
       - If pattern[depth] is revealed, follows only that single edge.
       - If pattern[depth] is blank (None), skips every child edge whose
         letter was already guessed (Hangman guarantees revealed letters
         appear in all of their positions, so blanks cannot contain them).
       - Worst case: O(N * L), where N is the dictionary size; in practice
         pruning eliminates most branches after just 1-2 guesses.
    2. Greedy Maximum-Frequency Selection
       - Chooses the unguessed letter present in the highest number of
         surviving candidate words (ties broken alphabetically).
    3. English Frequency Fallback
       - If no embedded word matches the clues, falls back to standard
         English letter ordering: ETAOINSHRDLCUMWFGYPBVKJXQZ.
================================================================================
"""

import random
import sys
from typing import Dict, List, Optional, Set, Tuple

MAX_WRONG = 6
MIN_WORD_LEN = 3
MAX_WORD_LEN = 15
ENGLISH_FALLBACK = "etaoinshrdlcumwfgypbvkjxqz"

GALLOWS_STAGES = [
    "  +---+\n  |   |\n      |\n      |\n      |\n      |\n=========",
    "  +---+\n  |   |\n  O   |\n      |\n      |\n      |\n=========",
    "  +---+\n  |   |\n  O   |\n  |   |\n      |\n      |\n=========",
    "  +---+\n  |   |\n  O   |\n /|   |\n      |\n      |\n=========",
    "  +---+\n  |   |\n  O   |\n /|\\  |\n      |\n      |\n=========",
    "  +---+\n  |   |\n  O   |\n /|\\  |\n /    |\n      |\n=========",
    "  +---+\n  |   |\n  O   |\n /|\\  |\n / \\  |\n      |\n=========",
]


# ============================================================================
# 1. TRIE (PREFIX TREE)
# ============================================================================
class TrieNode:
    """Single node in the prefix tree; children are stored in a hash map."""

    __slots__ = ("children", "is_word")

    def __init__(self) -> None:
        self.children: Dict[str, "TrieNode"] = {}
        self.is_word: bool = False


class Trie:
    """Prefix tree supporting exact lookup, prefix search, and pruned DFS."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self.word_count = 0
        self.node_count = 1

    def insert(self, word: str) -> None:
        """Insert a lowercase word into the Trie in O(L) time."""
        node = self.root
        for ch in word:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = TrieNode()
                node.children[ch] = nxt
                self.node_count += 1
            node = nxt
        if not node.is_word:
            node.is_word = True
            self.word_count += 1

    def search(self, word: str) -> bool:
        """Return True if the exact word exists in the Trie. Time: O(L)."""
        node = self._walk(word)
        return node is not None and node.is_word

    def starts_with(self, prefix: str, limit: int = 25) -> Tuple[List[str], int]:
        """Return (up to `limit` matching words, total matches) for `prefix`."""
        start = self._walk(prefix)
        if start is None:
            return [], 0

        matches: List[str] = []
        total = 0

        def dfs(node: TrieNode, chars: List[str]) -> None:
            nonlocal total
            if node.is_word:
                total += 1
                if len(matches) < limit:
                    matches.append("".join(chars))
            for ch in sorted(node.children):
                chars.append(ch)
                dfs(node.children[ch], chars)
                chars.pop()

        dfs(start, list(prefix))
        return matches, total

    def query_pattern(
        self,
        pattern: List[Optional[str]],
        guessed: Set[str],
    ) -> Tuple[List[str], int]:
        """Find all words matching `pattern` while pruning invalid branches.

        - pattern[i] == 'a'  -> position i must equal 'a'.
        - pattern[i] is None -> position i may be any letter NOT in `guessed`.
        Returns (matching_words, trie_nodes_visited).
        """
        target_len = len(pattern)
        candidates: List[str] = []
        visited = 0
        path: List[str] = []

        def dfs(node: TrieNode, depth: int) -> None:
            nonlocal visited
            visited += 1
            if depth == target_len:
                if node.is_word:
                    candidates.append("".join(path))
                return

            fixed = pattern[depth]
            if fixed is not None:
                nxt = node.children.get(fixed)
                if nxt is not None:
                    path.append(fixed)
                    dfs(nxt, depth + 1)
                    path.pop()
            else:
                for ch, nxt in node.children.items():
                    if ch in guessed:
                        continue  # prune branch
                    path.append(ch)
                    dfs(nxt, depth + 1)
                    path.pop()

        dfs(self.root, 0)
        candidates.sort()
        return candidates, visited

    def _walk(self, text: str) -> Optional[TrieNode]:
        node = self.root
        for ch in text:
            node = node.children.get(ch)  # type: ignore[assignment]
            if node is None:
                return None
        return node


# ============================================================================
# 2. HASH-MAP LETTER FREQUENCY ANALYSIS (SMART AI)
# ============================================================================
def analyze_candidates(
    trie: Trie,
    pattern: List[Optional[str]],
    guessed: Set[str],
) -> Tuple[List[str], List[Tuple[str, int]], int, bool]:
    """Query the Trie and rank unguessed letters with a hash-map counter.

    Counts how many unique surviving candidate words contain each unguessed
    letter (maximizing the chance that the next guess hits at least once).
    Returns:
        candidates    - sorted list of matching words
        ranking       - list of (letter, score) sorted descending by score
        visited       - number of Trie nodes visited during DFS
        used_fallback - True if no embedded dictionary word matched
    """
    candidates, visited = trie.query_pattern(pattern, guessed)
    freq: Dict[str, int] = {}

    for word in candidates:
        for ch in set(word):
            if ch not in guessed:
                freq[ch] = freq.get(ch, 0) + 1

    used_fallback = len(candidates) == 0
    if used_fallback:
        for idx, ch in enumerate(ENGLISH_FALLBACK):
            if ch not in guessed:
                freq[ch] = len(ENGLISH_FALLBACK) - idx

    ranking = sorted(freq.items(), key=lambda item: (-item[1], item[0]))
    return candidates, ranking, visited, used_fallback


# ============================================================================
# 3. CONSOLE DISPLAY & INPUT HELPERS
# ============================================================================
def prompt_input(prompt: str) -> str:
    """Read trimmed lowercase input and exit cleanly on Ctrl+C / EOF."""
    try:
        return input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting. Goodbye!")
        sys.exit(0)


def format_pattern(pattern: List[Optional[str]], show_indices: bool = False) -> str:
    """Render blanks/letters, optionally with aligned 1-based slot numbers."""
    wide = show_indices and len(pattern) >= 10
    width = 3 if wide else 2
    letters = "".join(f"{(ch or '_').upper():<{width}}" for ch in pattern).rstrip()
    if not show_indices:
        return letters
    indices = "".join(f"{i:<{width}}" for i in range(1, len(pattern) + 1)).rstrip()
    return f"{letters}\n  Slots: {indices}"


def format_bar(value: int, maximum: int, width: int = 20) -> str:
    """Build an ASCII progress bar for letter frequency."""
    filled = max(1, round(width * value / maximum))
    return "#" * filled


def print_ai_brain(
    trie: Trie,
    pattern: List[Optional[str]],
    guessed: Set[str],
    top_n: int = 6,
) -> Optional[str]:
    """Print live Trie pruning stats and hash-map letter rankings."""
    candidates, ranking, visited, used_fallback = analyze_candidates(
        trie, pattern, guessed
    )
    pruned_pct = max(0.0, 100.0 * (1.0 - visited / trie.node_count))
    print(
        f"\n  [AI BRAIN] candidates: {len(candidates)} | "
        f"visited: {visited}/{trie.node_count} nodes ({pruned_pct:.1f}% pruned)"
    )

    if used_fallback:
        print("  (No dictionary word matches - using English letter frequency fallback)")

    if ranking:
        top_score = ranking[0][1]
        for ch, score in ranking[:top_n]:
            bar = format_bar(score, top_score)
            suffix = "" if used_fallback else f" {round(100 * score / len(candidates)):3d}% ({score})"
            print(f"    {ch.upper()}  {bar:<20}{suffix}")

    if 0 < len(candidates) <= 10:
        print(f"  Remaining words: {', '.join(candidates)}")

    print()
    return ranking[0][0] if ranking else None


def is_ascii_letter(text: str) -> bool:
    return len(text) == 1 and "a" <= text <= "z"


# ============================================================================
# 4. GAME MODE 1 - YOU GUESS THE COMPUTER'S WORD
# ============================================================================
def play_human_guesses(trie: Trie, words: List[str]) -> None:
    pool = [w for w in words if len(w) >= 4]
    secret = random.choice(pool)
    guessed: Set[str] = set()
    wrong = 0
    hints_used = 0

    print(
        f"\nPicked a {len(secret)}-letter word. "
        "Enter a letter (a-z), 'hint', or 'quit'."
    )

    while True:
        pattern: List[Optional[str]] = [
            ch if ch in guessed else None for ch in secret
        ]
        wrong_letters = sorted(ch.upper() for ch in guessed if ch not in secret)

        print(f"\n{GALLOWS_STAGES[wrong]}")
        print(f"\n  Word:  {format_pattern(pattern)}")
        print(
            f"  Wrong: {' '.join(wrong_letters) if wrong_letters else '-'}   "
            f"({wrong}/{MAX_WRONG})"
        )

        if all(ch is not None for ch in pattern):
            print(f"\n*** YOU WIN! Word: {secret.upper()} | Hints used: {hints_used} ***")
            return
        if wrong >= MAX_WRONG:
            print(f"\n*** GAME OVER! The word was: {secret.upper()} ***")
            return

        guess = prompt_input("\nYour guess > ")
        if guess == "quit":
            print(f"Round ended. The word was: {secret.upper()}")
            return
        if guess == "hint":
            hints_used += 1
            best = print_ai_brain(trie, pattern, guessed)
            if best is not None:
                print(f"  AI suggests: {best.upper()}")
        elif not is_ascii_letter(guess):
            print("  Please enter a single English letter (a-z).")
        elif guess in guessed:
            print(f"  You already guessed '{guess.upper()}'.")
        else:
            guessed.add(guess)
            if guess in secret:
                count = secret.count(guess)
                plural = "time" if count == 1 else "times"
                print(f"  Hit! '{guess.upper()}' appears {count} {plural}.")
            else:
                wrong += 1
                print(f"  Miss! '{guess.upper()}' is not in the word.")


# ============================================================================
# 5. GAME MODE 2 - AI GUESSES YOUR SECRET WORD
# ============================================================================
def play_ai_guesses(trie: Trie) -> None:
    print(
        f"\nThink of an English word ({MIN_WORD_LEN}-{MAX_WORD_LEN} letters). "
        "Type 'quit' at any prompt to return to the menu."
    )

    while True:
        raw_len = prompt_input(f"Word length ({MIN_WORD_LEN}-{MAX_WORD_LEN}) > ")
        if raw_len == "quit":
            return
        if raw_len.isdigit() and MIN_WORD_LEN <= int(raw_len) <= MAX_WORD_LEN:
            length = int(raw_len)
            break
        print(f"  Enter a number between {MIN_WORD_LEN} and {MAX_WORD_LEN}.")

    pattern: List[Optional[str]] = [None] * length
    guessed: Set[str] = set()
    wrong = 0

    while True:
        print(f"\n{GALLOWS_STAGES[wrong]}")
        print(
            f"\n  Word:  {format_pattern(pattern, show_indices=True)}"
            f"\n  AI mistakes: {wrong}/{MAX_WRONG}"
        )

        if all(ch is not None for ch in pattern):
            solved = "".join(ch for ch in pattern if ch is not None).upper()
            print(f"\n*** AI WINS! Guessed '{solved}' with {wrong} mistake(s). ***")
            return
        if wrong >= MAX_WRONG:
            print("\n*** YOU WIN! You stumped the AI. ***")
            return

        letter = print_ai_brain(trie, pattern, guessed)
        if letter is None:
            print("\n*** AI ran out of letters - you win! ***")
            return

        while True:
            raw_pos = prompt_input(
                f"Positions of '{letter.upper()}' (e.g. '1 4'), ENTER if none, or 'quit' > "
            )
            if raw_pos == "quit":
                return
            tokens = raw_pos.replace(",", " ").split()
            if any(not tok.isdigit() for tok in tokens):
                print("  Enter 1-based slot numbers separated by spaces, or press ENTER.")
                continue
            positions = sorted({int(tok) for tok in tokens})
            if all(1 <= p <= length and pattern[p - 1] is None for p in positions):
                break
            print(f"  Each position must be an empty slot between 1 and {length}.")

        guessed.add(letter)
        if positions:
            for p in positions:
                pattern[p - 1] = letter
        else:
            wrong += 1


# ============================================================================
# 6. TRIE PREFIX & WORD LOOKUP DEMO (DSA INSPECTION)
# ============================================================================
def inspect_trie(trie: Trie) -> None:
    print("\nTrie Inspector - type a prefix to autocomplete, or ENTER to go back.")
    while True:
        query = prompt_input("Prefix > ")
        if not query:
            return
        if not all("a" <= ch <= "z" for ch in query):
            print("  Letters a-z only.")
            continue
        exact = trie.search(query)
        matches, total = trie.starts_with(query, limit=25)
        print(f"  Exact word match : {'YES' if exact else 'NO'}")
        print(f"  Words with prefix: {total}")
        if matches:
            shown = ", ".join(matches)
            extra = f" ... (+{total - len(matches)} more)" if total > len(matches) else ""
            print(f"  Matches          : {shown}{extra}")
        print()


# ============================================================================
# 7. AI SELF-TEST BENCHMARK
# ============================================================================
def run_self_test(trie: Trie, words: List[str]) -> None:
    raw = prompt_input(
        f"\nHow many games? (ENTER for 200, or 'all' for {len(words)}) > "
    )
    if raw == "":
        sample = [random.choice(words) for _ in range(200)]
    elif raw == "all":
        sample = list(words)
    elif raw.isdigit() and 1 <= int(raw) <= 5000:
        sample = [random.choice(words) for _ in range(int(raw))]
    else:
        print("  Invalid count. Returning to menu.")
        return

    rounds = len(sample)
    wins = 0
    total_wrong = 0
    total_guesses = 0
    total_visited = 0

    for secret in sample:
        pattern: List[Optional[str]] = [None] * len(secret)
        guessed: Set[str] = set()
        wrong = 0

        while wrong < MAX_WRONG and not all(ch is not None for ch in pattern):
            _, ranking, visited, _ = analyze_candidates(trie, pattern, guessed)
            total_visited += visited
            if not ranking:
                break
            letter = ranking[0][0]
            guessed.add(letter)
            total_guesses += 1
            if letter in secret:
                for idx, ch in enumerate(secret):
                    if ch == letter:
                        pattern[idx] = letter
            else:
                wrong += 1

        if all(ch is not None for ch in pattern):
            wins += 1
        total_wrong += wrong

    avg_visited = total_visited / total_guesses if total_guesses else 0.0
    avg_pruned = max(0.0, 100.0 * (1.0 - avg_visited / trie.node_count))

    print(f"\n  Games played           : {rounds}")
    print(f"  AI wins                : {wins} ({100.0 * wins / rounds:.1f}%)")
    print(f"  Avg mistakes / game    : {total_wrong / rounds:.2f}")
    print(f"  Avg guesses / game     : {total_guesses / rounds:.2f}")
    print(
        f"  Avg Trie nodes visited : {avg_visited:.0f} / {trie.node_count} "
        f"({avg_pruned:.1f}% pruned per turn)"
    )


# ============================================================================
# 8. ALGORITHM & COMPLEXITY GUIDE
# ============================================================================
def print_explanation(trie: Trie) -> None:
    print(
        f"""
HOW THE AI WORKS (DSA SUMMARY)
------------------------------
1. Trie (Prefix Tree)
   All {trie.word_count} dictionary words are compressed into {trie.node_count} Trie nodes.
   Shared prefixes (e.g. 'prog' in 'program') reuse the same path.
   Each node holds its outgoing edges in a hash map (Python dict).
     - Insert word  : O(L)
     - Exact search : O(L)

2. Pruned Depth-First Search (Pattern Query)
   On each turn, DFS traverses only to depth L (the secret word length):
     - Revealed slot -> follow exactly 1 edge in O(1).
     - Blank slot    -> skip any edge already in the guessed set (pruning).

3. Hash-Map Frequency Analysis
   For each surviving candidate word, take set(word) so duplicate letters
   count once per word, then increment freq[letter] in a dict (O(1) avg).
   The AI greedily guesses the letter appearing in the most candidates.

4. Fallback Heuristic
   If a word is outside the embedded dictionary (0 candidates), the AI
   switches to standard English letter order: {ENGLISH_FALLBACK.upper()}.
"""
    )


# ============================================================================
# 9. EMBEDDED DICTIONARY & ENTRY POINT
# ============================================================================
def load_dictionary() -> Tuple[Trie, List[str]]:
    words = sorted(
        {
            w.lower()
            for w in RAW_WORDS.split()
            if len(w) >= MIN_WORD_LEN and all("a" <= ch <= "z" for ch in w.lower())
        }
    )
    trie = Trie()
    for word in words:
        trie.insert(word)
    return trie, words


def main() -> None:
    trie, words = load_dictionary()
    print("=" * 50)
    print("   H A N G M A N   A I   (Trie + Hash Map)")
    print(f"   {trie.word_count} embedded words | {trie.node_count} Trie nodes")
    print("=" * 50)

    while True:
        print(
            "\n  1) You guess the AI's word"
            "\n  2) AI guesses YOUR secret word"
            "\n  3) Trie prefix & word lookup demo"
            "\n  4) AI self-test benchmark"
            "\n  5) How the AI works (DSA & Big-O)"
            "\n  6) Quit"
        )
        choice = prompt_input("\nChoose (1-6) > ")
        if choice == "1":
            play_human_guesses(trie, words)
        elif choice == "2":
            play_ai_guesses(trie)
        elif choice == "3":
            inspect_trie(trie)
        elif choice == "4":
            run_self_test(trie, words)
        elif choice == "5":
            print_explanation(trie)
        elif choice in ("6", "q", "quit", "exit"):
            print("Thanks for playing!")
            return
        else:
            print("  Please choose a number from 1 to 6.")


RAW_WORDS = """
able about above absent absorb abstract accept access accident account accurate achieve
acid acoustic acquire across action active actor actual adapt address adjust admire adult
advance advice afford afraid again agent agree ahead airport alarm album alert algorithm
alien alive allow almost alone alpha already always amazing anchor ancient angle angry
animal ankle announce annual another answer anxious apple april arch arctic area argue
armor army around arrange array arrive arrow artist ask aspect assist athlete atom attack
attend attitude attract auction august aunt author autumn average avocado avoid awake
aware awesome awful awkward backpack bacon badge baggage balance balcony ball bamboo
banana banner barely bargain barrel basic basket battle beach beauty because become
bedroom beef before begin behave behind believe below bench benefit better between beyond
bicycle binary bishop bitter blanket blast bleak blend bless blind blood blossom blouse
blue board boat body boil bonus book boolean border borrow bottle bottom bounce brain
branch brave bread breadth breeze brick bridge brief bright bring broken bronze brother
brown brush bubble buddy budget buffalo build bullet bundle burden burger burst business
butter button buyer cabbage cabin cable cactus cage camera camp canal cancel candy cannon
canvas canyon capable capital captain carbon card cargo carpet carry castle casual catalog
catch category cattle caught cause caution cave ceiling celery cement census century
cereal certain chair chalk champion change chaos chapter charge chase cheap check cheese
chef cherry chest chicken chief child chimney choice choose chronic chuckle circle citizen
city civil claim clap clarify claw clay clean clerk clever click client cliff climb clinic
clock close cloth cloud clown club clump cluster clutch coach coast coconut code coffee
coil color column combine comfort comic common company compiler computer concert conduct
confirm congress connect consider console control convince cook cool copper copy coral
core corn correct cost cotton couch counter country couple course cousin cover coyote
crack cradle craft cram crane crash crater crawl crazy cream credit creek crew cricket
crime crisp critic crop cross crouch crowd crucial cruel cruise crumble crunch crush cry
crystal cube culture cup cupboard curious current curtain curve cushion custom cute cycle
damage damp dance danger daring dash database daughter dawn debate debris debug decade
december decide decline decorate decrease deer defense define defy degree delay deliver
demand demise denial dentist deny depart depend deposit depth deputy derive describe
desert design desk despair destroy detail detect develop device devote diagram dial
diamond diary dice dictionary diesel diet differ digital dignity dilemma dinner dinosaur
direct dirt disagree discover disease dish dismiss disorder display distance divert divide
divorce dizzy doctor document dolphin domain donate donkey donor door dose double dove
draft dragon drama drastic draw dream dress drift drill drink drip drive drop drum dry
duck dumb dune during dust dutch duty dwarf dynamic eager eagle early earn earth easily
east easy echo ecology economy edge edit educate effort eight either elbow elder electric
elegant element elephant elevator elite else embark embody embrace emerge emotion employ
empower empty enable enact endless endorse enemy energy enforce engage engine enhance
enjoy enlist enqueue enough enrich enroll ensure enter entire entry envelope episode
equal equip erase erode erosion error erupt escape essay essence estate eternal ethics
evidence evil evoke evolve exact example excess exchange excite exclude excuse execute
exercise exhaust exhibit exile exist exit exotic expand expect expire explain expose
express extend extra eyebrow fabric face faculty fade faint faith fall false fame family
famous fancy fantasy farm fashion fatal father fatigue fault favorite feature february
federal fence festival fetch fever fiber fibonacci fiction field figure file film filter
final find fine finger finish fire firm first fiscal fish fitness flag flame flash flat
flavor flee flight flip float flock floor flower fluid flush flute foam focus fog foil
fold follow food foot force forest forget fork fortune forum forward fossil foster found
fox fragile frame frequent fresh friend fringe frog front frost frown frozen fruit fuel
fun function funny furnace fury future gadget gain galaxy gallery game gap garage garbage
garden garlic garment gasp gate gather gauge gaze general genius genre gentle genuine
gesture ghost giant gift giggle ginger giraffe girl give glad glance glare glass glide
glimpse globe gloom glory glove glow glue goat goddess gold good goose gorilla gospel
gossip govern gown grab grace grain grant grape graph grass gravity great greedy green
grid grief grit grocery group grow grunt guard guess guide guilt guitar gun gym habit hair
half hammer hamster hand hangman happy harbor hard harsh harvest hash hashmap hat have
hawk hazard head health heap heart heavy hedgehog height hello helmet help hen hero hidden
high hill hint hip hire history hobby hockey hold hole holiday hollow home honey hood hope
horn horror horse hospital host hotel hour hover hub huge human humble humor hundred
hungry hunt hurdle hurry hurt husband hybrid ice icon idea identify idle ignore ill
illegal illness image imitate immense immune impact impose improve impulse inch include
income increase index indicate indoor industry infant inflict inform inhale inherit
initial inject injury inmate inner innocent input inquiry insane insect inside inspire
install intact integer interest into invest invite involve iron island isolate issue item
iteration ivory jacket jaguar jar jazz jealous jeans jelly jewel job join joke journey joy
judge juice jump jungle junior junk just kangaroo keen keep ketchup key keyboard kick kid
kidney kind kingdom kiss kit kitchen kite kitten kiwi knee knife knock know lab label
labor ladder lady lake lamp language laptop large later latin laugh laundry lava law lawn
lawsuit layer lazy leader leaf learn leave lecture left leg legal legend leisure lemon
lend length lens leopard lesson letter level liar liberty library license life lift light
like limb limit linear link linked lion liquid list little live lizard load loan lobster
local lock logic lonely long loop lottery loud lounge love loyal lucky luggage lumber
lunar lunch luxury lyrics machine mad magic magnet maid mail main major make mammal man
manage mandate mango mansion manual maple marble march margin marine market marriage
mask mass master match material math matrix matter maximum maze meadow mean measure meat
mechanic medal media melody melt member memory mention menu mercy merge merit merry mesh
message metal method middle midnight milk million mimic mind minimum minor minute
miracle mirror misery miss mistake mix mixed mixture mobile model modify module mom
moment monitor monkey monster month moon moral more morning mosquito mother motion motor
mountain mouse move movie much muffin mule multiply muscle museum mushroom music must
mutual myself mystery myth naive name napkin narrow nasty nation nature near neck need
negative neglect neither nephew nerve nest net network neutral never news next nice
night noble noise nominee noodle normal north nose notable note nothing notice novel now
nuclear number nurse nut oak obey object oblige obscure observe obtain obvious occur ocean
october odor off offer office often oil okay old olive olympic omit once one onion online
only open opera opinion oppose option orange orbit orchard order ordinary organ orient
original orphan ostrich other outdoor outer output outside oval oven over own owner oxygen
oyster ozone pact paddle page pair palace palm panda panel panic panther paper parade
parent park parrot party pass patch path patient patrol pattern pause pave payment peace
peanut pear peasant pelican pen penalty pencil people pepper perfect permit person pet
phone photo phrase physical piano picnic picture piece pig pigeon pill pilot pink pioneer
pipe pistol pitch pizza place planet plastic plate play please pledge pluck plug plunge
poem poet point pointer polar pole police pond pony pool popular portion position
possible post potato pottery poverty powder power practice praise predict prefer prefix
prepare present pretty prevent price pride primary print priority prison private prize
problem process produce profit program project promote proof property prosper protect
proud provide pruning public pudding pull pulp pulse pumpkin punch pupil puppy purchase
purity purpose purse push put puzzle pyramid python quality quantum quarter question queue
quick quit quiz quote rabbit raccoon race rack radar radio rail rain raise rally ramp
ranch random range rapid rare rate rather raven raw razor ready real reason rebel rebuild
recall receive recipe record recursion recycle reduce reflect reform refuse region regret
regular reject relax release relief rely remain remember remind remove render renew rent
reopen repair repeat replace report require rescue resemble resist resource response
result retire retreat return reunion reveal review reward rhythm rib ribbon rice rich ride
ridge rifle right rigid ring riot ripple risk ritual rival river road roast robot robust
rocket romance roof rookie room rose rotate rough round route royal rubber rude rug rule
run runtime runway rural sad saddle sadness safe sail salad salmon salon salt salute same
sample sand satisfy sauce sausage save say scale scan scare scatter scene scheme school
science scissors scorpion scout scrap screen script scrub sea search season seat second
secret section security seed seek segment select sell seminar senior sense sentence
series server service session settle setup seven shadow shaft shallow share shed shell
sheriff shield shift shine ship shiver shock shoe shoot shop short shoulder shove shrimp
shrug shuffle shy sibling sick side siege sight sign silent silk silly silver similar
simple since sing siren sister situate six size skate sketch ski skill skin skirt skull
slab slam sleep slender slice slide slight slim slogan slot slow slush small smart smile
smoke smooth snack snake snap sniff snow soap soccer social sock socket soda soft solar
soldier solid solution solve someone song soon sorry sort sorting soul sound soup source
south space spare spatial spawn speak special speed spell spend sphere spice spider
spike spin spirit split spoil sponsor spoon sport spot spray spread spring spy square
squeeze squirrel stable stadium stack staff stage stairs stamp stand start state stay
steak steel stem step stereo stick still sting stock stomach stone stool story stove
strategy street strike string strong struggle student stuff stumble style subject submit
subway success such sudden suffer sugar suggest suit summer sun sunny sunset super supply
supreme sure surface surge surprise surround survey suspect sustain swallow swamp swap
swarm swear sweet swift swim swing switch sword symbol symptom syntax syrup system table
tackle tag tail talent talk tank tape target task taste tattoo taxi teach team tell ten
tenant tennis tent term terminal test text thank that theme then theory there they thing
this thought three thrive throw thumb thunder ticket tide tiger tilt timber time tiny tip
tired tissue title toast tobacco today toddler toe together toilet token tomato tomorrow
tone tongue tonight tool tooth top topic topple torch tornado tortoise toss total tourist
toward tower town toy track trade traffic tragic train transfer trap trash travel traversal
tray treat tree trend trial tribe trick trie trigger trim trip trophy trouble truck true
truly trumpet trust truth try tube tuition tumble tuna tunnel tuple turkey turn turtle
twelve twenty twice twin twist two type typical ugly umbrella unable unaware uncle uncover
under undo unfair unfold unhappy uniform unique unit universe unknown unlock until unusual
unveil update upgrade uphold upon upper upset urban urge usage use used useful useless
usual utility vacant vacuum vague valid valley valve van vanish vapor variable various
vast vault vector vehicle velvet vendor venture venue verb verify version vertex very
vessel veteran viable vibrant vicious victory video view village vintage violin virtual
virus visa visit visual vital vivid vocal voice void volcano volume vote voyage wage
wagon wait walk wall walnut want warfare warm warrior wash wasp waste water wave way
wealth weapon wear weasel weather web wedding weekend weird welcome west wet whale what
wheat wheel when where whip whisper wide width wife wild will win window wine wing wink
winner winter wire wisdom wise wish witness wolf woman wonder wood wool word work world
worry worth wrap wreck wrestle wrist write wrong yard year yellow you young youth zebra
zero zone zoo
"""


if __name__ == "__main__":
    main()
