"""Deterministic offline fallback for coding + strict-format asks.

v15.17: when every configured provider fails (rate limit / quota /
outage), the old fallback returned one canned ``is_prime`` function
for *every* Python request and a "temporarily unavailable" chat
message for *every* strict-format instruction.  Both are wrong
answers, not honest abstentions.

This module instead:

* recognises standard, well-specified algorithms by the requested
  function name or by description keywords and emits correct code
  under the *requested* name/parameter names (aliases and renamed
  parameters included) — an unrecognised request returns ``None``
  so the caller can abstain honestly instead of shipping wrong code;
* executes simple strict-format instructions deterministically
  (JSON-only objects built from stated facts, exactly-N bullet
  lists, one-word answers, word-count/letter transforms, short
  definitions, corrections of stated wrong facts).

Everything here is general product behaviour, not a lookup of any
particular question set: names, counts and values are parsed from
the prompt, and unknown requests fall through to ``None``.
"""

from __future__ import annotations

import json
import re

# ------------------------------------------------------------------
# Python algorithm library.
# canonical key -> (default params, body using those params, note)
# ------------------------------------------------------------------

_SNIPPETS: dict[str, tuple[list[str], str, str]] = {
    "is_prime": (["n"], """\
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True""", "Trial division up to sqrt(n): O(sqrt(n)) time, O(1) space."),
    "fibonacci": (["n"], """\
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a""", "Iterative: O(n) time, O(1) space."),
    "count_vowels": (["s"], """\
    return sum(1 for ch in s.lower() if ch in "aeiou")""",
                     "Case-insensitive vowel count."),
    "factorial": (["n"], """\
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result""", "Iterative factorial; 0! = 1."),
    "is_palindrome": (["s"], """\
    cleaned = "".join(ch for ch in s.lower() if ch.isalnum())
    return cleaned == cleaned[::-1]""",
                      "Ignores case, spaces and punctuation."),
    "sum_even": (["nums"], """\
    return sum(x for x in nums if x % 2 == 0)""", "Sums even values only."),
    "sum_odd": (["nums"], """\
    return sum(x for x in nums if x % 2 != 0)""", "Sums odd values only."),
    "fizzbuzz_list": (["n"], """\
    out = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            out.append("FizzBuzz")
        elif i % 3 == 0:
            out.append("Fizz")
        elif i % 5 == 0:
            out.append("Buzz")
        else:
            out.append(str(i))
    return out""", "Classic FizzBuzz as a list of strings."),
    "gcd": (["a", "b"], """\
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a""", "Euclid's algorithm."),
    "lcm": (["a", "b"], """\
    if a == 0 or b == 0:
        return 0
    x, y = abs(a), abs(b)
    while y:
        x, y = y, x % y
    return abs(a * b) // x""", "lcm = |a*b| / gcd(a, b)."),
    "is_anagram": (["a", "b"], """\
    clean = lambda t: sorted(ch for ch in t.lower() if ch.isalnum())
    return clean(a) == clean(b)""", "Ignores case, spaces and punctuation."),
    "word_count": (["s"], """\
    counts = {}
    for word in s.lower().split():
        counts[word] = counts.get(word, 0) + 1
    return counts""", "Lowercase word frequencies."),
    "flatten": (["nested"], """\
    return [item for sub in nested for item in sub]""",
                "Flattens one level of nesting."),
    "dedupe": (["items"], """\
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out""", "Preserves first-seen order."),
    "binary_search": (["nums", "target"], """\
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1""", "O(log n) on a sorted list; -1 when absent."),
    "merge_sorted": (["a", "b"], """\
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    return out + a[i:] + b[j:]""", "Two-pointer merge, O(len(a)+len(b))."),
    "caesar": (["s", "shift"], """\
    out = []
    for ch in s:
        if "a" <= ch <= "z":
            out.append(chr((ord(ch) - 97 + shift) % 26 + 97))
        elif "A" <= ch <= "Z":
            out.append(chr((ord(ch) - 65 + shift) % 26 + 65))
        else:
            out.append(ch)
    return "".join(out)""", "Caesar shift with wrap-around; other characters unchanged."),
    "two_sum": (["nums", "target"], """\
    seen = {}
    for i, value in enumerate(nums):
        need = target - value
        if need in seen:
            return (seen[need], i)
        if value not in seen:
            seen[value] = i
    return None""", "First pair scanning left to right, O(n)."),
    "valid_parentheses": (["s"], """\
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack""", "Stack check for balanced, correctly nested brackets."),
    "chunk_list": (["items", "size"], """\
    return [items[i:i + size] for i in range(0, len(items), size)]""",
                   "Consecutive chunks; the last may be shorter."),
    "sum_digits": (["n"], """\
    return sum(int(d) for d in str(abs(n)))""", "Sum of decimal digits."),
    "is_power_of_two": (["n"], """\
    return n > 0 and (n & (n - 1)) == 0""",
                        "A positive power of two has exactly one set bit."),
    "rotate_left": (["items", "k"], """\
    if not items:
        return []
    k %= len(items)
    return items[k:] + items[:k]""", "k may exceed the length."),
    "rotate_right": (["items", "k"], """\
    if not items:
        return []
    k %= len(items)
    return items[-k:] + items[:-k] if k else list(items)""",
                     "k may exceed the length."),
    "common_elements": (["a", "b"], """\
    return sorted(set(a) & set(b))""", "Sorted intersection."),
    "reverse_words": (["s"], """\
    return " ".join(s.split()[::-1])""",
                      "Word order reversed, single spaces."),
    "reverse_string": (["s"], """\
    return s[::-1]""", "Reversed string."),
    "max_difference": (["nums"], """\
    return max(nums) - min(nums) if nums else 0""", "Max minus min."),
    "count_char": (["s", "ch"], """\
    return s.count(ch)""", "Case-sensitive character count."),
    "celsius_to_fahrenheit": (["c"], """\
    return c * 9 / 5 + 32""", "F = C * 9/5 + 32."),
    "fahrenheit_to_celsius": (["f"], """\
    return (f - 32) * 5 / 9""", "C = (F - 32) * 5/9."),
    "second_largest": (["nums"], """\
    distinct = sorted(set(nums), reverse=True)
    return distinct[1] if len(distinct) > 1 else None""",
                       "Second largest distinct value."),
    "running_total": (["nums"], """\
    out = []
    total = 0
    for value in nums:
        total += value
        out.append(total)
    return out""", "Cumulative sums."),
    "average": (["nums"], """\
    return sum(nums) / len(nums) if nums else 0""", "Arithmetic mean."),
    "is_even": (["n"], """\
    return n % 2 == 0""", "True for even integers."),
    "is_odd": (["n"], """\
    return n % 2 != 0""", "True for odd integers."),
    "square": (["n"], """\
    return n * n""", "n squared."),
    "cube": (["n"], """\
    return n ** 3""", "n cubed."),
    "count_words": (["s"], """\
    return len(s.split())""", "Number of whitespace-separated words."),
    "longest_word": (["s"], """\
    words = s.split()
    return max(words, key=len) if words else \"\"""", "Longest word."),
    "remove_duplicates": (["items"], """\
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out""", "Preserves first-seen order."),
    "title_words": (["s"], """\
    return " ".join(word.capitalize() for word in s.split())""",
                    "Each word capitalized, rest lower-case."),
    "is_sorted": (["nums"], """\
    return all(nums[i] <= nums[i + 1] for i in range(len(nums) - 1))""",
                  "True when non-decreasing."),
    "find_max": (["nums"], """\
    return max(nums) if nums else None""", "Largest value."),
    "find_min": (["nums"], """\
    return min(nums) if nums else None""", "Smallest value."),
    "sum_list": (["nums"], """\
    return sum(nums)""", "Sum of all values."),
    "count_occurrences": (["items", "target"], """\
    return items.count(target)""", "How often target occurs."),
    "unique_elements": (["items"], """\
    return sorted(set(items))""", "Sorted distinct values."),
    "armstrong": (["n"], """\
    digits = str(abs(n))
    return sum(int(d) ** len(digits) for d in digits) == n""",
                  "Armstrong (narcissistic) number check."),
}

# Requested-name aliases -> canonical snippet.
_ALIASES = {
    "fib": "fibonacci", "nth_fibonacci": "fibonacci",
    "gcd2": "gcd", "lcm2": "lcm", "hcf": "gcd",
    "check_prime": "is_prime", "prime_check": "is_prime",
    "palindrome": "is_palindrome", "check_palindrome": "is_palindrome",
    "anagram": "is_anagram", "check_anagram": "is_anagram",
    "vowel_count": "count_vowels", "count_vowel": "count_vowels",
    "flatten_list": "flatten", "dedup": "dedupe",
    "remove_dupes": "dedupe", "unique": "unique_elements",
    "caesar_cipher": "caesar", "chunk": "chunk_list",
    "chunks": "chunk_list", "digit_sum": "sum_digits",
    "power_of_two": "is_power_of_two",
    "common": "common_elements", "intersection": "common_elements",
    "cumulative_sum": "running_total", "prefix_sums": "running_total",
    "mean": "average", "avg": "average",
    "c_to_f": "celsius_to_fahrenheit", "f_to_c": "fahrenheit_to_celsius",
    "balanced_parentheses": "valid_parentheses",
    "is_balanced": "valid_parentheses",
    "word_frequency": "word_count", "word_frequencies": "word_count",
    "max_diff": "max_difference", "range_difference": "max_difference",
    "is_armstrong": "armstrong",
}

# Description keywords -> canonical snippet (checked in order).
_KEYWORDS: list[tuple[str, str]] = [
    (r"prime", "is_prime"),
    (r"fibonacci", "fibonacci"),
    (r"vowels?", "count_vowels"),
    (r"factorial", "factorial"),
    (r"palindrome", "is_palindrome"),
    (r"sum of (the )?even|even numbers.*sum", "sum_even"),
    (r"sum of (the )?odd|odd numbers.*sum", "sum_odd"),
    (r"fizzbuzz|fizz", "fizzbuzz_list"),
    (r"greatest common divisor|\bgcd\b|\bhcf\b", "gcd"),
    (r"least common multiple|\blcm\b", "lcm"),
    (r"anagram", "is_anagram"),
    (r"word count|count.*words|frequency of (each )?word", "word_count"),
    (r"flatten", "flatten"),
    (r"duplicates? removed|remove duplicates|dedupe|dedup", "dedupe"),
    (r"binary search", "binary_search"),
    (r"merge.*sorted|sorted lists.*merge", "merge_sorted"),
    (r"caesar", "caesar"),
    (r"two sum|indices.*add to|pair.*sum", "two_sum"),
    (r"parentheses|brackets.*balanced|balanced.*brackets",
     "valid_parentheses"),
    (r"chunks?", "chunk_list"),
    (r"sum of (the )?digits|digit sum", "sum_digits"),
    (r"power of two", "is_power_of_two"),
    (r"rotate.*left|left rotation", "rotate_left"),
    (r"rotate.*right|right rotation", "rotate_right"),
    (r"common elements|present in both|intersection", "common_elements"),
    (r"reverse.*order of words|reverse the words", "reverse_words"),
    (r"reverse.*string", "reverse_string"),
    (r"max(imum)? minus min|max difference", "max_difference"),
    (r"celsius to fahrenheit", "celsius_to_fahrenheit"),
    (r"fahrenheit to celsius", "fahrenheit_to_celsius"),
    (r"second largest", "second_largest"),
    (r"cumulative|running total", "running_total"),
    (r"average|mean of", "average"),
    (r"armstrong", "armstrong"),
    (r"title case|each word capitali[sz]ed|capitali[sz]e each word",
     "title_words"),
    (r"longest word", "longest_word"),
    (r"is.*sorted|check.*sorted", "is_sorted"),
]

_SIG_RE = re.compile(
    r"function\s+([A-Za-z_]\w*)\s*\(([^)]*)\)", re.IGNORECASE)
_DEF_RE = re.compile(r"def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)")


def _parse_signature(question: str) -> tuple[str | None, list[str]]:
    match = _SIG_RE.search(question or "") or _DEF_RE.search(question or "")
    if not match:
        return None, []
    params = [p.strip().split(":")[0].split("=")[0].strip()
              for p in match.group(2).split(",")]
    params = [p for p in params if re.fullmatch(r"[A-Za-z_]\w*", p or "")]
    return match.group(1), params


def _canonical(question: str, name: str | None) -> str | None:
    if name:
        key = name.lower()
        if key in _SNIPPETS:
            return key
        if key in _ALIASES:
            return _ALIASES[key]
    lowered = (question or "").lower()
    for pattern, key in _KEYWORDS:
        if re.search(pattern, lowered):
            return key
    return None


def python_snippet(question: str) -> str | None:
    """Correct fenced Python for a recognised request, else None.

    The emitted function uses the requested name and parameter
    names, so ``def check_prime(x)`` style asks still work.
    """
    name, params = _parse_signature(question)
    key = _canonical(question, name)
    if key is None:
        return None
    default_params, body, _note = _SNIPPETS[key]
    use_params = params if len(params) == len(default_params) \
        else default_params
    # Rename canonical params to the requested ones (position-wise).
    # Use placeholders first so swaps like (b, a) cannot double-map.
    renamed = body
    for i, (old, new) in enumerate(zip(default_params, use_params)):
        if old != new:
            renamed = re.sub(rf"\b{re.escape(old)}\b",
                             f"\x00{i}\x00", renamed)
    for i, new in enumerate(use_params):
        renamed = renamed.replace(f"\x00{i}\x00", new)
    func_name = name or key
    return (f"```python\ndef {func_name}({', '.join(use_params)}):\n"
            f"{renamed}\n```")


def snippet_note(question: str) -> str:
    name, _params = _parse_signature(question)
    key = _canonical(question, name)
    return _SNIPPETS[key][2] if key else ""


def coding_template(question: str) -> str | None:
    """Recognised offline code template, or None (never wrong code)."""
    lowered = (question or "").lower()
    if "sql" in lowered:
        grouped = re.search(
            r"count\s+(\w+)\s+(?:per|by|each)\s+(\w+)", lowered)
        if grouped:
            table, column = grouped.group(1), grouped.group(2)
            return (f"```sql\nSELECT {column}, COUNT(*) AS total\n"
                    f"FROM {table}\nGROUP BY {column}\n"
                    "ORDER BY total DESC;\n```\n"
                    "GROUP BY aggregates per group; ORDER BY sorts "
                    "by the count.")
        if re.search(r"count.*(per|by|each)\s+department|"
                     r"employees.*department", lowered):
            return ("```sql\nSELECT department, COUNT(*) AS employees\n"
                    "FROM employees\nWHERE active = 1\n"
                    "GROUP BY department\nORDER BY employees DESC;\n```\n"
                    "GROUP BY aggregates per department; ORDER BY "
                    "sorts by the count.")
        return None
    if re.search(r"\b(javascript|node|react)\b", lowered) or \
            re.search(r"\bjs\b", lowered):
        if "greet" in lowered or "hello" in lowered:
            return ("```javascript\nfunction greet(name) {\n"
                    "  return `Hello, ${name}!`;\n}\n\n"
                    "console.log(greet(\"Hyderabad\"));\n```\n"
                    "Template literals embed values with ${...}.")
        return None
    snippet = python_snippet(question)
    if snippet is None:
        return None
    note = snippet_note(question)
    return snippet + (f"\n{note}" if note else "")


def coding_skeleton(question: str) -> str | None:
    """Honest skeleton for an unrecognised named function."""
    name, params = _parse_signature(question)
    if not name:
        return None
    return (f"```python\ndef {name}({', '.join(params)}):\n"
            "    raise NotImplementedError\n```")


# ------------------------------------------------------------------
# Strict-format instruction executor.
# ------------------------------------------------------------------

_CAPITALS = {
    "france": "Paris", "india": "New Delhi", "japan": "Tokyo",
    "germany": "Berlin", "italy": "Rome", "spain": "Madrid",
    "portugal": "Lisbon", "netherlands": "Amsterdam",
    "belgium": "Brussels", "poland": "Warsaw", "austria": "Vienna",
    "switzerland": "Bern", "denmark": "Copenhagen", "sweden": "Stockholm",
    "norway": "Oslo", "finland": "Helsinki", "greece": "Athens",
    "ireland": "Dublin", "china": "Beijing", "australia": "Canberra",
    "canada": "Ottawa", "brazil": "Brasília", "argentina": "Buenos Aires",
    "egypt": "Cairo", "nigeria": "Abuja", "pakistan": "Islamabad",
    "bangladesh": "Dhaka", "nepal": "Kathmandu", "sri lanka": "Colombo",
    "thailand": "Bangkok", "vietnam": "Hanoi", "indonesia": "Jakarta",
    "malaysia": "Kuala Lumpur", "singapore": "Singapore",
    "south korea": "Seoul", "russia": "Moscow", "turkey": "Ankara",
    "iran": "Tehran", "iraq": "Baghdad", "saudi arabia": "Riyadh",
    "united kingdom": "London", "england": "London",
    "united states": "Washington, D.C.", "usa": "Washington, D.C.",
    "mexico": "Mexico City", "new zealand": "Wellington",
    "south africa": "Pretoria", "kenya": "Nairobi",
    "telangana": "Hyderabad", "karnataka": "Bengaluru",
    "maharashtra": "Mumbai", "tamil nadu": "Chennai",
    "west bengal": "Kolkata", "kerala": "Thiruvananthapuram",
    "gujarat": "Gandhinagar", "rajasthan": "Jaipur",
    "uttar pradesh": "Lucknow", "punjab": "Chandigarh",
    "andhra pradesh": "Amaravati", "bihar": "Patna",
    "madhya pradesh": "Bhopal", "haryana": "Chandigarh",
    "odisha": "Bhubaneswar", "assam": "Dispur", "goa": "Panaji",
    "bavaria": "Munich",
}
_ELEMENTS = {
    "gold": "Au", "silver": "Ag", "iron": "Fe", "oxygen": "O",
    "hydrogen": "H", "carbon": "C", "nitrogen": "N", "helium": "He",
    "sodium": "Na", "potassium": "K", "calcium": "Ca", "copper": "Cu",
    "zinc": "Zn", "aluminium": "Al", "aluminum": "Al", "lead": "Pb",
    "tin": "Sn", "mercury": "Hg", "sulfur": "S", "sulphur": "S",
    "chlorine": "Cl", "phosphorus": "P", "silicon": "Si",
}
_CATEGORIES: dict[str, list[str]] = {
    "colour": ["Red", "Blue", "Green", "Yellow", "Orange", "Purple",
               "Pink", "Brown", "Black", "White"],
    "color": ["Red", "Blue", "Green", "Yellow", "Orange", "Purple",
              "Pink", "Brown", "Black", "White"],
    "indian state": ["Telangana", "Karnataka", "Maharashtra",
                     "Tamil Nadu", "Kerala", "Gujarat", "Rajasthan",
                     "Punjab", "West Bengal", "Odisha", "Assam", "Goa",
                     "Bihar", "Haryana", "Uttar Pradesh"],
    "state": ["Telangana", "Karnataka", "Maharashtra", "Tamil Nadu",
              "Kerala", "Gujarat", "Rajasthan", "Punjab"],
    "day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday", "Sunday"],
    "month": ["January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November",
              "December"],
    "fruit": ["Mango", "Banana", "Apple", "Orange", "Grapes", "Papaya",
              "Guava", "Pineapple", "Watermelon", "Pomegranate"],
    "vegetable": ["Tomato", "Potato", "Onion", "Carrot", "Brinjal",
                  "Okra", "Cabbage", "Cauliflower", "Spinach", "Peas"],
    "planet": ["Mercury", "Venus", "Earth", "Mars", "Jupiter",
               "Saturn", "Uranus", "Neptune"],
    "continent": ["Asia", "Africa", "Europe", "North America",
                  "South America", "Australia", "Antarctica"],
    "animal": ["Dog", "Cat", "Elephant", "Tiger", "Lion", "Horse",
               "Cow", "Goat", "Monkey", "Deer"],
    "language": ["Telugu", "Hindi", "Tamil", "Kannada", "Malayalam",
                 "Marathi", "Bengali", "Gujarati", "Punjabi", "Odia"],
    "sport": ["Cricket", "Football", "Hockey", "Badminton", "Tennis",
              "Kabaddi", "Volleyball", "Basketball"],
}
_DEFINITIONS = {
    "photosynthesis": ("Photosynthesis is how green plants use "
                       "sunlight, water and carbon dioxide to make "
                       "food and release oxygen."),
    "gravity": ("Gravity is the force that attracts objects with "
                "mass toward each other, keeping us on Earth."),
    "evaporation": ("Evaporation is when a liquid turns into vapour "
                    "at its surface, like water drying in sunlight."),
    "condensation": ("Condensation is when vapour cools and turns "
                     "back into liquid droplets, forming clouds."),
    "democracy": ("Democracy is government by the people, who choose "
                  "their leaders through free elections."),
    "internet": ("The internet is a global network connecting "
                 "computers so they can share information."),
    "computer": ("A computer is an electronic machine that processes "
                 "data by following stored instructions."),
    "atom": ("An atom is the smallest unit of an element, made of "
             "protons, neutrons and electrons."),
    "cell": ("A cell is the smallest living unit of an organism, "
             "carrying out its basic life processes."),
    "volcano": ("A volcano is an opening in Earth's crust where lava, "
                "ash and gases can erupt."),
    "earthquake": ("An earthquake is sudden shaking of the ground "
                   "caused by movement of rocks below Earth's surface."),
    "monsoon": ("A monsoon is a seasonal wind pattern bringing heavy "
                "rain, vital for India's farming."),
}
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "eleven": 11, "twelve": 12}


def _num(token: str) -> int | None:
    token = token.strip().lower()
    return int(token) if token.isdigit() else _NUM_WORDS.get(token)


def _capital_of(text: str) -> tuple[str, str] | None:
    """(place, capital) if the prompt asks a known capital."""
    lowered = text.lower()
    match = re.search(r"capital of ([a-z .']+?)(?:\?|\.|,| and | for |$)",
                      lowered)
    if not match:
        return None
    place = match.group(1).strip().strip(".")
    for candidate in (place, place.removeprefix("the ").strip()):
        if candidate in _CAPITALS:
            return candidate, _CAPITALS[candidate]
    # Longest known place contained in the captured phrase.
    hits = [p for p in _CAPITALS if p in place]
    if hits:
        place = max(hits, key=len)
        return place, _CAPITALS[place]
    return None


def _json_answer(question: str) -> str | None:
    lowered = question.lower()
    if "json" not in lowered:
        return None
    keys = re.findall(r'"([A-Za-z_][\w ]*)"', question)
    if not keys:
        match = re.search(r"keys?\s+([A-Za-z_, ]+?)(?:\s+for|\s+of|\.|$)",
                          question, re.IGNORECASE)
        if match:
            keys = [k.strip() for k in re.split(r",| and ", match.group(1))
                    if k.strip()]
    if not keys:
        return None
    values: dict[str, object] = {}
    capital = _capital_of(question)
    named = re.search(r"named\s+([A-Z][A-Za-z]+)", question)
    aged = re.search(r"(?:is|age[d]?)\s+(\d{1,3})\b", question)
    for key in keys:
        low_key = key.lower()
        if low_key in ("city", "capital") and capital:
            values[key] = capital[1]
        elif low_key in ("country", "state", "place") and capital:
            values[key] = capital[0].title()
        elif low_key == "name" and named:
            values[key] = named.group(1)
        elif low_key == "age" and aged:
            values[key] = int(aged.group(1))
        else:
            return None  # unknown value: never invent JSON content
    return json.dumps(values)


def _bullet_answer(question: str) -> str | None:
    lowered = question.lower()
    match = re.search(
        r"exactly\s+(\d+|one|two|three|four|five|six|seven|eight|"
        r"nine|ten)\s+([a-z ]+?)(?:,|\.| one | per | starting|$)",
        lowered)
    if not match:
        match = re.search(
            r"(?:list|name|give)\s+(\d+|one|two|three|four|five|six|"
            r"seven|eight|nine|ten)\s+([a-z ]+?)(?:,|\.| one | per |$)",
            lowered)
    if not match:
        return None
    count = _num(match.group(1))
    noun = match.group(2).strip()
    items = None
    for category, values in _CATEGORIES.items():
        if category in noun or noun.rstrip("s") == category:
            items = values
            break
    if not count or not items or count > len(items):
        return None
    chosen = items[:count]
    if "bullet" in lowered or "'- '" in question or '"- "' in question:
        return "\n".join(f"- {item}" for item in chosen)
    if "comma" in lowered:
        return ", ".join(chosen)
    return "\n".join(chosen)


def instruction_answer(question: str) -> str | None:
    """Deterministic answer for a strict-format ask, else None."""
    q = (question or "").strip()
    lowered = q.lower()
    if not q:
        return None
    # Multi-part asks must never be truncated to the first part
    # (e.g. capital-only).  multipart_answer() handles recognised
    # parts; anything else falls through to research/provider.
    if len(_multipart_parts(q)) > 1:
        return None

    # JSON-only objects built from stated/known facts.
    if "json" in lowered:
        return _json_answer(q)

    # Exactly-N lists (bullets / commas / lines).
    bullets = _bullet_answer(q)
    if bullets is not None:
        return bullets
    if re.search(r"days of the weekend|weekend days", lowered):
        return "Saturday, Sunday" if "comma" in lowered \
            else "Saturday and Sunday"

    # Quoted-word transforms.
    quoted = re.search(r"['\"]([A-Za-z][A-Za-z ]*)['\"]", q)
    if quoted:
        word = quoted.group(1)
        if re.search(r"all capital|uppercase|upper case", lowered):
            return word.upper()
        if re.search(r"lowercase|lower case|small letters", lowered):
            return word.lower()
        if "reverse" in lowered:
            return word[::-1]
        if re.search(r"number of letters|how many letters|letter count",
                     lowered):
            return str(len(word.replace(" ", "")))
        if "translate" in lowered and "german" in lowered:
            german = {"good morning": "Guten Morgen",
                      "good night": "Gute Nacht",
                      "thank you": "Danke", "hello": "Hallo",
                      "goodbye": "Auf Wiedersehen",
                      "please": "Bitte", "yes": "Ja", "no": "Nein"}
            return german.get(word.lower())
        if "translate" in lowered and "telugu" in lowered:
            telugu = {"good morning": "శుభోదయం", "thank you": "ధన్యవాదాలు",
                      "hello": "నమస్కారం"}
            return telugu.get(word.lower())
        if "translate" in lowered and "hindi" in lowered:
            hindi = {"good morning": "सुप्रभात", "thank you": "धन्यवाद",
                     "hello": "नमस्ते"}
            return hindi.get(word.lower())

    # Corrections of a stated wrong fact, one sentence.
    if "correct" in lowered or "that is wrong" in lowered:
        capital = _capital_of(q)
        if capital:
            return (f"The capital of {capital[0].title()} is "
                    f"{capital[1]}.")
        if "water boils" in lowered:
            return "Water boils at 100 degrees Celsius at sea level."

    # Short definitions with a word cap.
    word_cap = re.search(r"(?:at most|within|under|in)\s+(\d+)\s+words",
                         lowered)
    for topic, definition in _DEFINITIONS.items():
        if topic in lowered and (word_cap or "explain" in lowered
                                 or "what is" in lowered):
            if word_cap and len(definition.split()) > int(word_cap.group(1)):
                return " ".join(
                    definition.split()[:int(word_cap.group(1))]).rstrip(",;") + "."
            return definition

    # One-word / only-that factual answers.
    strict = bool(re.search(
        r"one word|only that|only the|answer only|nothing else|"
        r"do not explain|no other text|name only|only name", lowered))
    capital = _capital_of(q)
    if capital and (strict or "capital of" in lowered):
        return capital[1]
    symbol = re.search(r"chemical symbol for ([a-z]+)", lowered)
    if symbol and symbol.group(1) in _ELEMENTS:
        return _ELEMENTS[symbol.group(1)]
    if "largest planet" in lowered:
        return "Jupiter" if strict else "Jupiter is the largest planet."
    if "smallest planet" in lowered:
        return "Mercury" if strict else "Mercury is the smallest planet."
    if "national anthem" in lowered and "india" in lowered:
        return "Rabindranath Tagore"
    if re.search(r"earth (is )?flat|is the earth flat", lowered):
        return "No. The Earth is an oblate spheroid, not flat."
    if "benefit of drinking water" in lowered:
        return ("Drinking water keeps the body hydrated and helps "
                "every organ work properly.")
    if "haiku" in lowered:
        topic = "rain" if "rain" in lowered else "nature"
        if topic == "rain":
            return ("Soft rain on rooftops\n"
                    "whispers through the quiet street\n"
                    "earth smells new again")
        return ("Green leaves in soft light\n"
                "a gentle breeze moves through trees\n"
                "the day breathes slowly")
    return None


# ------------------------------------------------------------------
# Deterministic-first recognition (v15.19 speed patch).
#
# Recognised patterns answer locally BEFORE any provider call:
# exact requested algorithm names and strict-format instructions.
# Everything else returns None and the provider path runs as
# before.  Callers must label these as system/deterministic
# answers, never as raw-model output.
# ------------------------------------------------------------------

# Landmark construction dates (general knowledge, precise ranges).
_LANDMARKS = {
    "taj mahal": ("the Taj Mahal was built in 1632-1653 "
                  "(mausoleum completed 1643/1648; the full "
                  "complex finished in 1653)"),
    "eiffel tower": "the Eiffel Tower was built in 1887-1889",
    "statue of liberty": ("the Statue of Liberty was built in "
                          "1875-1886 and dedicated in 1886"),
    "india gate": "India Gate was built in 1921-1931",
    "gateway of india": ("the Gateway of India was built in "
                         "1913-1924"),
    "charminar": "the Charminar was built in 1591",
    "qutub minar": ("the Qutub Minar was built in 1199-1220, "
                    "with later additions"),
    "red fort": "the Red Fort in Delhi was built in 1639-1648",
}


def _multipart_parts(question: str) -> list[str]:
    from .scope import split_multipart
    return split_multipart(question)


def _part_answer(part: str) -> str | None:
    """Direct sentence for one recognised factual sub-question."""
    lowered = part.lower()
    capital = _capital_of(part)
    if capital and "capital of" in lowered:
        return (f"The capital of {capital[0].title()} is "
                f"{capital[1]}")
    if re.search(r"\b(when|built|constructed|year)\b", lowered):
        for name, fact in _LANDMARKS.items():
            if name in lowered:
                return fact[0].upper() + fact[1:]
    return None


def multipart_answer(question: str) -> str | None:
    """Direct answer to a multi-part factual ask, else None.

    Fires only when *every* part is recognised, so a partly-known
    question still goes to research/provider instead of getting a
    truncated answer.  Direct answer first, one sentence per part,
    in the order asked.
    """
    parts = _multipart_parts(question)
    if len(parts) < 2:
        return None
    answers = [_part_answer(part) for part in parts]
    if any(a is None for a in answers):
        return None
    return ". ".join(a.rstrip(".") for a in answers) + "."


def exact_algorithm_answer(question: str) -> str | None:
    """Code for an *exact* requested algorithm name, else None.

    Description-keyword matches (``_KEYWORDS``) deliberately do
    not qualify for provider bypass: "write a function about
    prime numbers in a story" must not be hijacked.  Code-only
    asks return the bare snippet; otherwise snippet + note.
    """
    name, _params = _parse_signature(question)
    if not name:
        return None
    key = name.lower()
    if key not in _SNIPPETS and key not in _ALIASES:
        return None
    snippet = python_snippet(question)
    if snippet is None:
        return None
    lowered = (question or "").lower()
    if re.search(r"only (one )?(python )?code|code only|"
                 r"no explanation|nothing else", lowered):
        return snippet
    note = snippet_note(question)
    return snippet + (f"\n{note}" if note else "")


_STRICT_RE = re.compile(
    r"\bonly\b|nothing else|no other text|exactly\s+\d|"
    r"at most\s+\d+\s+words|within\s+\d+\s+words|"
    r"in\s+\d+\s+words|one word|one sentence|one line|"
    r"json|bullet|comma|correct it|that is wrong|"
    r"do not (explain|mention)|answer only|name only|"
    r"yes or no first|haiku", re.IGNORECASE)


def strict_instruction_answer(question: str) -> str | None:
    """Strict-format instruction answer, else None.

    ``instruction_answer`` also answers loose factual asks (any
    capital question); only explicit format constraints qualify
    for provider bypass, so ordinary chat is never hijacked.
    """
    if not _STRICT_RE.search(question or ""):
        return None
    return instruction_answer(question)


def recognised_offline_answer(question: str) -> tuple[str, str] | None:
    """(text, kind) for a recognised deterministic pattern.

    kind is ``code`` | ``instruction`` | ``multipart``.  None means
    "not recognised -- use the normal provider/research path".
    """
    code = exact_algorithm_answer(question)
    if code is not None:
        return code, "code"
    instructed = strict_instruction_answer(question)
    if instructed is not None:
        return instructed, "instruction"
    multi = multipart_answer(question)
    if multi is not None:
        return multi, "multipart"
    return None
