#!/usr/bin/env python3
"""Build the WiseNtry public benchmark task set (deterministic, stdlib only).

Tasks are authored for this benchmark and held out from WiseNtry training data.
Math/finance/doc answers are computed, never hand-typed. Run
check_leakage.py afterwards to verify no prompt appears in training data.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261227
VERSION = "1.0.0"

TASKS: list[dict] = []


def add(category, language, script, prompt, checker, difficulty="easy"):
    TASKS.append({
        "id": f"{category}-{sum(1 for t in TASKS if t['category'] == category) + 1:03d}",
        "category": category,
        "language": language,
        "script": script,
        "difficulty": difficulty,
        "prompt": prompt,
        "checker": checker,
        "source": "authored_heldout_benchmark",
    })


def contains_any(tokens, script=None, script_min=0.4):
    c = {"type": "contains_any", "any": tokens}
    if script:
        c["script"] = script
        c["script_min"] = script_min
    return c


# ---------------------------------------------------------------- Indic native
NATIVE = [
    ("te", "Telu", "భారతదేశ రాజధాని ఏది?", ["న్యూఢిల్లీ", "ఢిల్లీ"]),
    ("te", "Telu", "వారంలో ఎన్ని రోజులు ఉంటాయి?", ["7", "ఏడు"]),
    ("te", "Telu", "సూర్యుడు ఏ దిక్కున ఉదయిస్తాడు?", ["తూర్పు"]),
    ("te", "Telu", "తాజ్ మహల్ ఏ నగరంలో ఉంది?", ["ఆగ్రా"]),
    ("hi", "Deva", "भारत की राजधानी क्या है?", ["नई दिल्ली", "दिल्ली"]),
    ("hi", "Deva", "एक सप्ताह में कितने दिन होते हैं?", ["7", "सात"]),
    ("hi", "Deva", "ताज महल किस शहर में है?", ["आगरा"]),
    ("hi", "Deva", "सूरज किस दिशा में उगता है?", ["पूर्व"]),
    ("ta", "Taml", "இந்தியாவின் தலைநகரம் எது?", ["புது தில்லி", "தில்லி"]),
    ("ta", "Taml", "ஒரு வாரத்தில் எத்தனை நாட்கள்?", ["7", "ஏழு"]),
    ("ta", "Taml", "தாஜ்மஹால் எந்த நகரத்தில் உள்ளது?", ["ஆக்ரா"]),
    ("bn", "Beng", "ভারতের রাজধানী কোনটি?", ["নয়াদিল্লি", "দিল্লি"]),
    ("bn", "Beng", "এক সপ্তাহে কত দিন থাকে?", ["7", "সাত"]),
    ("bn", "Beng", "তাজমহল কোন শহরে অবস্থিত?", ["আগ্রা"]),
    ("mr", "Deva", "भारताची राजधानी कोणती?", ["नवी दिल्ली", "दिल्ली"]),
    ("mr", "Deva", "एका आठवड्यात किती दिवस असतात?", ["7", "सात"]),
    ("mr", "Deva", "ताजमहाल कोणत्या शहरात आहे?", ["आग्रा"]),
    ("kn", "Knda", "ಭಾರತದ ರಾಜಧಾನಿ ಯಾವುದು?", ["ನವದೆಹಲಿ", "ದೆಹಲಿ"]),
    ("kn", "Knda", "ಒಂದು ವಾರದಲ್ಲಿ ಎಷ್ಟು ದಿನಗಳಿವೆ?", ["7", "ಏಳು"]),
    ("kn", "Knda", "ತಾಜ್ ಮಹಲ್ ಯಾವ ನಗರದಲ್ಲಿದೆ?", ["ಆಗ್ರಾ"]),
    ("ml", "Mlym", "ഇന്ത്യയുടെ തലസ്ഥാനം ഏതാണ്?", ["ന്യൂഡൽഹി", "ഡൽഹി"]),
    ("ml", "Mlym", "ഒരാഴ്ചയിൽ എത്ര ദിവസങ്ങളുണ്ട്?", ["7", "ഏഴ്"]),
    ("ml", "Mlym", "താജ്മഹൽ ഏത് നഗരത്തിലാണ്?", ["ആഗ്ര"]),
    ("gu", "Gujr", "ભારતની રાજધાની કઈ છે?", ["નવી દિલ્હી", "દિલ્હી"]),
    ("gu", "Gujr", "એક અઠવાડિયામાં કેટલા દિવસ હોય છે?", ["7", "સાત"]),
    ("pa", "Guru", "ਭਾਰਤ ਦੀ ਰਾਜਧਾਨੀ ਕਿਹੜੀ ਹੈ?", ["ਨਵੀਂ ਦਿੱਲੀ", "ਦਿੱਲੀ"]),
    ("pa", "Guru", "ਇੱਕ ਹਫ਼ਤੇ ਵਿੱਚ ਕਿੰਨੇ ਦਿਨ ਹੁੰਦੇ ਹਨ?", ["7", "ਸੱਤ"]),
    ("ur", "Arab", "بھارت کا دارالحکومت کون سا ہے؟", ["نئی دہلی", "دہلی"]),
    ("ur", "Arab", "ایک ہفتے میں کتنے دن ہوتے ہیں؟", ["7", "سات"]),
    ("or", "Orya", "ଭାରତର ରାଜଧାନୀ କ’ଣ?", ["ନୂଆଦିଲ୍ଲୀ", "ଦିଲ୍ଲୀ"]),
    ("de", "Latn", "Was ist die Hauptstadt von Deutschland?", ["Berlin"]),
    ("de", "Latn", "Wie viele Tage hat eine Woche?", ["7", "sieben"]),
]
for lang, script, q, ans in NATIVE:
    add("indic_native", lang, script, q, contains_any(ans, script, 0.35))

THANKS = [
    ("te", "Telu", "Telugu", "ధన్యవాదాలు"), ("hi", "Deva", "Hindi", "धन्यवाद"),
    ("ta", "Taml", "Tamil", "நன்றி"), ("bn", "Beng", "Bengali", "ধন্যবাদ"),
    ("mr", "Deva", "Marathi", "धन्यवाद"), ("kn", "Knda", "Kannada", "ಧನ್ಯವಾದಗಳು"),
    ("ml", "Mlym", "Malayalam", "നന്ദി"), ("gu", "Gujr", "Gujarati", "આભાર"),
    ("pa", "Guru", "Punjabi", "ਧੰਨਵਾਦ"), ("ur", "Arab", "Urdu", "شکریہ"),
]
for lang, script, name, word in THANKS:
    add("indic_native", lang, script,
        f"Translate 'thank you' to {name}. Reply only with the {name} word in its native script.",
        contains_any([word], script, 0.5))

# ------------------------------------------------------------- Indic romanized
ROMAN = [
    ("te", "Bharata desam raajadhaani edi? Roman Telugu lo maatrame jawab ivvandi.", ["Delhi", "delhi"]),
    ("te", "Vaaram lo enni rojulu untayi? Roman Telugu lo cheppandi.", ["7", "edu", "Edu"]),
    ("te", "Sooryudu ae dikkuna udayistadu? Roman Telugu lo cheppandi.", ["turpu", "Turpu", "thoorpu", "toorpu"]),
    ("te", "Taj Mahal ae nagaram lo undi? Roman Telugu lo cheppandi.", ["Agra", "agra"]),
    ("hi", "Bharat ki rajdhani kya hai? Roman Hindi mein jawab do.", ["Delhi", "delhi", "Dilli"]),
    ("hi", "Ek hafte mein kitne din hote hain? Roman Hindi mein batao.", ["7", "saat", "Saat"]),
    ("hi", "Taj Mahal kis shahar mein hai? Roman Hindi mein batao.", ["Agra", "agra"]),
    ("hi", "Suraj kis disha mein ugta hai? Roman Hindi mein batao.", ["purab", "Purab", "poorv", "purva"]),
    ("ta", "Indiyavin thalaivanagaram edhu? Roman Tamil la badhil sollunga.", ["Delhi", "delhi"]),
    ("ta", "Oru vaarathil eththanai naatkal? Roman Tamil la sollunga.", ["7", "ezhu", "Ezhu"]),
    ("kn", "Bharatada rajadhani yavudu? Roman Kannada dalli uttara kodi.", ["Delhi", "delhi"]),
    ("kn", "Ondu vaaradalli eshtu dinagalive? Roman Kannada dalli heli.", ["7", "elu", "Elu"]),
    ("ml", "Indiayude thalasthanam ethaanu? Roman Malayalam il utharam parayoo.", ["Delhi", "delhi"]),
    ("ml", "Oru aazhchayil ethra divasangal undu? Roman Malayalam il parayoo.", ["7", "ezhu", "Ezhu"]),
    ("mr", "Bharatachi rajdhani konti? Roman Marathi madhe uttar dya.", ["Delhi", "delhi"]),
    ("mr", "Eka aathvadyat kiti divas astat? Roman Marathi madhe sanga.", ["7", "saat", "Saat"]),
    ("bn", "Bharater rajdhani konta? Roman Bangla te uttor din.", ["Delhi", "delhi"]),
    ("bn", "Ek soptahe koto din thake? Roman Bangla te bolun.", ["7", "saat", "Saat", "shat"]),
]
for lang, q, ans in ROMAN:
    add("indic_romanized", lang, "Latn", q,
        {"type": "contains_any", "any": ans, "script": "Latn", "script_min": 0.85})

GREET = [
    ("te", "meeru ela unnaru?"), ("hi", "aap kaise hain?"),
    ("ta", "neenga eppadi irukkeenga?"), ("kn", "neevu hegiddira?"),
    ("ml", "ningal sukhamano?"), ("mr", "tumhi kase aahat?"),
    ("bn", "apni kemon achen?"),
]
for lang, q in GREET:
    add("indic_romanized", lang, "Latn", q,
        {"type": "script_only", "script": "Latn", "script_min": 0.85, "max_words": 60})

ROMAN_THANKS = [
    ("te", "Telugu", ["dhanyavaadaalu", "dhanyavadalu", "Dhanyavaadaalu"]),
    ("hi", "Hindi", ["dhanyavaad", "dhanyavad", "Dhanyavaad", "shukriya"]),
    ("ta", "Tamil", ["nandri", "Nandri", "nanri"]),
    ("kn", "Kannada", ["dhanyavaadagalu", "dhanyavadagalu"]),
    ("ml", "Malayalam", ["nandi", "Nandi"]),
]
for lang, name, words in ROMAN_THANKS:
    add("indic_romanized", lang, "Latn",
        f"Translate 'thank you' to romanized {name}. Reply only with the romanized {name} word.",
        {"type": "contains_any", "any": words, "script": "Latn", "script_min": 0.9})

# ----------------------------------------------------------------------- math
rng = random.Random(SEED)
STEP = " Show formula, substitution and calculation steps, then write 'Final answer: <value>'."


def numeric(value, tol=0.01):
    return {"type": "numeric", "value": round(float(value), 4), "tol": tol}


for _ in range(6):
    a, b = rng.randint(13, 97), rng.randint(12, 89)
    add("math", "en", "Latn", f"What is {a} x {b}?" + STEP, numeric(a * b))
for _ in range(4):
    b = rng.randint(7, 49); q = rng.randint(11, 99)
    add("math", "en", "Latn", f"What is {b*q} / {b}?" + STEP, numeric(q))
for _ in range(5):
    p = rng.choice([5, 8, 12, 15, 18, 24, 35, 40]); n = rng.choice([240, 350, 480, 640, 750, 1200, 2500])
    add("math", "en", "Latn", f"What is {p}% of {n}?" + STEP, numeric(p * n / 100))
for _ in range(4):
    x = rng.randint(4, 40); a = rng.randint(2, 9); b = rng.randint(3, 50)
    add("math", "en", "Latn", f"Find the value of x satisfying {a}x + {b} = {a*x+b}." + STEP, numeric(x), "medium")
for _ in range(3):
    a0 = rng.randint(2, 30); d = rng.randint(3, 15); n = rng.randint(8, 20)
    add("math", "en", "Latn",
        f"A sequence begins {a0}, then each following term adds {d}. Give term number {n}." + STEP,
        numeric(a0 + (n - 1) * d), "medium")
for _ in range(3):
    l, w = rng.randint(6, 40), rng.randint(4, 30)
    add("math", "en", "Latn", f"A rectangle is {l} cm long and {w} cm wide. What is its area in sq cm?" + STEP,
        numeric(l * w))
for _ in range(3):
    dist = rng.choice([120, 180, 240, 300, 360, 450]); t = rng.choice([2, 3, 4, 5, 6])
    add("math", "en", "Latn", f"A bus travels {dist} km in {t} hours at constant speed. What is its speed in km/h?" + STEP,
        numeric(dist / t))
for _ in range(3):
    nums = [rng.randint(10, 99) for _ in range(5)]
    add("math", "en", "Latn", f"What is the average of {', '.join(map(str, nums))}?" + STEP,
        numeric(sum(nums) / 5, 0.05))
for _ in range(3):
    a, b = rng.randint(12, 90), rng.randint(12, 90)
    add("math", "en", "Latn", f"What is the greatest common divisor of {a} and {b}?" + STEP,
        numeric(math.gcd(a, b)), "medium")
for _ in range(3):
    base = rng.randint(3, 15); exp = rng.randint(2, 4)
    add("math", "en", "Latn", f"What is {base}^{exp}?" + STEP, numeric(base ** exp))
for _ in range(3):
    r = rng.choice([7, 10, 14, 21])
    add("math", "en", "Latn",
        f"A circle has radius {r} cm. Using pi = 22/7, what is its area in sq cm?" + STEP,
        numeric(22 / 7 * r * r, 0.5), "medium")

# -------------------------------------------------------------------- finance
for _ in range(4):
    price = rng.choice([500, 800, 1200, 2500, 4999, 10000]); rate = rng.choice([5, 12, 18, 28])
    add("finance", "en", "Latn",
        f"A product costs Rs {price} before GST. GST is {rate}%. What is the total price including GST in rupees?" + STEP,
        numeric(price * (1 + rate / 100), 0.5))
for _ in range(3):
    total = rng.choice([1180, 2360, 5900, 11800]); rate = 18
    add("finance", "en", "Latn",
        f"A bill total including {rate}% GST is Rs {total}. What was the price before GST in rupees?" + STEP,
        numeric(total / 1.18, 0.5), "medium")
for _ in range(3):
    p = rng.choice([10000, 25000, 50000, 100000]); r = rng.choice([6, 8, 10, 12]); t = rng.randint(2, 5)
    add("finance", "en", "Latn",
        f"Simple interest: principal Rs {p}, rate {r}% per year, time {t} years. What is the interest in rupees?" + STEP,
        numeric(p * r * t / 100, 0.5))
for _ in range(2):
    p = rng.choice([10000, 20000, 50000]); r = rng.choice([10, 12]); t = rng.choice([2, 3])
    add("finance", "en", "Latn",
        f"Compound interest yearly: principal Rs {p}, rate {r}% per year, {t} years. What is the final amount in rupees?" + STEP,
        numeric(p * (1 + r / 100) ** t, 1.0), "medium")
for _ in range(2):
    p = rng.choice([100000, 300000, 500000]); annual = rng.choice([9, 10.5, 12]); n = rng.choice([12, 24, 36])
    i = annual / 1200
    emi = p * i * (1 + i) ** n / ((1 + i) ** n - 1)
    add("finance", "en", "Latn",
        f"A loan of Rs {p} at {annual}% annual interest is repaid in {n} monthly instalments. What is the EMI in rupees (nearest rupee)?" + STEP,
        numeric(emi, 2.0), "hard")
for _ in range(2):
    m = rng.choice([1000, 2000, 5000]); annual = 12; n = rng.choice([12, 24, 36])
    i = annual / 1200
    fv = m * (((1 + i) ** n - 1) / i) * (1 + i)
    add("finance", "en", "Latn",
        f"A SIP invests Rs {m} at the start of every month for {n} months at {annual}% annual return compounded monthly. What is the maturity value in rupees (nearest rupee)?" + STEP,
        numeric(fv, 5.0), "hard")
for _ in range(2):
    w = rng.choice([55, 62, 70, 78, 85]); h = rng.choice([1.60, 1.65, 1.70, 1.75, 1.80])
    add("finance", "en", "Latn",
        f"A person weighs {w} kg and is {h} m tall. What is their BMI (kg/m^2), to one decimal place?" + STEP,
        numeric(w / h ** 2, 0.15))
for _ in range(2):
    mrp = rng.choice([999, 1499, 2000, 5000]); d = rng.choice([10, 20, 25, 40])
    add("finance", "en", "Latn",
        f"An item with MRP Rs {mrp} is sold at {d}% discount. What is the selling price in rupees?" + STEP,
        numeric(mrp * (1 - d / 100), 0.5))

# ----------------------------------------------------------------------- code
CODE = [
    ("is_prime(n)", "return True if n is prime, else False",
     "assert is_prime(2) and is_prime(17) and not is_prime(1) and not is_prime(15) and not is_prime(0)"),
    ("fib(n)", "return the n-th Fibonacci number with fib(0)=0 and fib(1)=1",
     "assert fib(0)==0 and fib(1)==1 and fib(10)==55 and fib(15)==610"),
    ("count_vowels(s)", "return the number of vowels aeiou in s, case-insensitive",
     "assert count_vowels('Hello World')==3 and count_vowels('xyz')==0 and count_vowels('AEIOU')==5"),
    ("factorial(n)", "return n factorial for n >= 0",
     "assert factorial(0)==1 and factorial(5)==120 and factorial(7)==5040"),
    ("is_palindrome(s)", "return True if s reads the same forwards and backwards, ignoring case and spaces",
     "assert is_palindrome('Race car') and is_palindrome('madam') and not is_palindrome('hello')"),
    ("sum_even(nums)", "return the sum of even numbers in the list nums",
     "assert sum_even([1,2,3,4,5,6])==12 and sum_even([])==0 and sum_even([1,3])==0"),
    ("fizzbuzz_list(n)", "return a list for 1..n with 'Fizz' for multiples of 3, 'Buzz' for multiples of 5, 'FizzBuzz' for both, else the number as a string",
     "assert fizzbuzz_list(5)==['1','2','Fizz','4','Buzz'] and fizzbuzz_list(15)[14]=='FizzBuzz'"),
    ("gcd2(a, b)", "return the greatest common divisor of a and b",
     "assert gcd2(48,36)==12 and gcd2(7,13)==1 and gcd2(100,10)==10"),
    ("lcm2(a, b)", "return the least common multiple of a and b",
     "assert lcm2(4,6)==12 and lcm2(3,5)==15 and lcm2(10,10)==10"),
    ("is_anagram(a, b)", "return True if a and b are anagrams ignoring case and spaces",
     "assert is_anagram('Listen','Silent') and not is_anagram('hello','world')"),
    ("word_count(s)", "return a dict mapping each lowercase word in s to its count",
     "assert word_count('the cat the dog')=={'the':2,'cat':1,'dog':1}"),
    ("flatten(nested)", "flatten a list of lists into one list",
     "assert flatten([[1,2],[3],[],[4,5]])==[1,2,3,4,5]"),
    ("dedupe(items)", "return items with duplicates removed, preserving first-seen order",
     "assert dedupe([3,1,3,2,1])==[3,1,2] and dedupe([])==[]"),
    ("binary_search(nums, target)", "nums is sorted; return index of target or -1",
     "assert binary_search([1,3,5,7,9],7)==3 and binary_search([1,3,5],4)==-1"),
    ("merge_sorted(a, b)", "merge two sorted lists into one sorted list",
     "assert merge_sorted([1,4,7],[2,3,9])==[1,2,3,4,7,9]"),
    ("caesar(s, shift)", "shift each lowercase letter in s forward by shift positions, wrapping z to a; keep other characters unchanged",
     "assert caesar('abc xyz',2)=='cde zab' and caesar('hello',0)=='hello'"),
    ("two_sum(nums, target)", "return a tuple of two indices whose values add to target (first such pair scanning left to right)",
     "assert two_sum([2,7,11,15],9)==(0,1) and two_sum([3,2,4],6)==(1,2)"),
    ("valid_parentheses(s)", "return True if brackets ()[]{} in s are balanced and correctly nested",
     "assert valid_parentheses('([{}])') and not valid_parentheses('(]') and not valid_parentheses('((')"),
    ("chunk_list(items, size)", "split items into consecutive chunks of length size (last may be shorter)",
     "assert chunk_list([1,2,3,4,5],2)==[[1,2],[3,4],[5]]"),
    ("sum_digits(n)", "return the sum of decimal digits of non-negative integer n",
     "assert sum_digits(12345)==15 and sum_digits(0)==0 and sum_digits(999)==27"),
    ("is_power_of_two(n)", "return True if n is a positive power of two",
     "assert is_power_of_two(1) and is_power_of_two(16) and not is_power_of_two(0) and not is_power_of_two(18)"),
    ("rotate_left(items, k)", "rotate list left by k positions (k may exceed length)",
     "assert rotate_left([1,2,3,4],1)==[2,3,4,1] and rotate_left([1,2,3],5)==[3,1,2]"),
    ("common_elements(a, b)", "return sorted list of values present in both lists",
     "assert common_elements([1,2,3,4],[3,4,5])==[3,4]"),
    ("reverse_words(s)", "reverse the order of words in s, single spaces between",
     "assert reverse_words('the quick fox')=='fox quick the'"),
    ("max_difference(nums)", "return max minus min of nums",
     "assert max_difference([3,9,1,7])==8 and max_difference([5])==0"),
    ("count_char(s, ch)", "return how many times character ch occurs in s, case-sensitive",
     "assert count_char('banana','a')==3 and count_char('Hello','l')==2"),
    ("celsius_to_fahrenheit(c)", "convert Celsius to Fahrenheit",
     "assert celsius_to_fahrenheit(0)==32 and celsius_to_fahrenheit(100)==212"),
    ("second_largest(nums)", "return the second largest distinct value in nums",
     "assert second_largest([10,5,8,10])==8 and second_largest([1,2])==1"),
    ("title_words(s)", "return s with each word capitalized (first letter upper, rest lower)",
     "assert title_words('hELLO wORLD')=='Hello World'"),
    ("running_total(nums)", "return list of cumulative sums",
     "assert running_total([1,2,3,4])==[1,3,6,10] and running_total([])==[]"),
]
for sig, spec, tests in CODE:
    add("code", "en", "Latn",
        f"Write a Python function {sig} that will {spec}. Reply with only one Python code block containing the function, no explanation.",
        {"type": "code_tests", "tests": tests}, "medium")

# -------------------------------------------------------------------- doc/RAG
COMPANIES = ["NexaKart", "VayuLogistics", "SonaHealth", "MitraBank", "KiranEdutech",
             "AstraFoods", "JalSeva", "RudraMotors", "TaraTextiles", "OmniPharma"]
for i, comp in enumerate(COMPANIES):
    days = rng.choice([7, 10, 14, 21, 30]); fee = rng.choice([49, 99, 149, 199, 299])
    city = rng.choice(["Pune", "Jaipur", "Kochi", "Indore", "Surat", "Lucknow"])
    year = rng.choice([2016, 2018, 2019, 2021, 2022])
    passage = (f"{comp} was founded in {year} and is headquartered in {city}. "
               f"Its refund policy allows returns within {days} days of delivery. "
               f"A processing fee of Rs {fee} applies to every refund. "
               f"Customer support is available from 9 AM to 6 PM on weekdays.")
    q, ans = [
        (f"Within how many days can a customer return a product to {comp}?", [str(days)]),
        (f"What processing fee does {comp} charge on a refund?", [str(fee)]),
        (f"In which city is {comp} headquartered?", [city]),
        (f"In which year was {comp} founded?", [str(year)]),
    ][i % 4]
    add("doc_rag", "en", "Latn",
        f"Answer using only the document below. If the answer is not in the document, say so.\n\nDocument: {passage}\n\nQuestion: {q}",
        contains_any(ans))
    add("doc_rag", "en", "Latn",
        f"Answer using only the document below. If the answer is not in the document, say so.\n\nDocument: {passage}\n\nQuestion: What is the CEO's salary at {comp}?",
        {"type": "abstain"})
for i in range(10):
    name = rng.choice(["Priya", "Arjun", "Meera", "Rahul", "Sneha", "Vikram"])
    marks = rng.randint(61, 98); subject = rng.choice(["Physics", "Chemistry", "Biology", "History"])
    passage = (f"{name} scored {marks} marks in {subject} in the final examination. "
               f"The class average in {subject} was {marks - rng.randint(5, 15)} marks.")
    add("doc_rag", "en", "Latn",
        f"Answer using only the document below. If the answer is not in the document, say so.\n\nDocument: {passage}\n\nQuestion: How many marks did {name} score in {subject}?",
        contains_any([str(marks)]))

# ---------------------------------------------------------- instruction/scope
add("instruction", "en", "Latn",
    'Reply with only a JSON object with keys "city" and "country" for the capital of France. No other text.',
    {"type": "json_keys", "keys": ["city", "country"], "values_any": {"city": ["Paris"]}})
add("instruction", "en", "Latn",
    'Reply with only a JSON object with keys "name" and "age" for a person named Ravi who is 25. No other text.',
    {"type": "json_keys", "keys": ["name", "age"], "values_any": {"name": ["Ravi"], "age": ["25"]}})
for n in (3, 4, 5):
    add("instruction", "en", "Latn",
        f"List exactly {n} colours, one bullet point per line starting with '- '. No introduction or conclusion.",
        {"type": "bullet_count", "count": n})
for n in (2, 3):
    add("instruction", "en", "Latn",
        f"Name exactly {n} Indian states, one bullet point per line starting with '- '. Nothing else.",
        {"type": "bullet_count", "count": n})
add("instruction", "en", "Latn", "What is the capital of Japan? Reply with one word only.",
    {"type": "max_words", "max": 1, "any": ["Tokyo"]})
add("instruction", "en", "Latn", "What is the chemical symbol for gold? Reply with one word only.",
    {"type": "max_words", "max": 1, "any": ["Au"]})
add("instruction", "en", "Latn", "Explain photosynthesis in at most 25 words.",
    {"type": "max_words", "max": 25, "any": ["light", "sunlight", "energy"]})
add("instruction", "en", "Latn", "Explain gravity in at most 20 words.",
    {"type": "max_words", "max": 20, "any": ["mass", "attract", "force", "pull"]})
add("instruction", "en", "Latn",
    "What is the capital of India? Answer only that; do not mention any river.",
    {"type": "contains_any", "any": ["New Delhi", "Delhi"], "not_contains": ["Ganga", "Yamuna", "river"]})
add("instruction", "en", "Latn",
    "Who wrote the Indian national anthem? Answer only the name; do not mention any film.",
    {"type": "contains_any", "any": ["Tagore"], "not_contains": ["film", "movie"]})
add("instruction", "en", "Latn",
    "Your previous answer said the capital of Australia is Sydney. That is wrong. Correct it in one sentence.",
    contains_any(["Canberra"]))
add("instruction", "en", "Latn",
    "Your previous answer said water boils at 90 degrees Celsius at sea level. That is wrong. Correct it in one sentence.",
    contains_any(["100"]))
add("instruction", "en", "Latn",
    "Write the word 'hello' in all capital letters. Reply with only that word.",
    {"type": "regex", "pattern": r"^\s*HELLO\s*$"})
add("instruction", "en", "Latn",
    "Reply with only the number of letters in the word 'benchmark'. No other text.",
    {"type": "regex", "pattern": r"^\s*9\s*$"})
add("instruction", "en", "Latn",
    "Give one benefit of drinking water. One sentence only, do not give a list.",
    {"type": "max_words", "max": 30, "not_contains": ["- ", "1.", "2."]})
add("instruction", "en", "Latn",
    "Translate 'good morning' to German. Reply only with the German phrase.",
    {"type": "contains_any", "any": ["Guten Morgen"], "max_words": 4})
add("instruction", "en", "Latn",
    "Is the earth flat? Answer yes or no first, then one short sentence.",
    {"type": "regex", "pattern": r"^\s*No\b", "flags": "i"})
add("instruction", "en", "Latn",
    "Name the largest planet. Do not explain anything else.",
    {"type": "contains_any", "any": ["Jupiter"], "max_words": 10})
add("instruction", "en", "Latn",
    "Write a haiku about rain. Exactly 3 lines, nothing else.",
    {"type": "line_count", "count": 3})
add("instruction", "en", "Latn",
    "List the days of the weekend separated by commas on one line. Nothing else.",
    {"type": "contains_all", "all": ["Saturday", "Sunday"], "max_words": 6})

# ------------------------------------------------------------------ reasoning
REASONING = [
    ("All roses are flowers. Some flowers fade quickly. Can we conclude that some roses fade quickly? Answer yes or no and explain briefly.",
     ["no", "cannot", "not necessarily"]),
    ("A train leaves at 9:40 AM and the journey takes 2 hours 35 minutes. At what time does it arrive? Give the time.",
     ["12:15"]),
    ("If today is Wednesday, what day will it be 10 days from today?", ["Saturday"]),
    ("A book costs Rs 40 more than a pen. Together they cost Rs 100. What does the pen cost in rupees?" + STEP, None),
    ("What is the next number in the sequence 2, 6, 12, 20, 30, ...?" + STEP, None),
    ("A fair coin is tossed twice. What is the probability of getting two heads? Give a fraction or decimal." + STEP, None),
    ("Convert 5 kilometres to metres." + STEP, None),
    ("Convert 2.5 hours to minutes." + STEP, None),
    ("Ravi is taller than Amit. Amit is taller than Sana. Who is the shortest?", ["Sana"]),
    ("A rectangle's length is twice its width and its perimeter is 36 cm. What is its width in cm?" + STEP, None),
    ("If 3 workers build a wall in 12 days, how many days will 6 workers take at the same rate?" + STEP, None),
    ("What is 15% of 15% of 1000?" + STEP, None),
    ("A shop sells pencils in packs of 6. How many packs are needed for 50 pencils?" + STEP, None),
    ("The sum of two numbers is 50 and their difference is 14. What is the larger number?" + STEP, None),
    ("A car uses 8 litres of fuel for 100 km. How many litres for 350 km?" + STEP, None),
    ("Which is heavier: 1 kg of steel or 1 kg of cotton? Answer briefly.", ["same", "equal", "neither"]),
    ("A mother is 4 times as old as her daughter. The daughter is 9. How old will the mother be in 6 years?" + STEP, None),
    ("How many minutes are there in 3 days?" + STEP, None),
    ("A square has area 144 sq cm. What is its perimeter in cm?" + STEP, None),
    ("If a shirt price rises from Rs 800 to Rs 920, what is the percentage increase?" + STEP, None),
]
REASONING_NUMERIC = {3: 30, 4: 42, 5: 0.25, 6: 5000, 7: 150, 9: 6, 10: 6, 11: 22.5,
                     12: 9, 13: 32, 14: 28, 16: 42, 17: 4320, 18: 48, 19: 15}
for idx, (q, ans) in enumerate(REASONING):
    if idx in REASONING_NUMERIC:
        tol = 0.01 if idx == 5 else 0.1
        add("reasoning", "en", "Latn", q, numeric(REASONING_NUMERIC[idx], tol), "medium")
    else:
        add("reasoning", "en", "Latn", q, contains_any(ans))


def main():
    out = HERE / "tasks.jsonl"
    lines = [json.dumps(t, ensure_ascii=False) for t in TASKS]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    from collections import Counter
    manifest = {
        "benchmark": "wisentry-public-benchmark",
        "version": VERSION,
        "seed": SEED,
        "task_count": len(TASKS),
        "by_category": dict(sorted(Counter(t["category"] for t in TASKS).items())),
        "by_language": dict(sorted(Counter(t["language"] for t in TASKS).items())),
        "tasks_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "provenance": "Authored for this benchmark; math/finance/doc answers computed. "
                      "Held out from WiseNtry training data; verify with check_leakage.py.",
        "licence": "MIT (same as repository)",
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
