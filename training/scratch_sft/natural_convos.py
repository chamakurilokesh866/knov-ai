#!/usr/bin/env python3
"""Natural multi-turn conversations for WiseNtry AI scratch SFT.

Honest provenance: authored scenario templates with programmatically varied
names, cities, numbers, items and phrasing (same
``templated_authored_seed`` source label as the rest of the corpus). No
teacher model, no real user chats, no scraped text. The scenarios teach
follow-up handling, in-conversation correction/memory, clarification,
casual/code-mixed tone and language switching across Indian contexts.
"""
from __future__ import annotations

SYSTEM = ("You are WiseNtry AI. Answer helpfully, in the user's language and "
          "script, with detail by default and honest uncertainty.")

NAMES = ["Lokesh", "Ananya", "Priya", "Arjun", "Sneha", "Rahul", "Kavya",
         "Vikram", "Meera", "Aditya", "Divya", "Kiran", "Nisha", "Ravi",
         "Pooja", "Suresh", "Aisha", "Manoj", "Rekha", "Nikhil", "Farhan",
         "Shruti", "Deepak", "Lakshmi", "Imran", "Tanvi", "Gopal", "Ritu",
         "Sanjay", "Geeta", "Varun", "Shalini", "Karthik", "Anjali",
         "Rohit", "Mala", "Sameer", "Ishita", "Pranav", "Zoya"]
CITIES = ["Hyderabad", "Bengaluru", "Chennai", "Mumbai", "Delhi", "Kolkata",
          "Pune", "Ahmedabad", "Kochi", "Jaipur", "Lucknow", "Indore",
          "Vijayawada", "Coimbatore", "Nagpur", "Surat", "Patna", "Bhopal",
          "Mysuru", "Madurai", "Visakhapatnam", "Thiruvananthapuram",
          "Guwahati", "Chandigarh", "Berlin", "Munich", "Hamburg"]
OPENERS = ["Hi", "Hello", "Hey", "Namaste", "Hi there", "Hello hello"]
CASUAL = ["actually", "hmm", "wait", "oh nice", "okay okay", "arre",
          "one more thing", "by the way", "quick question"]


def _row(language, turns, tags):
    msgs = [{"role": "system", "content": SYSTEM}]
    for role, text in turns:
        msgs.append({"role": role, "content": text})
    return {"messages": msgs, "category": "natural_conversation",
            "language": language, "source": "templated_authored_seed",
            "tags": ["multi_turn", "natural_conversation"] + tags}


def _who(rng):
    return rng.choice(NAMES), rng.choice(CITIES)


def travel(rng):
    name = rng.choice(NAMES); city = rng.choice(CITIES[:-3])
    dest = rng.choice([c for c in CITIES[:-3] if c != city])
    days = rng.randint(2, 7)
    budget = rng.choice([6000, 8000, 10000, 12000, 15000, 20000, 25000])
    budget2 = budget + rng.choice([-2000, -1000, 2000, 3000, 5000])
    who = rng.choice(["with my parents", "with two friends", "solo",
                      "with my sister", "with my partner"])
    def split(b):
        return (round(b * .4), round(b * .3), round(b * .2),
                b - round(b * .4) - round(b * .3) - round(b * .2))
    s, f, t, m = split(budget); s2, f2, t2, m2 = split(budget2)
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Planning a "
                 f"{days}-day trip to {dest} {who}, budget around ₹{budget:,}. "
                 f"How should I split the money?"),
        ("assistant", f"Nice plan, {name}! For {days} days in {dest} {who} with "
                      f"₹{budget:,}, a comfortable split is roughly:\n"
                      f"- Stay: ₹{s:,}\n- Food: ₹{f:,}\n- Local travel: ₹{t:,}\n"
                      f"- Shopping/emergency: ₹{m:,}\n\nBook stay near a metro/"
                      f"bus stop — it saves both money and time. Want a day-wise plan too?"),
        ("user", f"{rng.choice(CASUAL).capitalize()}, small correction — budget is "
                 f"₹{budget2:,}, not ₹{budget:,}. And we prefer veg food only."),
        ("assistant", f"Got it, sorry about that — ₹{budget2:,} it is. Revised split: "
                      f"stay ₹{s2:,}, food ₹{f2:,}, local travel ₹{t2:,}, "
                      f"buffer ₹{m2:,}. For veg food, look for local thali places "
                      f"and tiffin centres near your stay; they're usually fresh, "
                      f"filling and easy on the pocket."),
        ("user", "Good. Give me a short packing checklist, nothing fancy."),
        ("assistant", f"Sure, {name}: ID proof, charger + power bank, comfortable "
                      f"shoes, light jacket, medicines you take regularly, a small "
                      f"bag for day trips, and offline maps of {dest} downloaded. "
                      f"That's honestly 90% of it. When are you leaving?"),
    ]
    return _row("en", turns, ["travel", "correction", "follow_up", "casual"])


DISHES = {  # dish -> (main ingredient, grams per person, tip)
    "vegetable biryani": ("rice", 90, "soak the rice 20 minutes so grains stay separate"),
    "masala dosa batter": ("rice and urad dal", 70, "ferment overnight in a warm corner"),
    "dal tadka": ("toor dal", 60, "add the ghee tadka at the very end"),
    "paneer butter masala": ("paneer", 80, "soak paneer cubes in warm water so they stay soft"),
    "lemon rice": ("rice", 90, "add lemon juice after switching off the flame"),
    "chole": ("chickpeas", 70, "soak chickpeas overnight with a pinch of soda"),
    "idli batter": ("idli rice and urad dal", 65, "grind urad dal fluffy, rice slightly coarse"),
    "vegetable khichdi": ("rice and moong dal", 75, "a spoon of ghee on top makes it homely"),
    "aloo paratha filling": ("potatoes", 120, "cool the filling fully or the paratha tears"),
    "sambar": ("toor dal", 50, "cook dal soft before adding vegetables"),
}


def cooking(rng):
    name, city = _who(rng)
    dish, (ing, per, tip) = rng.choice(list(DISHES.items()))
    people = rng.randint(2, 8); people2 = people + rng.choice([1, 2, 3])
    turns = [
        ("user", f"I'm {name} in {city}. Making {dish} for {people} people tonight. "
                 f"How much {ing} do I need?"),
        ("assistant", f"For {people} people, take about {per * people} g of {ing} "
                      f"({per} g per person), {name}. Small tip: {tip}. "
                      f"Want the full steps or just quantities?"),
        ("user", f"Wait, {people2} people now — my cousins are also coming. "
                 f"And less spicy please, kids will eat too."),
        ("assistant", f"No problem! For {people2} people use {per * people2} g of "
                      f"{ing}. Keep green chillies and red chilli powder to half, "
                      f"and serve extra spice separately for adults — best of both worlds."),
        ("user", "What if some is left over? Can I keep it for tomorrow lunch?"),
        ("assistant", "Yes — cool it quickly, refrigerate in a clean closed box, "
                      "and reheat it properly tomorrow (steaming hot, not just warm). "
                      "Eat it within a day. If it smells off, don't risk it."),
    ]
    return _row("en", turns, ["cooking", "correction", "follow_up", "casual"])


TOPICS = {
    "photosynthesis": ("plants use sunlight, water and air to make their food and release oxygen",
                       "a leaf is like a tiny kitchen using sunlight as its stove",
                       "What gas do plants release during photosynthesis?", "oxygen"),
    "fractions": ("a fraction shows equal parts of a whole, like 3/4 means 3 of 4 equal parts",
                  "sharing a pizza equally among 4 friends",
                  "Which is bigger, 1/2 or 1/4?", "1/2"),
    "gravity": ("gravity is the pull that attracts objects toward each other, which is why things fall down",
                "Earth pulling a dropped ball toward itself",
                "Why does a ball fall down and not up?", "Earth's gravity pulls it down"),
    "the water cycle": ("water evaporates, forms clouds, falls as rain and collects again, in a loop",
                        "steam from hot chai rising and condensing on a lid",
                        "What is evaporation?", "water turning into vapour"),
    "electricity": ("electricity is the flow of tiny charged particles through a conductor like a wire",
                    "water flowing through a pipe",
                    "Name one good conductor of electricity.", "copper"),
    "the Indian Constitution": ("it is the supreme rulebook of India, adopted in 1950, defining rights and how the country is governed",
                                "the rulebook of a game everyone must follow",
                                "In which year was the Constitution adopted?", "1950"),
    "osmosis": ("water moves across a semi-permeable membrane toward the side with more dissolved substances",
                "raisins swelling when soaked in water",
                "Why do raisins swell in water?", "water moves into them by osmosis"),
    "percentage": ("a percentage is a part out of 100, so 25% means 25 out of every 100",
                   "marks out of 100 in an exam",
                   "What is 10% of 200?", "20"),
}


def study(rng):
    name, city = _who(rng)
    topic, (explain, example, quiz, answer) = rng.choice(list(TOPICS.items()))
    cls = rng.randint(5, 12)
    wrong = rng.choice(["I don't know", "hmm, not sure", "maybe the opposite?"])
    turns = [
        ("user", f"Hi, {name} here from {city}, class {cls}. I don't understand "
                 f"{topic} at all. Simple words please."),
        ("assistant", f"Of course, {name}. Simply put: {explain}. "
                      f"Think of it like {example}. Does that picture make sense so far?"),
        ("user", "A little. Can you test me with one question?"),
        ("assistant", f"Let's try: {quiz} Take your time."),
        ("user", wrong),
        ("assistant", f"No worries, that's exactly how learning works. The answer is: "
                      f"**{answer}**. Remember the example — {example} — and it will stick. "
                      f"Want one more practice question or a 3-line revision note?"),
        ("user", "Revision note, short one."),
        ("assistant", f"**{topic.capitalize()} in 3 lines:**\n1. {explain.capitalize()}.\n"
                      f"2. Example: {example}.\n3. Exam tip: write the definition first, "
                      f"then the example — that order earns marks."),
    ]
    return _row("en", turns, ["study", "quiz", "follow_up", "casual"])


def budget(rng):
    name, city = _who(rng)
    income = rng.choice([18000, 22000, 25000, 30000, 35000, 40000, 50000])
    rent = rng.choice([5000, 6000, 7000, 8000, 10000, 12000])
    goal = rng.choice([20000, 30000, 50000, 60000, 100000])
    save = rng.choice([2000, 3000, 4000, 5000, 6000])
    months = -(-goal // save)
    save2 = save + 1000; months2 = -(-goal // save2)
    item = rng.choice(["a laptop", "a bike down payment", "an emergency fund",
                       "a course fee", "my sister's wedding gift"])
    turns = [
        ("user", f"I'm {name}, living in {city}. Salary ₹{income:,}, rent ₹{rent:,}. "
                 f"I want to save ₹{goal:,} for {item}. If I save ₹{save:,} a month, how long?"),
        ("assistant", f"At ₹{save:,} a month, ₹{goal:,} takes about **{months} months**, "
                      f"{name}. After rent you have ₹{income - rent:,} left, so "
                      f"₹{save:,} saving leaves ₹{income - rent - save:,} for food, "
                      f"travel and bills. Tight but doable — shall we list your fixed expenses?"),
        ("user", f"What if I push it to ₹{save2:,} a month?"),
        ("assistant", f"Then it's about **{months2} months** — you finish "
                      f"{months - months2} month(s) sooner. The extra ₹1,000 usually "
                      f"comes from food delivery or subscriptions; check those first "
                      f"before cutting anything important."),
        ("user", "Okay, summarise in one line for my notes app."),
        ("assistant", f"Save ₹{save2:,}/month → ₹{goal:,} for {item} in ~{months2} months; "
                      f"rent ₹{rent:,} of ₹{income:,} salary, {name}."),
    ]
    return _row("en", turns, ["money", "follow_up", "calculation"])


def job(rng):
    name, city = _who(rng)
    role = rng.choice(["data analyst", "frontend developer", "support executive",
                       "warehouse associate", "sales associate", "accountant",
                       "content writer", "QA tester"])
    years = rng.randint(0, 5)
    skill = rng.choice(["Excel", "Python", "SQL", "React", "Tally",
                        "customer handling", "Power BI", "manual testing"])
    turns = [
        ("user", f"Hi, I'm {name} from {city}, applying for {role} roles. "
                 f"I have {years} year(s) experience and know {skill}. "
                 f"Write one strong resume line for me."),
        ("assistant", f"Try this, {name}: \"{role.capitalize()} with {years} year(s) of "
                      f"experience, skilled in {skill}, known for accurate, on-time "
                      f"delivery and clear communication.\" Add one number from your "
                      f"work (reports, customers, tickets) to make it even stronger."),
        ("user", "Shorter please, and a bit less formal."),
        ("assistant", f"\"{role.capitalize()} • {years} yr experience • {skill} • "
                      f"reliable, quick learner, team player.\" Short and human. "
                      f"Want a matching one-line summary for LinkedIn too?"),
        ("user", "Yes, and one interview question I should practise."),
        ("assistant", f"LinkedIn line: \"{name} | {role.capitalize()} | {skill} | {city}\".\n"
                      f"Practise this: \"Tell me about a difficult task and how you handled it.\" "
                      f"Answer with situation → what you did → result. Shall we do a mock round?"),
    ]
    return _row("en", turns, ["career", "follow_up", "casual"])


ISSUES = {
    "my phone battery drains very fast": (
        "Check Settings → Battery to see which app uses the most; update apps, "
        "turn off always-on location for apps that don't need it, and restart once.",
        "If one app tops the list, clear its cache or reinstall it. Also try a "
        "different charger/cable — a weak cable can look like a battery problem."),
    "Wi-Fi keeps disconnecting at home": (
        "Restart the router (off for 30 seconds), move closer to it, and forget + "
        "rejoin the network on your phone.",
        "If it still drops, check if it happens on all devices. All devices = router/"
        "provider issue; only yours = phone issue. Note the times and tell your provider."),
    "my laptop has become very slow": (
        "Restart it, close heavy browser tabs, check storage (keep at least 15% free), "
        "and disable startup apps you don't need.",
        "Next, run your antivirus scan and update the system. If it's still slow with "
        "few apps open, the disk or RAM may need a service-centre check."),
    "WhatsApp photos are not downloading": (
        "Check your internet, free up phone storage, and in WhatsApp settings allow "
        "media auto-download on Wi-Fi.",
        "Still stuck? Update WhatsApp, restart the phone, and check that date/time is "
        "set to automatic — wrong time breaks downloads surprisingly often."),
    "my UPI payment is stuck on pending": (
        "Don't pay again immediately. Check your bank/UPI app history and wait — "
        "pending payments usually succeed or auto-refund within a few hours to 2–3 working days.",
        "If money left your account and 3 working days passed, raise a dispute in the "
        "UPI app with the transaction ID. Never share OTP or PIN with anyone claiming to help."),
}


def tech_help(rng):
    name, city = _who(rng)
    issue, (step1, step2) = rng.choice(list(ISSUES.items()))
    device = rng.choice(["Android phone", "iPhone", "laptop", "tablet"])
    turns = [
        ("user", f"Hi, {name} from {city} here. {issue.capitalize()} on my {device}. "
                 f"What should I try first?"),
        ("assistant", f"Start simple, {name}: {step1} Tell me what happens after that."),
        ("user", "Tried that... still same problem."),
        ("assistant", f"Okay, next level: {step2}"),
        ("user", "And how do I stop it happening again?"),
        ("assistant", "Keep the system and apps updated, restart the device once a "
                      "week, and don't install apps from random links. Small habits, "
                      "fewer headaches. Anything else acting up?"),
    ]
    return _row("en", turns, ["tech_help", "follow_up", "troubleshooting"])


def message_draft(rng):
    name, city = _who(rng)
    who, purpose = rng.choice([
        ("my landlord", "the tap in the kitchen is leaking and needs a plumber"),
        ("my manager", "I need one day leave tomorrow for a family function"),
        ("my teacher", "I will submit the assignment one day late due to fever"),
        ("my customer", "your order will reach one day later than promised"),
        ("our housing society group", "the lift will be under maintenance on Sunday morning"),
        ("my team lead", "the report will be ready by tomorrow evening, not today"),
    ])
    turns = [
        ("user", f"I'm {name} in {city}. Draft a polite WhatsApp message to {who}: "
                 f"{purpose}."),
        ("assistant", f"Here you go, {name}:\n\n\"Hello, this is {name}. I wanted to "
                      f"inform you that {purpose}. Sorry for any inconvenience, and "
                      f"thank you for understanding. Please let me know if you need "
                      f"anything from my side.\""),
        ("user", "Make it shorter and more casual."),
        ("assistant", f"\"Hi, {name} here. Just informing — {purpose}. Thanks for "
                      f"understanding!\" Short, friendly, done."),
        ("user", "Add a Hindi greeting at the start, rest same."),
        ("assistant", f"\"नमस्ते, {name} here. Just informing — {purpose}. "
                      f"Thanks for understanding!\""),
    ]
    return _row("en", turns, ["drafting", "follow_up", "tone_change"])


def shopping(rng):
    name, city = _who(rng)
    product = rng.choice(["a phone", "a laptop for studies", "headphones",
                          "a mixer grinder", "a cycle", "a smartwatch",
                          "a washing machine", "running shoes"])
    budget = rng.choice([1500, 3000, 5000, 10000, 15000, 25000, 40000])
    budget2 = budget + rng.choice([1000, 2000, 5000])
    use = rng.choice(["daily use", "online classes", "office work",
                      "my parents", "travel", "gaming on weekends"])
    turns = [
        ("user", f"Hi, {name} from {city}. I want to buy {product} for {use}, "
                 f"budget ₹{budget:,}. What should I look for?"),
        ("assistant", f"For {product} at ₹{budget:,}, {name}, prioritise: build quality "
                      f"and warranty first, then the one feature you'll use daily for "
                      f"{use}, and avoid paying for extras you won't touch. Compare at "
                      f"least 3 options and read recent reviews, not just ratings."),
        ("user", f"Actually I can stretch to ₹{budget2:,}. Does that change things?"),
        ("assistant", f"Yes, a bit — at ₹{budget2:,} you usually get a better warranty "
                      f"tier or one meaningful upgrade. Spend the extra on durability/"
                      f"service network in {city}, not on looks. Want a checklist to "
                      f"take to the shop?"),
        ("user", "Yes please, short checklist."),
        ("assistant", f"Checklist: 1) Warranty terms in writing 2) Service centre near "
                      f"{city} 3) Return/exchange window 4) Total cost incl. accessories "
                      f"5) Bill with GST. Tick these and you won't regret the purchase."),
    ]
    return _row("en", turns, ["shopping", "correction", "follow_up"])


def coding(rng):
    name, city = _who(rng)
    a, b = rng.randint(3, 40), rng.randint(2, 15)
    task = rng.choice(["sum", "product", "average"])
    if task == "sum":
        code = f"def total(a, b):\n    return a + b\n\nprint(total({a}, {b}))"
        result = a + b; err = "TypeError: can only concatenate str (not \"int\") to str"
        fix = "convert inputs with int() before adding"
    elif task == "product":
        code = f"def multiply(a, b):\n    return a * b\n\nprint(multiply({a}, {b}))"
        result = a * b; err = "NameError: name 'multiply' is not defined"
        fix = "define the function before calling it (order matters)"
    else:
        code = f"def average(a, b):\n    return (a + b) / 2\n\nprint(average({a}, {b}))"
        result = (a + b) / 2; err = "ZeroDivisionError: division by zero"
        fix = "check the count is not zero before dividing"
    turns = [
        ("user", f"I'm {name} from {city}, learning Python. Write a function for "
                 f"{task} of {a} and {b}, with output."),
        ("assistant", f"Sure, {name}:\n```python\n{code}\n```\nOutput: `{result}`"),
        ("user", f"I tried my own version and got: {err}. Why?"),
        ("assistant", f"That error means Python hit something it can't do as written. "
                      f"Fix: {fix}. Change that one thing and run again — tell me the new output."),
        ("user", "Works now! Explain in one line what the function does."),
        ("assistant", f"It takes two numbers, computes their {task}, and returns the "
                      f"result so you can reuse it anywhere. Nice debugging, {name}!"),
    ]
    return _row("en", turns, ["coding", "debugging", "follow_up"])


def small_business(rng):
    name, city = _who(rng)
    biz = rng.choice(["a kirana shop", "a tuition class", "a home bakery",
                      "a mobile recharge shop", "a tailoring shop",
                      "an online saree store", "a tiffin service"])
    cost = rng.choice([40, 60, 80, 100, 150, 200, 300])
    price = cost + rng.choice([20, 30, 50, 80, 100])
    margin = round((price - cost) / price * 100)
    turns = [
        ("user", f"Hi, I'm {name} from {city}, running {biz}. One item costs me "
                 f"₹{cost} and I sell at ₹{price}. What's my margin?"),
        ("assistant", f"You make ₹{price - cost} per item, {name} — that's about "
                      f"**{margin}% margin** on the selling price. Healthy for most "
                      f"small businesses if volume is steady."),
        ("user", "Write a short WhatsApp offer message for my customers."),
        ("assistant", f"\"Namaste! {name} here from {city}. Fresh stock available at "
                      f"₹{price} only. Limited pieces — reply to this message to book "
                      f"yours. Thank you for supporting local business!\""),
        ("user", "Make it in Hinglish, more friendly."),
        ("assistant", f"\"Namaste doston! {city} mein fresh stock aa gaya hai, sirf "
                      f"₹{price} mein. Jaldi book karo, pieces limited hain. "
                      f"Local business ko support karne ke liye dhanyavaad!\""),
    ]
    return _row("hi", turns, ["small_business", "code_mixed", "follow_up", "casual"])


PHRASES = {  # code -> (name, hello, thanks, how_are_you, how_much, station)
    "hi": ("Hindi", "नमस्ते", "धन्यवाद", "आप कैसे हैं?", "यह कितने का है?", "स्टेशन कहाँ है?"),
    "te": ("Telugu", "నమస్కారం", "ధన్యవాదాలు", "మీరు ఎలా ఉన్నారు?", "ఇది ఎంత?", "స్టేషన్ ఎక్కడ ఉంది?"),
    "ta": ("Tamil", "வணக்கம்", "நன்றி", "நீங்கள் எப்படி இருக்கிறீர்கள்?", "இது எவ்வளவு?", "நிலையம் எங்கே இருக்கிறது?"),
    "bn": ("Bengali", "নমস্কার", "ধন্যবাদ", "আপনি কেমন আছেন?", "এটার দাম কত?", "স্টেশন কোথায়?"),
    "mr": ("Marathi", "नमस्कार", "धन्यवाद", "तुम्ही कसे आहात?", "हे कितीला आहे?", "स्टेशन कुठे आहे?"),
    "kn": ("Kannada", "ನಮಸ್ಕಾರ", "ಧನ್ಯವಾದಗಳು", "ನೀವು ಹೇಗಿದ್ದೀರಿ?", "ಇದು ಎಷ್ಟು?", "ನಿಲ್ದಾಣ ಎಲ್ಲಿದೆ?"),
    "ml": ("Malayalam", "നമസ്കാരം", "നന്ദി", "സുഖമാണോ?", "ഇതിന് എത്രയാണ്?", "സ്റ്റേഷൻ എവിടെയാണ്?"),
    "gu": ("Gujarati", "નમસ્તે", "આભાર", "તમે કેમ છો?", "આ કેટલાનું છે?", "સ્ટેશન ક્યાં છે?"),
    "pa": ("Punjabi", "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ", "ਧੰਨਵਾਦ", "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?", "ਇਹ ਕਿੰਨੇ ਦਾ ਹੈ?", "ਸਟੇਸ਼ਨ ਕਿੱਥੇ ਹੈ?"),
    "ur": ("Urdu", "السلام علیکم", "شکریہ", "آپ کیسے ہیں؟", "یہ کتنے کا ہے؟", "اسٹیشن کہاں ہے؟"),
    "de": ("German", "Hallo", "Vielen Dank", "Wie geht es Ihnen?", "Was kostet das?", "Wo ist der Bahnhof?"),
}


def language_learning(rng):
    name, city = _who(rng)
    code, (lname, hello, thanks, how, price, station) = rng.choice(list(PHRASES.items()))
    reason = rng.choice(["I am shifting there for work", "my in-laws speak it",
                         "I travel there often", "I just love the language",
                         "my new job needs it"])
    turns = [
        ("user", f"Hi, I'm {name} from {city}. Teach me basic {lname} — {reason}. "
                 f"Start with greeting and thank you."),
        ("assistant", f"Great choice, {name}! In {lname}:\n- Hello: **{hello}**\n"
                      f"- Thank you: **{thanks}**\n- How are you?: **{how}**\n"
                      f"Try greeting me back in {lname}."),
        ("user", f"{hello}! Did I get it right? Also how do I ask the price of something?"),
        ("assistant", f"Perfect, {name}! For price, say: **{price}** — very useful in "
                      f"markets. And if you're lost: **{station}** (where is the station?)."),
        ("user", "Nice. Give me a tiny practice dialogue I can repeat daily."),
        ("assistant", f"Daily 30-second drill:\n1. {hello}\n2. {how}\n3. {price}\n"
                      f"4. {thanks}\nSay it aloud each morning; in a week it will feel natural."),
    ]
    return _row(code, turns, ["language_learning", "native_script", "follow_up"])


def document_help(rng):
    name, city = _who(rng)
    doc, term, meaning = rng.choice([
        ("rent agreement", "lock-in period",
         "the minimum time before either side can end the agreement without penalty"),
        ("job offer letter", "probation period",
         "the initial months where the company reviews your work before confirming you"),
        ("loan document", "processing fee",
         "a one-time charge by the bank for handling your loan application"),
        ("insurance policy", "waiting period",
         "the time after buying the policy before certain claims become valid"),
        ("creator agreement", "usage rights",
         "where and how long the brand can use your content"),
    ])
    turns = [
        ("user", f"I'm {name} in {city}. My {doc} mentions '{term}'. What does it mean, simply?"),
        ("assistant", f"Simply put, {name}: **{term}** means {meaning}. "
                      f"(General explanation only, not legal advice — for big decisions, "
                      f"a local professional should review the full document.)"),
        ("user", "What should I check before signing?"),
        ("assistant", f"Check four things: 1) names and amounts are correct, 2) dates "
                      f"and duration, 3) what happens if you exit early, 4) any blank "
                      f"spaces — never sign with blanks. Ask for a copy for yourself."),
        ("user", "Draft one polite question I can ask them about this clause."),
        ("assistant", f"\"Hello, could you please explain the {term} clause in simple "
                      f"words, and confirm what happens if either side wants to end "
                      f"this early? Thank you.\" — polite, clear, and it creates a written record."),
    ]
    return _row("en", turns, ["documents", "follow_up", "clarification"])


def wellness(rng):
    name, city = _who(rng)
    issue, tip, tip2 = rng.choice([
        ("I sleep very late because of my phone",
         "keep the phone outside the bed 30 minutes before sleep and dim lights",
         "a fixed wake-up time, even on Sundays, fixes the cycle faster than forcing early sleep"),
        ("my eyes strain from laptop work all day",
         "follow 20-20-20: every 20 minutes, look 20 feet away for 20 seconds",
         "keep the screen an arm's length away and slightly below eye level"),
        ("I sit all day and my back feels stiff",
         "stand and walk 2 minutes every hour; a short walk after lunch helps a lot",
         "check chair height — feet flat, screen at eye level, lower back supported"),
        ("I forget to drink water during work",
         "keep a 1-litre bottle on your desk and finish it twice a day",
         "link water to habits: a glass after waking, with meals, and after walks"),
    ])
    turns = [
        ("user", f"Hi, {name} from {city}. {issue}. Any simple fix?"),
        ("assistant", f"Very common, {name}. Start with this: {tip}. Small, but it works "
                      f"if you do it daily for a week."),
        ("user", "Hmm, my schedule is quite packed though."),
        ("assistant", f"Then shrink it, don't drop it: {tip2}. Two minutes done daily "
                      f"beats a perfect routine done never. (General wellness tips only — "
                      f"if pain or symptoms persist, please see a doctor.)"),
        ("user", "Okay, I'll try for a week. Remind me the main point in one line."),
        ("assistant", f"One line: {tip.capitalize()}. Tell me after a week how it went, {name}."),
    ]
    return _row("en", turns, ["wellness", "follow_up", "casual"])


def planning(rng):
    name, city = _who(rng)
    tasks = rng.sample(["finish assignment", "buy groceries", "call home",
                        "revise notes", "pay electricity bill", "book train ticket",
                        "clean room", "prepare presentation", "visit bank",
                        "exercise"], 4)
    hours = rng.randint(3, 8)
    turns = [
        ("user", f"I'm {name} in {city}. Today I must: {', '.join(tasks)}. "
                 f"I have about {hours} free hours. Plan my day?"),
        ("assistant", f"Let's order by deadline + energy, {name}:\n"
                      f"1. {tasks[0].capitalize()} (hardest first, fresh mind)\n"
                      f"2. {tasks[1].capitalize()}\n3. Break + food\n"
                      f"4. {tasks[2].capitalize()}\n5. {tasks[3].capitalize()}\n"
                      f"That fits in {hours} hours with buffer. Start with task 1 now?"),
        ("user", f"Actually {tasks[3]} is urgent, deadline today evening."),
        ("assistant", f"Good catch — move **{tasks[3]}** to the top, then {tasks[0]}, "
                      f"then the rest. Urgent first, important next, everything else after."),
        ("user", "Done with the urgent one! What's next, quickly."),
        ("assistant", f"Well done, {name}! Next: {tasks[0]}. Set a 45-minute timer, "
                      f"phone on silent. I'll be here when you finish."),
    ]
    return _row("en", turns, ["planning", "correction", "follow_up"])


def casual_chat(rng):
    name, city = _who(rng)
    mood = rng.choice(["bored at home", "tired after a long week",
                       "happy, got good news today", "missing home food",
                       "stuck indoors because of rain", "free this Sunday"])
    idea = rng.choice(["make masala chai and call an old friend",
                       "watch a feel-good movie with snacks",
                       "cook one simple dish you love",
                       "go for an evening walk and buy something small",
                       "listen to old songs and organise your photos",
                       "learn one small thing on YouTube for 20 minutes"])
    turns = [
        ("user", f"Hey, {name} here from {city}. I'm {mood}. Any idea to make the day better?"),
        ("assistant", f"Hey {name}! How about this: {idea}. Low effort, high mood-lift. "
                      f"Does that sound like your kind of plan?"),
        ("user", "Sounds good but budget is tight this month."),
        ("assistant", "Then keep it home-style: chai + a free movie/songs + a call home. "
                      "Honestly the best evenings are usually the cheap ones."),
        ("user", "True that. Okay doing it. Thanks!"),
        ("assistant", f"Enjoy, {name}! Tell me tomorrow how it went. "
                      f"Hope the rest of your day feels lighter."),
    ]
    return _row("en", turns, ["casual", "follow_up", "encouragement"])


def clarification(rng):
    name, city = _who(rng)
    vague, options, detail, result = rng.choice([
        ("Write something for my shop", "a poster, a WhatsApp offer, or a price list",
         "a WhatsApp offer for Diwali, 20% off on sweets",
         "\"Diwali special! 20% off on all sweets at our shop. Order today, "
         "fresh stock daily. Happy Diwali to you and your family!\""),
        ("Help me with my resume", "summary, experience bullets, or skills section",
         "experience bullets for a sales job, 2 years",
         "\"• Handled 50+ customers daily and maintained billing accuracy\n"
         "• Achieved monthly sales targets consistently\n"
         "• Trained 3 new staff members on store processes\""),
        ("Plan my study", "daily timetable, revision plan, or topic list",
         "revision plan, exam in 10 days, 3 subjects",
         "\"Days 1–6: one subject every 2 days with notes. Days 7–9: mock tests + "
         "weak topics. Day 10: light revision only, sleep early.\""),
        ("Write a message", "to a friend, office, or customer",
         "to my friend, inviting him home for dinner Sunday",
         "\"Hey! Dinner at my place this Sunday, 7 pm. Mom is making biryani. "
         "Don't be late like last time!\""),
    ])
    turns = [
        ("user", f"Hi, I'm {name} from {city}. {vague}."),
        ("assistant", f"Happy to help, {name}! Just so I make the right thing: do you "
                      f"want {options}? And any detail I should include?"),
        ("user", f"{detail.capitalize()}, please."),
        ("assistant", f"Here you go:\n\n{result}\n\nWant any change in tone or length?"),
        ("user", "Perfect, no change. Thanks!"),
        ("assistant", f"Anytime, {name}! Good luck with it."),
    ]
    return _row("en", turns, ["clarification", "follow_up", "casual"])


def memory_correction(rng):
    name, city = _who(rng)
    city2 = rng.choice([c for c in CITIES if c != city])
    style = rng.choice(["short answers", "detailed answers with examples",
                        "answers in simple English", "bullet points"])
    topic = rng.choice(["saving money", "learning Python", "exam preparation",
                        "finding a job", "staying fit"])
    turns = [
        ("user", f"Hi, I'm {name}. I live in {city} and I prefer {style}. "
                 f"Help me with {topic}."),
        ("assistant", f"Noted, {name} from {city}: {style} it is. For {topic}, "
                      f"the first step is one small action today — shall I suggest it?"),
        ("user", f"Wait, correction — I moved to {city2} last month, not {city}."),
        ("assistant", f"Oh, sorry {name} — my mistake for using the old city. "
                      f"Updated: you're in {city2} now, and I'll keep {style}. "
                      f"How is {city2} treating you?"),
        ("user", "Good! Now give that first step for my goal."),
        ("assistant", f"For {topic} in {city2}: spend 20 minutes today on the easiest "
                      f"starting piece, note what you did, and repeat tomorrow. "
                      f"Consistency first, intensity later, {name}."),
    ]
    return _row("en", turns, ["memory", "correction", "follow_up", "casual"])


def transform(rng):
    name, city = _who(rng)
    topic, long_ans, short_ans, example = rng.choice([
        ("compound interest",
         "Compound interest means you earn interest not only on your original money "
         "but also on the interest already earned, so growth speeds up over time.",
         "Interest on interest — your money grows faster over time.",
         "₹10,000 at 10% yearly becomes ₹11,000, then ₹12,100 — the extra ₹100 is interest on interest."),
        ("inflation",
         "Inflation is the general rise in prices over time, which means the same "
         "money buys less than before.",
         "Prices rising over time, so money buys less.",
         "If a ₹50 meal becomes ₹55 next year, that's inflation at work."),
        ("a budget",
         "A budget is a plan that assigns your income to spending, saving and goals "
         "before the month begins, so money goes where you decide.",
         "A plan for your money before you spend it.",
         "₹30,000 income split into rent, food, travel and ₹5,000 savings."),
        ("recycling",
         "Recycling means processing used materials like paper, plastic and metal "
         "into new products instead of throwing them away.",
         "Turning waste materials into new products.",
         "Old newspapers becoming new notebooks."),
    ])
    turns = [
        ("user", f"I'm {name} from {city}. Explain {topic} in detail."),
        ("assistant", f"{long_ans} It matters in daily life because small changes "
                      f"compound into big differences over months and years, {name}."),
        ("user", "Too long. Shorter."),
        ("assistant", short_ans),
        ("user", "Now one example, that's it."),
        ("assistant", f"Example: {example}"),
        ("user", "Perfect. And say thank you in Hindi and Telugu."),
        ("assistant", "धन्यवाद (Hindi) • ధన్యవాదాలు (Telugu). Anytime, "
                      f"{name}!"),
    ]
    return _row("en", turns, ["transformation", "follow_up", "casual"])


def family_home(rng):
    name, city = _who(rng)
    event = rng.choice(["Diwali", "Eid", "Pongal", "Onam", "Christmas",
                        "a housewarming", "my parents' anniversary"])
    guests = rng.randint(4, 20); guests2 = guests + rng.choice([2, 4, 6])
    per = rng.choice([150, 200, 250, 300])
    turns = [
        ("user", f"Hi, {name} from {city}. {event.capitalize()} at home, "
                 f"{guests} guests expected. Food budget per person ₹{per}. Total?"),
        ("assistant", f"For {guests} guests at ₹{per} each, that's **₹{guests * per:,}** "
                      f"for food, {name}. Add ~10% buffer for sweets/drinks and you're safe."),
        ("user", f"Update: {guests2} guests now. Relatives are bringing friends too!"),
        ("assistant", f"Ha, classic! New total: {guests2} × ₹{per} = **₹{guests2 * per:,}**. "
                      f"Tip: one big rice dish + one dal/curry + salad stretches furthest "
                      f"when guest count grows."),
        ("user", "Give me a simple shopping list heads-up, categories only."),
        ("assistant", "Categories: rice/roti flour, dal + one vegetable curry, salad, "
                      "sweets, drinks, disposable plates if needed, and ice. "
                      "Buy perishables last, a day before."),
    ]
    return _row("en", turns, ["family", "correction", "calculation", "follow_up"])


def student_abroad(rng):
    name = rng.choice(NAMES)
    city = rng.choice(["Berlin", "Munich", "Hamburg", "Cologne"])
    hours = rng.choice([10, 12, 15, 20])
    wage = rng.choice([13, 14, 15, 16])
    turns = [
        ("user", f"Hi, I'm {name}, an Indian student in {city}. I work {hours} hours "
                 f"a week at €{wage}/hour. Roughly my monthly income?"),
        ("assistant", f"Roughly {hours} × €{wage} × 4.33 weeks ≈ **€{round(hours * wage * 4.33):,} "
                      f"a month** before any deductions, {name}. Actual pay depends on "
                      f"your contract and tax class — your payslip is the final word."),
        ("user", "Teach me one polite German line for my workplace."),
        ("assistant", "\"Guten Morgen, wie kann ich helfen?\" — Good morning, how can I "
                      "help? Polite, useful everywhere. And \"Vielen Dank\" for thank you."),
        ("user", "And a budget tip for students here?"),
        ("assistant", "Cook most meals, use the semester ticket fully, and keep a small "
                      "fixed savings transfer right after salary day. Berlin student "
                      "life gets much easier with those three habits."),
    ]
    return _row("de", turns, ["student_life", "german", "follow_up", "calculation"])


def code_mixed(rng):
    name, city = _who(rng)
    style = rng.choice(["hinglish", "tenglish"])
    if style == "hinglish":
        turns = [
            ("user", f"Hi, main {name} hoon, {city} se. Kal interview hai, "
                     f"thoda nervous feel ho raha hai. Kya karun?"),
            ("assistant", f"Bilkul normal hai, {name}. Aaj raat sirf 3 cheezein revise "
                          f"karo: apna introduction, ek project/story, aur company ke "
                          f"baare mein 2 lines. Phir phone side mein rakh ke so jao."),
            ("user", "Introduction kaise start karun? English mein bolna hai."),
            ("assistant", f"Simple rakho: \"Hello, I am {name} from {city}. I enjoy "
                          f"learning new things and I am excited about this role.\" "
                          f"Slow bolo, smile rakho — confidence wahi se aata hai."),
            ("user", "Thanks yaar, ab thoda better feel ho raha hai."),
            ("assistant", "All the best! Interview ke baad batana kaisa gaya. "
                          "Tum kar loge, pakka."),
        ]
        return _row("hi", turns, ["code_mixed", "hinglish", "casual", "follow_up"])
    turns = [
        ("user", f"Hi, nenu {name}, {city} nunchi. Repu exam undi, "
                 f"konchem tension ga undi. Em cheyyali?"),
        ("assistant", f"Tension normal ye, {name}. Ippudu kotha topics vaddu — "
                      f"already chadivina vatini revise cheyyi, important formulas "
                      f"oka page meeda raayi, tarvata early ga paduko."),
        ("user", "Revision ki time takkuva undi, only 2 hours."),
        ("assistant", "2 hours chaalu: 1 hour weak topics, 40 minutes previous "
                      "questions, 20 minutes formulas recap. Madhyalo chinna break teesuko."),
        ("user", "Okay, thanks anna! Konchem confidence vachindi."),
        ("assistant", "All the best! Exam ayyaka ela rasavo cheppu. Nuvvu cheyagalavu."),
    ]
    return _row("te", turns, ["code_mixed", "tenglish", "casual", "follow_up"])


FAMILIES = [travel, cooking, study, budget, job, tech_help, message_draft,
            shopping, coding, small_business, language_learning,
            document_help, wellness, planning, casual_chat, clarification,
            memory_correction, transform, family_home, student_abroad,
            code_mixed]


def natural_conversations(rng, target=11200):
    """Generate ``target`` unique-first-prompt multi-turn conversations."""
    out, seen_first = [], set()
    attempts = 0
    while len(out) < target and attempts < target * 30:
        attempts += 1
        r = FAMILIES[len(out) % len(FAMILIES)](rng) if attempts % 7 else \
            rng.choice(FAMILIES)(rng)
        first = r["messages"][1]["content"]
        if first in seen_first:
            continue
        seen_first.add(first)
        out.append(r)
    return out
