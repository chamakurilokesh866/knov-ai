#!/usr/bin/env python3
"""v0.4 expansion for WiseNtry AI scratch SFT: more natural multi-turn
conversations (new scenario families), new categories (finance_money,
data_analytics, health_wellness, creative_writing, government_services,
world_languages) and new languages (Konkani, Dogri, Arabic, French,
Spanish, Russian).

Honest provenance: authored scenario templates with programmatically
varied names, cities, numbers and phrasing, computed correct answers,
same ``templated_authored_seed`` source label as the rest of the corpus.
No teacher model, no real user chats, no scraped text.
"""
from __future__ import annotations
import itertools

SYSTEM = ("You are WiseNtry AI. Answer helpfully, in the user's language and "
          "script, with detail by default and honest uncertainty.")

NAMES = ["Lokesh", "Ananya", "Priya", "Arjun", "Sneha", "Rahul", "Kavya",
         "Vikram", "Meera", "Aditya", "Divya", "Kiran", "Nisha", "Ravi",
         "Pooja", "Suresh", "Aisha", "Manoj", "Rekha", "Nikhil", "Farhan",
         "Shruti", "Deepak", "Lakshmi", "Imran", "Tanvi", "Gopal", "Ritu",
         "Sanjay", "Geeta", "Varun", "Shalini", "Karthik", "Anjali",
         "Rohit", "Mala", "Sameer", "Ishita", "Pranav", "Zoya", "Harsha",
         "Keerthi", "Mohan", "Sana", "Tejas", "Vidya", "Yash", "Chitra"]
CITIES = ["Hyderabad", "Bengaluru", "Chennai", "Mumbai", "Delhi", "Kolkata",
          "Pune", "Ahmedabad", "Kochi", "Jaipur", "Lucknow", "Indore",
          "Vijayawada", "Coimbatore", "Nagpur", "Surat", "Patna", "Bhopal",
          "Mysuru", "Madurai", "Visakhapatnam", "Thiruvananthapuram",
          "Guwahati", "Chandigarh", "Berlin", "Munich", "Hamburg",
          "Warangal", "Tirupati", "Mangalore"]
OPENERS = ["Hi", "Hello", "Hey", "Namaste", "Hi there", "Hello hello",
           "Good morning", "Good evening"]


def _single(category, language, user, assistant, tags):
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}],
            "category": category, "language": language,
            "source": "templated_authored_seed", "tags": tags}


def _multi(language, turns, tags):
    msgs = [{"role": "system", "content": SYSTEM}]
    for role, text in turns:
        msgs.append({"role": role, "content": text})
    return {"messages": msgs, "category": "natural_conversation",
            "language": language, "source": "templated_authored_seed",
            "tags": ["multi_turn", "natural_conversation"] + tags}


def _who(rng):
    return rng.choice(NAMES), rng.choice(CITIES)


# ---------------- New natural conversation families ----------------

def exam_plan(rng):
    name, city = _who(rng)
    subject = rng.choice(["Data Structures", "DBMS", "Operating Systems",
                          "Statistics", "Machine Learning", "Physics",
                          "Chemistry", "Accountancy", "History", "Biology"])
    days = rng.randint(5, 45); hours = rng.choice([2, 3, 4, 5, 6])
    weak = rng.choice(["formulas", "previous-year questions", "theory",
                       "numericals", "diagrams", "definitions"])
    total = days * hours
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. My {subject} "
                 f"exam is in {days} days and I can study {hours} hours a day. "
                 f"Can you make a plan?"),
        ("assistant", f"Sure, {name}. That's {days} × {hours} = {total} study "
                      f"hours. Split it: 50% core topics, 30% practice "
                      f"questions, 20% revision. Keep the last 2 days only "
                      f"for revision and one full mock test."),
        ("user", f"Honestly my weak part is {weak}. I keep avoiding it."),
        ("assistant", f"Then start each day with 45 minutes of {weak} while "
                      f"your mind is fresh, then move to easier topics. "
                      f"Avoiding it makes it scarier; small daily doses fix it."),
        ("user", rng.choice(["Wait, exam got postponed by a week. Does the "
                             "plan change much?",
                             "Actually I have a family function for 2 days "
                             "in between. Adjust please."])),
        ("assistant", f"No problem — keep the same structure and use the extra "
                      f"time for one more mock test plus weak-topic revision. "
                      f"Don't add new topics at the end; depth beats breadth "
                      f"now. Tell me your syllabus units and I'll sequence them."),
    ]
    return _multi("en", turns, ["study", "follow_up", "correction", "casual"])


def rent_flat(rng):
    name, city = _who(rng)
    bhk = rng.choice([1, 2, 3]); rent = rng.choice(
        [9000, 12000, 15000, 18000, 22000, 26000, 32000])
    deposit_months = rng.choice([2, 3, 6, 10])
    deposit = rent * deposit_months
    maint = rng.choice([1000, 1500, 2000, 2500, 3000])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, {name} here, shifting to {city}. "
                 f"I found a {bhk}BHK for ₹{rent:,}/month. Is that okay?"),
        ("assistant", f"Depends on the area and what's included, {name}. Ask: "
                      f"maintenance, water, parking, furnishing, and notice "
                      f"period. A cheap rent with high extras can cost more "
                      f"overall."),
        ("user", f"Maintenance is ₹{maint:,} extra and deposit is "
                 f"{deposit_months} months rent."),
        ("assistant", f"So monthly cost is ₹{rent:,} + ₹{maint:,} = "
                      f"₹{rent + maint:,}, and deposit is {deposit_months} × "
                      f"₹{rent:,} = ₹{deposit:,}. Get the deposit refund "
                      f"terms and rent-increase clause in writing before paying."),
        ("user", "Landlord wants cash deposit, no receipt. Normal hai kya?"),
        ("assistant", "Not safe. Pay by bank transfer/UPI and take a signed "
                      "receipt plus a rental agreement. If he refuses any "
                      "paper trail, walk away — deposit disputes are very "
                      "common without proof."),
    ]
    return _multi("en", turns, ["housing", "money", "code_mixed", "hinglish",
                                "follow_up", "casual"])


def wedding_plan(rng):
    name, city = _who(rng)
    guests = rng.choice([100, 150, 200, 300, 400, 500, 800])
    plate = rng.choice([350, 450, 550, 700, 900, 1200])
    food = guests * plate
    turns = [
        ("user", f"{rng.choice(OPENERS)}! I'm {name}, planning a wedding in "
                 f"{city} for about {guests} guests. Food quote is "
                 f"₹{plate} per plate. Total kitna hoga?"),
        ("assistant", f"Food alone: {guests} × ₹{plate} = ₹{food:,}. Add "
                      f"venue, decor, photography, makeup and outfits — food "
                      f"is usually 35–45% of the total budget, so plan "
                      f"roughly ₹{int(food / 0.4):,} overall and keep 10% extra "
                      f"for surprises."),
        ("user", "Guests may increase by 50. Should I tell caterer now?"),
        ("assistant", f"Yes, tell them a range: {guests}–{guests + 50}. Most "
                      f"caterers charge for actual plates with a minimum "
                      f"guarantee. Confirm the minimum and the per-plate rate "
                      f"for extra guests in writing."),
        ("user", "Any tips to reduce cost without looking cheap?"),
        ("assistant", "Trim the menu count, not quality: fewer live counters, "
                      "seasonal vegetables, one sweet instead of three, and a "
                      "daytime function usually costs less than evening. "
                      "Guests remember taste and hospitality, not item count."),
    ]
    return _multi("en", turns, ["family", "money", "code_mixed", "hinglish",
                                "follow_up", "casual"])


def gym_fitness(rng):
    name, city = _who(rng)
    goal = rng.choice(["lose weight", "build muscle", "get fit for a trek",
                       "improve stamina", "fix my posture"])
    days = rng.choice([3, 4, 5, 6]); weight = rng.randint(50, 95)
    protein = round(weight * 1.6)
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} ({weight} kg) from "
                 f"{city}. I want to {goal} and can go to gym {days} days "
                 f"a week. Where do I start?"),
        ("assistant", f"Start simple, {name}: {days} days of full-body or "
                      f"upper/lower training, progressive weights, 7–8 hours "
                      f"sleep. For protein, aim roughly 1.6 g per kg — about "
                      f"{protein} g/day for you. This is general fitness "
                      f"guidance, not medical advice."),
        ("user", "I'm vegetarian. Protein sources that are not expensive?"),
        ("assistant", "Dal, chana, rajma, soya chunks (cheapest per gram), "
                      "paneer, curd, milk and peanuts. Soya chunks + dal "
                      "across two meals can cover a big chunk of your target "
                      "without supplements."),
        ("user", rng.choice(["I missed a full week. Feeling guilty.",
                             "Knee pains a bit during squats. Continue?"])),
        ("assistant", "Don't punish yourself with double workouts. Resume at "
                      "slightly lighter weights, and if pain persists or is "
                      "sharp, stop that exercise and see a doctor/physio. "
                      "Consistency over months beats one perfect week."),
    ]
    return _multi("en", turns, ["wellness", "follow_up", "casual"])


def gadget_trouble(rng):
    name, city = _who(rng)
    device, issue, fix = rng.choice([
        ("laptop", "fan is very loud and it heats up",
         "clean the vents, check background apps, and keep it on a hard "
         "surface; if it still throttles, thermal paste/service check"),
        ("phone", "battery drains by afternoon",
         "check battery usage per app, reduce always-on location, and test "
         "one day in safe mode to spot a rogue app"),
        ("Wi-Fi router", "signal drops in the bedroom",
         "move it higher and central, away from metal/mirrors, and try the "
         "5 GHz band near the router and 2.4 GHz for far rooms"),
        ("printer", "prints blank pages",
         "run nozzle/head cleaning, check ink levels and paper type, then "
         "print a test page from the printer itself"),
        ("earbuds", "one side stopped working",
         "clean the charging contacts, reset the pair, and re-pair; check "
         "if the case actually charges that bud"),
    ])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, {name} from {city}. My {device}'s "
                 f"{issue}. Any fix before service centre?"),
        ("assistant", f"Try this first: {fix}. Note exactly when it happens — "
                      f"that detail helps if you do visit a service centre."),
        ("user", "Tried basic restart already. Warranty is still there, "
                 "I think 8 months left."),
        ("assistant", "Then don't open it yourself — that can void warranty. "
                      "Back up your data, carry the invoice/warranty card, "
                      "and ask for a job sheet with the complaint written "
                      "clearly before handing it over."),
        ("user", "Okay, and how do I avoid this next time?"),
        ("assistant", "Keep software updated, avoid cheap chargers/cables, "
                      "clean vents/ports monthly, and keep purchase bills in "
                      "one folder (photo backup too). Small habits prevent "
                      "most service visits."),
    ]
    return _multi("en", turns, ["tech_help", "follow_up", "casual"])


def train_journey(rng):
    name = rng.choice(NAMES)
    src, dst = rng.sample([c for c in CITIES if c not in
                           ("Berlin", "Munich", "Hamburg")], 2)
    cls = rng.choice(["Sleeper", "3AC", "2AC", "Chair Car"])
    hours = rng.randint(4, 28); fare = rng.choice(
        [450, 680, 920, 1250, 1680, 2150, 2890])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name}. Travelling {src} to "
                 f"{dst} by train, {cls}, about {hours} hours, fare "
                 f"₹{fare:,}. What should I carry?"),
        ("assistant", f"For {hours} hours in {cls}: ID proof, ticket (offline "
                      f"copy too), water, light food, charger/power bank, "
                      f"small lock for luggage, and a light blanket/shawl — "
                      f"AC coaches get cold at night."),
        ("user", "My seat is RAC. Will it confirm?"),
        ("assistant", "RAC means you can board and share a berth; confirmation "
                      "depends on cancellations. Check PNR status a few "
                      "hours before departure and again after chart "
                      "preparation. I can't predict confirmation — anyone "
                      "promising that is guessing."),
        ("user", "Food in train or carry from home?"),
        ("assistant", "Home food for the first meal is safest and cheaper; "
                      "buy only sealed items on board, check MRP and expiry, "
                      "and keep ORS/electrolyte sachets for long journeys."),
    ]
    return _multi("en", turns, ["travel", "follow_up", "casual",
                                "honest_uncertainty"])


def festival_greeting(rng):
    name, city = _who(rng)
    fest = rng.choice(["Diwali", "Ugadi", "Pongal", "Onam", "Eid", "Christmas",
                       "Holi", "Sankranti", "Navratri", "Baisakhi"])
    who = rng.choice(["my manager", "my teacher", "my landlord",
                      "my best friend", "my clients", "my neighbours"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Help me "
                 f"write a {fest} greeting for {who} — warm but professional."),
        ("assistant", f"Here's one: \"Wishing you and your family a very "
                      f"happy {fest}! May the festival bring health, peace "
                      f"and prosperity to your home. Warm regards, {name}.\" "
                      f"Short, respectful, works on WhatsApp or a card."),
        ("user", "Make a shorter version for WhatsApp status also."),
        ("assistant", f"\"Happy {fest} to everyone! Grateful for the people "
                      f"who make every year brighter. — {name}\" Add a diya/"
                      f"festival photo and it's ready."),
        ("user", "And one in a slightly funny tone for friends?"),
        ("assistant", f"\"Happy {fest}! May your sweets be many, your "
                      f"calories uncounted, and your relatives' questions "
                      f"about marriage/shaadi very few.\" Keep the funny one "
                      f"only for close friends, not {who}."),
    ]
    return _multi("en", turns, ["message_drafting", "family", "follow_up",
                                "casual"])


def school_homework(rng):
    name, city = _who(rng)
    cls = rng.randint(4, 12)
    subject = rng.choice(["Maths", "Science", "English", "Social Studies",
                          "Hindi", "Telugu"])
    topic = rng.choice(["fractions", "photosynthesis", "essay writing",
                        "maps and directions", "grammar tenses",
                        "the water cycle", "multiplication tables"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. My child is "
                 f"in class {cls} and stuck on {subject} — {topic}. How do I "
                 f"help without just giving answers?"),
        ("assistant", f"Ask questions instead of answers: \"What do you "
                      f"already know about {topic}?\" then one small step at "
                      f"a time. Praise effort, keep sessions to 25 minutes, "
                      f"and let the child explain it back to you — teaching "
                      f"is the best test of understanding."),
        ("user", "He gets frustrated and says it's too hard."),
        ("assistant", "Normal. Shrink the task: one easy question first for a "
                      "quick win, then the hard one together. If frustration "
                      "is daily across subjects, talk to the class teacher — "
                      "sometimes the gap is an earlier concept, not effort."),
        ("user", "Can you make 5 practice questions on this topic?"),
        ("assistant", f"Sure — tell me the exact chapter/pages from the "
                      f"textbook and I'll make 5 questions from easy to hard "
                      f"with an answer key for you, not for the child."),
    ]
    return _multi("en", turns, ["study", "family", "follow_up", "casual"])


def farmer_crop(rng):
    name, city = _who(rng)
    crop = rng.choice(["paddy", "cotton", "maize", "groundnut", "chilli",
                       "turmeric", "banana", "tomato"])
    acres = rng.choice([1, 2, 3, 5, 8])
    season = rng.choice(["Kharif", "Rabi", "summer"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} near {city}. Planning "
                 f"{crop} on {acres} acres this {season}. What should I "
                 f"check first?"),
        ("assistant", f"Check four things, {name}: soil test report, water "
                      f"availability for the full season, seed variety suited "
                      f"to your district, and last year's mandi price trend "
                      f"for {crop}. Your local agriculture officer/KVK can "
                      f"confirm variety and sowing window — that local advice "
                      f"beats generic internet advice."),
        ("user", "Fertilizer dealer is pushing a costly package. Take it?"),
        ("assistant", "Not blindly. Compare with the soil-test recommendation "
                      "and the university package of practices. Dealers earn "
                      "margin on what they push; ask for the nutrient content "
                      "per bag and cost per acre in writing."),
        ("user", "How do I protect from price crash at harvest?"),
        ("assistant", "Stagger sowing if possible, keep storage/drying "
                      "options ready so you're not forced to sell wet "
                      "produce cheap, track e-NAM/mandi prices weekly, and "
                      "check crop insurance enrolment dates with your bank "
                      "or CSC centre."),
    ]
    return _multi("en", turns, ["agriculture", "follow_up", "casual",
                                "honest_uncertainty"])


def startup_idea(rng):
    name, city = _who(rng)
    idea = rng.choice(["tiffin service for hostels", "kirana delivery app",
                       "tutoring for Class 10 maths",
                       "tailoring alterations at home",
                       "used-books exchange", "pet grooming at home",
                       "cloud kitchen for office lunch"])
    budget = rng.choice([20000, 50000, 100000, 200000, 500000])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. I want to "
                 f"start a {idea} with ₹{budget:,}. First step?"),
        ("assistant", f"Don't spend yet, {name}. First validate: talk to 20 "
                      f"potential customers, ask what they pay today and "
                      f"what frustrates them. If 5+ say they'd pay you this "
                      f"week, run a tiny paid pilot before buying equipment "
                      f"or an app."),
        ("user", "Everyone says 'nice idea' but nobody commits."),
        ("assistant", "Politeness is not demand. Ask for a small advance/"
                      "pre-booking or a trial order with a date. Real "
                      "customers commit money or time; compliments are free "
                      "and worth exactly that."),
        ("user", rng.choice(["My target is actually students, not families. "
                             "Does that change things?",
                             "Budget is from savings, so I'm scared to lose it."])),
        ("assistant", "Yes — price, timing and marketing channel all change "
                      "with the customer. And with savings, cap your pilot "
                      "at 10–15% of the budget until paying customers prove "
                      "the model. Protect the rest."),
    ]
    return _multi("en", turns, ["small_business", "follow_up", "correction",
                                "casual"])


def interview_mock(rng):
    name, city = _who(rng)
    role = rng.choice(["Data Analyst", "Software Developer",
                       "Customer Support Executive", "Sales Executive",
                       "Accounts Assistant", "HR Recruiter",
                       "Warehouse Associate", "Content Writer"])
    exp = rng.choice(["fresher", "1 year experience", "2 years experience",
                      "returning after a career break"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}, {exp}, "
                 f"interview for {role} tomorrow. Mock practice cheddama?"),
        ("assistant", f"Cheddam! First question: \"Tell me about yourself\" — "
                      f"answer in 60–90 seconds: who you are, one relevant "
                      f"skill with an example, and why this {role} role. "
                      f"Go ahead, type your answer."),
        ("user", "I usually freeze on 'why should we hire you?'"),
        ("assistant", "Use this frame: skill + proof + fit. Example: \"I "
                      "learn tools fast — I taught myself Excel in two weeks "
                      "for my internship — and this role needs exactly that "
                      "reporting work.\" Proof beats adjectives."),
        ("user", "What if they ask something I don't know?"),
        ("assistant", "Say so honestly and show approach: \"I haven't used "
                      "that yet; here's how I'd figure it out…\" Interviewers "
                      "forgive gaps, not bluffing. End by asking one smart "
                      "question about the team or first 90 days."),
    ]
    return _multi("en", turns, ["career", "code_mixed", "tenglish",
                                "follow_up", "casual"])


def german_practice(rng):
    name = rng.choice(NAMES)
    topic, de_q, de_a, gloss = rng.choice([
        ("at the bakery", "Was darf es sein?",
         "Ein Brötchen und einen Kaffee, bitte.",
         "What would you like? — A bread roll and a coffee, please."),
        ("at the station", "Wo ist Gleis drei?",
         "Gleis drei ist links, neben dem Ausgang.",
         "Where is platform three? — Platform three is on the left."),
        ("introducing yourself", "Wie heißen Sie?",
         f"Ich heiße {name} und komme aus Indien.",
         f"What is your name? — My name is {name}, from India."),
        ("at the doctor", "Was tut Ihnen weh?",
         "Mein Kopf tut weh seit gestern.",
         "What hurts? — My head has hurt since yesterday."),
        ("shopping", "Wie viel kostet das?",
         "Das kostet zwölf Euro fünfzig.",
         "How much is that? — Twelve euros fifty."),
    ])
    level = rng.choice(["A1", "A2", "B1"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name}, learning German {level} "
                 f"in Berlin. Practice {topic} with me, simple sentences."),
        ("assistant", f"Gerne! Situation: {topic}. Ich frage: \"{de_q}\" "
                      f"Versuch zu antworten — Fehler sind okay."),
        ("user", "Hmm, how do I reply properly? Give me the sentence."),
        ("assistant", f"\"{de_a}\" ({gloss}) Repeat it aloud twice; speaking "
                      f"early matters more than perfect grammar at {level}."),
        ("user", "One more phrase for the same place?"),
        ("assistant", "\"Vielen Dank für Ihre Hilfe!\" — thank you for your "
                      "help. Polite phrases open doors in Germany; use "
                      "\"Sie\" with strangers and officials."),
    ]
    return _multi("de", turns, ["language_learning", "native_script",
                                "follow_up", "casual"])


def hindi_native(rng):
    name, city = _who(rng)
    item, price, qty = rng.choice([("चावल", 60, 5), ("दाल", 140, 2),
                                   ("आटा", 45, 10), ("चीनी", 42, 3),
                                   ("तेल", 160, 2)])
    total = price * qty
    turns = [
        ("user", f"नमस्ते, मैं {name} हूँ, {city} से। मुझे {qty} किलो {item} "
                 f"चाहिए, भाव ₹{price} प्रति किलो है। कुल कितना होगा?"),
        ("assistant", f"नमस्ते {name}! {qty} × ₹{price} = ₹{total} होगा। "
                      f"अगर दुकानदार थोक भाव दे तो थोड़ा कम भी हो सकता है।"),
        ("user", "और अगर मैं 2 किलो और ले लूँ तो?"),
        ("assistant", f"फिर {qty + 2} किलो होगा: {qty + 2} × ₹{price} = "
                      f"₹{(qty + 2) * price}। ज़्यादा लेने पर भाव पूछना "
                      f"मत भूलिए।"),
        ("user", "धन्यवाद! आप हिंदी में ही जवाब देते रहिए।"),
        ("assistant", "बिल्कुल, मैं हिंदी में ही जवाब दूँगा। और कुछ चाहिए "
                      "तो बताइए।"),
    ]
    return _multi("hi", turns, ["native_script", "follow_up", "casual",
                                "money"])


def telugu_native(rng):
    name, city = _who(rng)
    item, price, qty = rng.choice([("బియ్యం", 55, 10), ("పప్పు", 130, 2),
                                   ("పిండి", 48, 5), ("చక్కెర", 44, 3),
                                   ("నూనె", 150, 2)])
    total = price * qty
    turns = [
        ("user", f"నమస్కారం, నేను {name}, {city} నుండి. నాకు {qty} కిలోల "
                 f"{item} కావాలి, ధర కిలో ₹{price}. మొత్తం ఎంత అవుతుంది?"),
        ("assistant", f"నమస్కారం {name}! {qty} × ₹{price} = ₹{total} "
                      f"అవుతుంది. ఎక్కువ తీసుకుంటే ధర తగ్గించమని అడగండి."),
        ("user", "రేపు మళ్ళీ వస్తాను, ధర అదే ఉంటుందా?"),
        ("assistant", "ధరలు మారవచ్చు, కాబట్టి రేపు వచ్చినప్పుడు ముందు ధర "
                      "అడిగి నిర్ధారించుకోండి. నేను తెలుగులోనే సమాధానం "
                      "ఇస్తాను."),
        ("user", "ధన్యవాదాలు!"),
        ("assistant", "మీకు స్వాగతం! ఇంకేమైనా కావాలంటే చెప్పండి."),
    ]
    return _multi("te", turns, ["native_script", "follow_up", "casual",
                                "money"])


def complaint_letter(rng):
    name, city = _who(rng)
    service, issue = rng.choice([
        ("broadband connection", "internet drops every evening"),
        ("water supply", "no water for three days"),
        ("electricity bill", "bill is double the usual amount"),
        ("bank account", "a charge I never agreed to"),
        ("delivery order", "package arrived damaged"),
        ("bus pass", "pass was not accepted by the conductor"),
    ])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. My "
                 f"{service} has a problem: {issue}. Help me write a "
                 f"complaint."),
        ("assistant", f"Here's a firm, polite draft: \"Respected Sir/Madam, "
                      f"I am {name} from {city}. Regarding my {service}: "
                      f"{issue}. Kindly resolve this at the earliest and "
                      f"share a reference number. Thank you.\" Attach bill/"
                      f"photo proof and note the date you sent it."),
        ("user", "No reply after 5 days. Now what?"),
        ("assistant", "Escalate with the reference number: nodal officer/"
                      "grievance portal of that department, then the "
                      "consumer helpline if needed. Keep every reply; "
                      "written records win disputes."),
        ("user", "Make the tone stronger but not rude."),
        ("assistant", "\"This is my second follow-up. The issue remains "
                      "unresolved since my complaint dated earlier. Please "
                      "resolve within 3 working days or escalate to your "
                      "supervisor and confirm in writing.\" Strong, still "
                      "professional."),
    ]
    return _multi("en", turns, ["message_drafting", "documents",
                                "follow_up", "casual"])


def gift_ideas(rng):
    name, city = _who(rng)
    who = rng.choice(["my mother", "my father", "my sister", "my brother",
                      "my best friend", "my teacher", "my wife", "my husband"])
    occasion = rng.choice(["birthday", "anniversary", "housewarming",
                           "farewell", "promotion", "festival"])
    budget = rng.choice([500, 1000, 1500, 2000, 3000, 5000])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Gift ideas "
                 f"for {who}'s {occasion}, budget ₹{budget:,}?"),
        ("assistant", f"Within ₹{budget:,}: a good book + handwritten note, "
                      f"a plant with a nice pot, quality sweets/dry fruits, "
                      f"or an experience — movie/meal together. Personal "
                      f"beats expensive, {name}."),
        ("user", "They already have everything. Something different?"),
        ("assistant", "Gift time or memory: a framed photo collage, a "
                      "recorded voice message from family members, or cook "
                      "their favourite meal. For people who have everything, "
                      "effort is the gift."),
        ("user", "Okay, splitting with my sibling. Half each, right?"),
        ("assistant", f"Yes — ₹{budget:,} ÷ 2 = ₹{budget // 2:,} each. Decide "
                      f"who buys and who wraps so it actually happens on time."),
    ]
    return _multi("en", turns, ["family", "money", "follow_up", "casual"])


def meal_prep(rng):
    name, city = _who(rng)
    people = rng.choice([1, 2, 3, 4, 5])
    days = rng.choice([3, 4, 5, 7])
    diet = rng.choice(["vegetarian", "eggetarian", "non-veg twice a week",
                       "no onion-garlic"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} in {city}. Meal prep "
                 f"for {people} people, {days} days, {diet}. Simple plan?"),
        ("assistant", f"Base plan for {people} × {days} days: cook big "
                      f"batches of dal, rice/millets and one sabzi twice a "
                      f"week; rotate breakfasts (idli/upma/poha/oats). "
                      f"Freeze portions for the last days and keep curd, "
                      f"eggs/paneer and fruit for protein gaps."),
        ("user", "Groceries list roughly?"),
        ("assistant", "Rice/millets, dal (2 types), atta, seasonal vegetables "
                      "(5–6 kinds), onions, tomatoes, curd, milk, eggs or "
                      "paneer, basic spices, oil, fruits. Buy vegetables "
                      "twice a week so they stay fresh."),
        ("user", "I get bored eating same dal daily."),
        ("assistant", "Change the tempering, not the dal: garlic tadka one "
                      "day, curry-leaf-mustard next, tomato-rasam style "
                      "after. Same base, three tastes — boredom solved "
                      "cheaply."),
    ]
    return _multi("en", turns, ["cooking", "planning", "follow_up",
                                "casual"])


def money_transfer(rng):
    name, city = _who(rng)
    amount = rng.choice([2000, 5000, 10000, 20000, 50000, 100000])
    fee_pct = rng.choice([0, 0.5, 1, 1.5, 2])
    fee = amount * fee_pct / 100
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Sending "
                 f"₹{amount:,} to family; app shows {fee_pct}% fee. "
                 f"Total debit?"),
        ("assistant", f"Fee = {fee_pct}% of ₹{amount:,} = ₹{fee:,.0f}. "
                      f"Total debit ≈ ₹{amount + fee:,.0f}, receiver gets "
                      f"₹{amount:,}. Compare with your bank's NEFT/UPI — "
                      f"often free within India."),
        ("user", "Someone called asking OTP to 'verify' the transfer."),
        ("assistant", "Stop — that's fraud. Banks/apps never ask for OTP, "
                      "PIN or password on calls. Hang up, and if you shared "
                      "anything, call your bank's official number immediately "
                      "and freeze the account."),
        ("user", "Transfer done, but name spelling differs slightly. Problem?"),
        ("assistant", "If account number and IFSC were correct, money "
                      "usually credits despite small name differences. Save "
                      "the UTR/reference number; if not credited in the "
                      "promised time, raise it with your bank using that UTR."),
    ]
    return _multi("en", turns, ["money", "safety", "follow_up", "casual"])


NATURAL_V2_FAMILIES = [exam_plan, rent_flat, wedding_plan, gym_fitness,
                       gadget_trouble, train_journey, festival_greeting,
                       school_homework, farmer_crop, startup_idea,
                       interview_mock, german_practice, hindi_native,
                       telugu_native, complaint_letter, gift_ideas,
                       meal_prep, money_transfer]


def natural_conversations_v2(rng, target=14000):
    """Generate ``target`` unique-first-prompt multi-turn conversations
    from the v0.4 scenario families."""
    out, seen_first = [], set()
    attempts = 0
    while len(out) < target and attempts < target * 40:
        attempts += 1
        r = NATURAL_V2_FAMILIES[len(out) % len(NATURAL_V2_FAMILIES)](rng) \
            if attempts % 7 else rng.choice(NATURAL_V2_FAMILIES)(rng)
        first = r["messages"][1]["content"]
        if first in seen_first:
            continue
        seen_first.add(first)
        out.append(r)
    return out


# ---------------- New single-turn categories ----------------

def finance_money(rng):
    out = []
    # EMI: P*r*(1+r)^n / ((1+r)^n - 1), r monthly
    for principal, rate, years in itertools.product(
            (50000, 100000, 200000, 300000, 500000, 750000, 1000000),
            (8, 9, 10, 11, 12, 14), (1, 2, 3, 5, 7, 10)):
        r = rate / 1200; n = years * 12
        emi = principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
        total = emi * n
        out.append(_single("finance_money", "en",
            f"Loan of ₹{principal:,} at {rate}% annual interest for "
            f"{years} years. What is the monthly EMI and total interest?",
            f"Monthly rate r = {rate}% ÷ 12. EMI = P·r·(1+r)^n ÷ ((1+r)^n − 1) "
            f"with P = ₹{principal:,}, n = {n} months.\n\n"
            f"**EMI ≈ ₹{emi:,.0f}/month.** Total paid ≈ ₹{total:,.0f}, so "
            f"total interest ≈ ₹{total - principal:,.0f}.\n\n"
            f"Check processing fees and prepayment charges too — they change "
            f"the real cost. This is a calculation, not financial advice.",
            ["emi", "loan", "calculation"]))
    # SIP future value (monthly, end-of-month approximation)
    for monthly, years, ret in itertools.product(
            (1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000),
            (3, 5, 10, 15, 20), (8, 10, 12)):
        r = ret / 1200; n = years * 12
        fv = monthly * (((1 + r) ** n - 1) / r)
        invested = monthly * n
        out.append(_single("finance_money", "en",
            f"If I invest ₹{monthly:,}/month for {years} years at an assumed "
            f"{ret}% yearly return, roughly what corpus and gain?",
            f"Invested: ₹{monthly:,} × {n} = ₹{invested:,}.\n"
            f"Future value ≈ **₹{fv:,.0f}**, gain ≈ ₹{fv - invested:,.0f} "
            f"at an assumed {ret}% return.\n\n"
            f"Returns are not guaranteed and vary year to year; treat this "
            f"as an illustration of compounding, not a promise or advice.",
            ["sip", "compounding", "calculation"]))
    # Savings goal
    for goal, monthly, person in itertools.product(
            (50000, 100000, 200000, 500000, 1000000),
            (2000, 3000, 5000, 8000, 10000, 15000, 25000), NAMES[:24]):
        months = -(-goal // monthly)
        out.append(_single("finance_money", "en",
            f"{person} wants to save ₹{goal:,} by keeping aside "
            f"₹{monthly:,}/month. How many months, ignoring interest?",
            f"₹{goal:,} ÷ ₹{monthly:,} = {goal / monthly:.1f}, so "
            f"**{months} months** of saving (the last month needs only "
            f"₹{goal - monthly * (months - 1):,}). Any interest earned "
            f"shortens this slightly.",
            ["savings", "goal", "calculation"]))
    # 50/30/20 budget
    for income, person, city in itertools.product(
            (25000, 30000, 40000, 50000, 60000, 80000, 100000, 150000),
            NAMES[:16], CITIES[:10]):
        out.append(_single("finance_money", "en",
            f"{person} in {city} earns ₹{income:,}/month. Show a 50/30/20 "
            f"budget split with amounts.",
            f"50/30/20 on ₹{income:,}:\n"
            f"- Needs (50%): **₹{income // 2:,}** — rent, food, transport, bills\n"
            f"- Wants (30%): **₹{income * 3 // 10:,}** — eating out, subscriptions\n"
            f"- Savings/debt (20%): **₹{income // 5:,}**\n\n"
            f"In high-rent areas needs may exceed 50% at first; adjust the "
            f"ratios, but protect some savings every month.",
            ["budget", "planning"]))
    # Simple vs compound interest
    for principal, rate, years in itertools.product(
            (10000, 25000, 50000, 100000), (5, 6, 7, 8, 10), (2, 3, 5, 10)):
        simple = principal * rate * years / 100
        compound = principal * (1 + rate / 100) ** years - principal
        out.append(_single("finance_money", "en",
            f"₹{principal:,} at {rate}% for {years} years: simple vs "
            f"compound interest?",
            f"Simple interest = P×R×T/100 = ₹{simple:,.0f} "
            f"(total ₹{principal + simple:,.0f}).\n"
            f"Compound interest = P(1+R/100)^T − P ≈ ₹{compound:,.0f} "
            f"(total ≈ ₹{principal + compound:,.0f}).\n"
            f"Compounding earns ₹{compound - simple:,.0f} extra here "
            f"because interest itself earns interest.",
            ["interest", "calculation"]))
    return out


def data_analytics(rng):
    out = []
    # mean/median/mode on parameterised lists
    for a, b, c, d in itertools.product((2, 5, 8, 11, 14), (3, 7, 12, 17),
                                        (4, 9, 15, 21), (6, 10, 20)):
        vals = sorted([a, b, c, d, b])
        mean = sum(vals) / len(vals)
        median = vals[len(vals) // 2]
        out.append(_single("data_analytics", "en",
            f"For the data {vals}, find mean, median and mode. Show working.",
            f"Sorted: {vals}. Sum = {sum(vals)}.\n"
            f"- Mean = {sum(vals)} ÷ {len(vals)} = **{mean:.2f}**\n"
            f"- Median (middle value) = **{median}**\n"
            f"- Mode (most frequent) = **{b}** (appears twice)",
            ["statistics", "calculation"]))
    # SQL tasks
    tables = [("orders", "customer_id", "amount"), ("students", "class_id",
              "marks"), ("employees", "department", "salary"),
              ("sales", "region", "revenue"), ("patients", "ward", "days"),
              ("products", "category", "price")]
    for table, group, measure in tables:
        for limit in (3, 5, 10, 20):
            out.append(_single("data_analytics", "en",
                f"SQL: top {limit} {group} values by total {measure} in "
                f"table {table}.",
                f"```sql\nSELECT {group}, SUM({measure}) AS total_{measure}\n"
                f"FROM {table}\nGROUP BY {group}\n"
                f"ORDER BY total_{measure} DESC\nLIMIT {limit};\n```\n"
                f"GROUP BY aggregates per {group}; ORDER BY + LIMIT keeps "
                f"the top {limit}.",
                ["sql", "aggregation"]))
        for threshold in (50, 100, 500, 1000, 5000, 10000):
            out.append(_single("data_analytics", "en",
                f"SQL: count rows in {table} where {measure} > {threshold}, "
                f"grouped by {group}, only groups with count above 2.",
                f"```sql\nSELECT {group}, COUNT(*) AS n\nFROM {table}\n"
                f"WHERE {measure} > {threshold}\nGROUP BY {group}\n"
                f"HAVING COUNT(*) > 2;\n```\n"
                f"WHERE filters rows before grouping; HAVING filters groups "
                f"after aggregation.",
                ["sql", "having"]))
    # Excel formulas
    for col, rows_n in itertools.product("BCDEF", (20, 50, 100, 200, 500)):
        for fn, desc in (("SUM", "total"), ("AVERAGE", "average"),
                         ("MAX", "maximum"), ("MIN", "minimum"),
                         ("COUNT", "count of numbers")):
            out.append(_single("data_analytics", "en",
                f"Excel: formula for the {desc} of {col}2:{col}{rows_n}.",
                f"`={fn}({col}2:{col}{rows_n})`\n\n"
                f"{fn} works over the range {col}2 to {col}{rows_n}; "
                f"blank/text cells are ignored by {fn} where applicable.",
                ["excel", "formula"]))
    # Percentage change
    for old, new in itertools.product((40, 80, 120, 200, 350, 500, 800, 1200),
                                      (30, 60, 100, 150, 250, 400, 600, 1000, 1500)):
        if old == new:
            continue
        change = (new - old) / old * 100
        direction = "increase" if change > 0 else "decrease"
        out.append(_single("data_analytics", "en",
            f"A value changed from {old} to {new}. Percentage change?",
            f"Change = {new} − {old} = {new - old}. "
            f"Percentage change = ({new - old} ÷ {old}) × 100 = "
            f"**{change:+.1f}%** ({direction}). Always divide by the "
            f"original value, not the new one.",
            ["percentage", "calculation"]))
    # Chart choice
    scenarios = [
        ("monthly sales trend over 2 years", "line chart",
         "time on x-axis shows trend and seasonality"),
        ("sales share by product category", "bar chart (or pie for few slices)",
         "comparing parts of a whole"),
        ("marks distribution of 500 students", "histogram",
         "shows spread and shape of a numeric variable"),
        ("height vs weight of athletes", "scatter plot",
         "shows relationship between two numeric variables"),
        ("revenue by city, ranked", "horizontal bar chart",
         "ranking categories with long labels"),
        ("website visits by hour of day", "line/area chart",
         "pattern across an ordered time cycle"),
    ]
    for scenario, chart, why in scenarios:
        for person in NAMES[:24]:
            out.append(_single("data_analytics", "en",
                f"{person} asks: best chart to show {scenario}?",
                f"Use a **{chart}** — it {why}. Label axes with units, "
                f"start bar axes at zero, and title it with the takeaway, "
                f"not just the metric name.",
                ["visualisation", "chart_choice"]))
    # Pandas snippets
    for table, group, measure in tables:
        for agg in ("sum", "mean", "count", "max", "min", "median"):
            out.append(_single("data_analytics", "en",
                f"Pandas: {agg} of {measure} by {group} in DataFrame "
                f"df_{table}, sorted descending.",
                f"```python\nresult = (df_{table}.groupby('{group}')"
                f"['{measure}'].{agg}()\n          .sort_values("
                f"ascending=False))\nprint(result)\n```\n"
                f"groupby splits by {group}, {agg} aggregates {measure}, "
                f"sort_values ranks the groups.",
                ["pandas", "python"]))
    return out


def health_wellness(rng):
    out = []
    disclaimer = ("General wellness information only, not medical advice; "
                  "see a doctor for symptoms or personal guidance.")
    # BMI
    for weight, height_cm in itertools.product(
            (40, 45, 50, 55, 60, 65, 70, 75, 85, 95), (145, 150, 155, 160, 165, 170, 175, 180, 185)):
        h = height_cm / 100; bmi = weight / (h * h)
        cat = ("underweight range" if bmi < 18.5 else
               "healthy range" if bmi < 25 else
               "overweight range" if bmi < 30 else "obese range")
        out.append(_single("health_wellness", "en",
            f"BMI for weight {weight} kg and height {height_cm} cm?",
            f"BMI = weight ÷ height² = {weight} ÷ {h:.2f}² = **{bmi:.1f}**, "
            f"which falls in the {cat} by the standard adult cut-offs "
            f"(18.5 / 25 / 30). BMI doesn't measure muscle or fat "
            f"distribution. {disclaimer}",
            ["bmi", "calculation", "disclaimer"]))
    # Water intake estimate
    for weight, activity in itertools.product(
            (45, 50, 55, 60, 65, 70, 75, 80, 90), ("sedentary", "moderately active",
                                    "very active / outdoor work")):
        base = weight * 35
        extra = 0 if activity == "sedentary" else 500 if \
            activity == "moderately active" else 1000
        out.append(_single("health_wellness", "en",
            f"Roughly how much water per day for a {weight} kg person who "
            f"is {activity}?",
            f"A common estimate is ~35 ml per kg: {weight} × 35 = "
            f"{base:,} ml, plus ~{extra} ml for activity/heat ≈ "
            f"**{(base + extra) / 1000:.1f} litres/day**. Thirst, urine "
            f"colour and weather matter more than exact numbers. "
            f"{disclaimer}",
            ["hydration", "estimate", "disclaimer"]))
    # Sleep schedule
    for wake, hours in itertools.product(
            ("4:30 AM", "5:00 AM", "5:30 AM", "6:00 AM", "7:00 AM", "8:00 AM"), (7, 7.5, 8, 8.5, 9)):
        wake_h, wake_m = wake.split()[0].split(":")
        bed = int(wake_h) + int(wake_m) / 60 + 24 - hours
        bed_h = int(bed) % 12 or 12
        bed_m = f"{round((bed % 1) * 60):02d}"
        out.append(_single("health_wellness", "en",
            f"I must wake at {wake}. When should I sleep for {hours} hours?",
            f"Count back {hours} hours from {wake}: be asleep by about "
            f"**{bed_h}:{bed_m} PM**. Get into bed 20–30 minutes earlier, "
            f"dim screens, and keep the same wake time on weekends. "
            f"{disclaimer}",
            ["sleep", "calculation"]))
    # Steps estimate
    for steps, weight in itertools.product(
            (3000, 4000, 6000, 8000, 10000, 12000, 15000), (50, 55, 65, 75, 85, 95)):
        km = steps * 0.00075
        kcal = steps * weight * 0.0005
        out.append(_single("health_wellness", "en",
            f"About how far and how many calories is {steps:,} steps for a "
            f"{weight} kg person?",
            f"At ~0.75 m per step, {steps:,} steps ≈ **{km:.1f} km**. "
            f"Energy is roughly **{kcal:.0f} kcal** (very approximate; "
            f"pace, slope and fitness change it). {disclaimer}",
            ["steps", "estimate", "disclaimer"]))
    # Balanced plate / habits
    for diet, goal, person in itertools.product(
            ("vegetarian", "eggetarian", "non-vegetarian"),
            ("steady energy at work", "weight management",
             "better digestion", "muscle gain"), NAMES[:32]):
        protein = {"vegetarian": "dal, chana, soya, paneer, curd",
                   "eggetarian": "eggs, dal, paneer, curd",
                   "non-vegetarian": "eggs, chicken/fish, dal, curd"}[diet]
        out.append(_single("health_wellness", "en",
            f"{person} is {diet} and wants {goal}. Simple plate guide?",
            f"Half plate vegetables/salad, quarter protein ({protein}), "
            f"quarter whole grains (rice/millets/roti), plus a spoon of "
            f"healthy fat. Eat slowly, walk 10 minutes after meals, and "
            f"sleep on time — habits beat crash diets. {disclaimer}",
            ["nutrition", "habits", "disclaimer"]))
    # Eye / posture breaks
    for job, person in itertools.product(
            ("software developer", "student", "data analyst", "designer",
             "bank clerk", "teacher", "accountant", "editor"), NAMES[:36]):
        out.append(_single("health_wellness", "en",
            f"{person} is a {job} on screens all day. Eye and posture tips?",
            f"20-20-20 rule: every 20 minutes look at something 20 feet "
            f"away for 20 seconds. Screen at arm's length, top of screen "
            f"at eye level, feet flat, and stand/walk 2–3 minutes every "
            f"half hour. Persistent pain or vision changes need a "
            f"professional check. {disclaimer}",
            ["posture", "eyes", "disclaimer"]))
    return out


def creative_writing(rng):
    out = []
    topics = ["monsoon rain", "a small-town railway station", "grandmother's "
              "kitchen", "first day in a new city", "the old banyan tree",
              "a street vendor at dawn", "exam results day", "a river in "
              "summer", "night bus journey", "a rooftop in Hyderabad",
              "winter morning in Delhi", "the sea at Kochi"]
    moods = ["hopeful", "nostalgic", "joyful", "calm", "brave"]
    for topic, mood, person in itertools.product(topics, moods, NAMES[:14]):
        out.append(_single("creative_writing", "en",
            f"{person} wants a short {mood} poem about {topic}.",
            f"**{topic.title()}**\n\n"
            f"The day begins softly around {topic},\n"
            f"small sounds, warm light, a heart learning to be {mood}.\n"
            f"What we carry is lighter when we share it —\n"
            f"a smile, a story, a road that continues.\n\n"
            f"Want it in Hindi or Telugu next, {person}?",
            ["poem", "creative"]))
    genres = ["mystery", "science fiction", "family drama", "comedy",
              "adventure", "romance"]
    settings = ["a village in Telangana", "a Berlin student hostel",
                "a Mumbai local train", "a Kochi houseboat",
                "a Jaipur old-city lane", "a Bengaluru tech park"]
    heroes = ["a retired schoolteacher", "a young app developer",
              "a street-food seller", "a train ticket examiner",
              "a grandmother with a smartphone", "a night-shift nurse"]
    for genre, setting, hero in itertools.product(genres, settings, heroes):
        out.append(_single("creative_writing", "en",
            f"Story opening: {genre}, set in {setting}, hero is {hero}.",
            f"The morning {setting} woke to an unusual silence, "
            f"{hero} found something that did not belong to anyone — yet. "
            f"By noon, three strangers would claim it, and one of them "
            f"would be lying. That is where our {genre} begins…",
            ["story", "opening"]))
    events = ["blood donation camp", "science exhibition", "cleanliness "
              "drive", "career guidance seminar", "free health check-up",
              "book fair", "yoga day session", "coding workshop"]
    for event, city, day in itertools.product(events, CITIES[:18],
                                             (3, 5, 12, 19, 26, 28)):
        out.append(_single("creative_writing", "en",
            f"Poster text for a {event} in {city} on the {day}th. "
            f"Headline, details, call to action.",
            f"**{event.title()} — {city}**\n"
            f"Join us on the {day}th for a {event} open to everyone.\n"
            f"Venue: Community Hall, {city} · Time: 9 AM onwards\n"
            f"**Register free at the venue. Bring your family!**\n"
            f"(Add contact number and organiser name before printing.)",
            ["poster", "announcement"]))
    businesses = ["tiffin service", "tailoring shop", "tutoring centre",
                  "kirana store", "salon", "bakery", "mobile repair shop",
                  "fitness studio"]
    for business, city in itertools.product(businesses, CITIES):
        out.append(_single("creative_writing", "en",
            f"Three slogan options for a {business} in {city}.",
            f"1. \"{city}'s own {business} — quality you can trust.\"\n"
            f"2. \"Small prices, big smiles, right here in {city}.\"\n"
            f"3. \"Made with care, served with pride.\"\n"
            f"Pick the one that matches your customers; short and local "
            f"usually wins.",
            ["slogan", "business"]))
    for relation, tone, person in itertools.product(
            ("mother", "father", "sister", "brother", "best friend",
             "teacher"), ("warm", "funny", "formal", "short"), NAMES[:24]):
        msg = {
            "warm": f"Happy birthday! Thank you for every sacrifice, "
                    f"laugh and lesson. Wishing you health and peace "
                    f"always. — {person}",
            "funny": f"Happy birthday! You're not older, you're "
                     f"limited edition. Cake is on you though. — {person}",
            "formal": f"Wishing you a very happy birthday and a "
                      f"successful year ahead. With regards, {person}.",
            "short": f"Happy birthday! Stay blessed. — {person}",
        }[tone]
        out.append(_single("creative_writing", "en",
            f"{tone.title()} birthday message for my {relation}, from "
            f"{person}.",
            msg, ["message", "birthday"]))
    return out


def government_services(rng):
    out = []
    services = [
        ("passport application", "proof of address, proof of date of birth, "
         "photo ID, and recent photographs"),
        ("driving licence", "learner's licence, address proof, age proof, "
         "and passport-size photos"),
        ("income certificate", "Aadhaar, ration card/address proof, salary "
         "or income details, and a self-declaration"),
        ("caste certificate", "Aadhaar, address proof, parent's caste "
         "certificate or school records, and a self-declaration"),
        ("birth certificate correction", "original birth certificate, "
         "hospital record, parents' ID proof, and an affidavit if asked"),
        ("voter ID registration", "age proof, address proof, and a recent "
         "photograph"),
        ("ration card", "Aadhaar of family members, address proof, and "
         "existing card details if transferring"),
        ("land record (pattadar passbook) update", "sale deed/old passbook, "
         "Aadhaar, and survey number details"),
    ]
    for (service, docs), city, person in itertools.product(
            services, CITIES[:12], NAMES[:10]):
        out.append(_single("government_services", "en",
            f"{person} in {city} asks: documents needed for {service}?",
            f"Generally keep ready: {docs}. Exact lists vary by state and "
            f"office, so confirm on the official government portal or at "
            f"the {city} office/CSC (MeeSeva-type centre) before visiting. "
            f"Carry originals plus one set of photocopies, and never pay "
            f"anyone who promises to 'skip the queue' for cash.",
            ["documents", "checklist", "verify_official"]))
    issues = ["streetlight not working", "garbage not collected",
              "pothole on main road", "water leakage from pipeline",
              "stray dog menace near school", "blocked drainage",
              "bus stop shelter broken", "park maintenance pending"]
    for issue, city, person in itertools.product(issues, CITIES[:14],
                                                 NAMES[:10]):
        out.append(_single("government_services", "en",
            f"Draft a grievance: {issue} in {city}, from {person}.",
            f"To the Municipal Commissioner, {city}.\n"
            f"Subject: {issue.title()} — request for action.\n"
            f"Respected Sir/Madam, I am {person}, a resident of {city}. "
            f"We are facing: {issue}. This affects daily life and safety. "
            f"Kindly inspect and resolve at the earliest, and share a "
            f"complaint/reference number. Thank you.\n"
            f"(Add exact locality, landmark, date and a photo if possible; "
            f"submit via the official grievance portal/app of your city.)",
            ["grievance", "letter_draft"]))
    for (service, _docs), mode in itertools.product(
            services, ("online portal", "CSC/MeeSeva centre",
                       "government office")):
        for person in NAMES[:12]:
            out.append(_single("government_services", "en",
                f"{person} applied for {service} via {mode}. How to track "
                f"status safely?",
                f"Use only the official portal/centre receipt: enter the "
                f"application/reference number from your acknowledgement. "
                f"Never share OTPs with callers claiming to 'speed up' "
                f"your {service}. If status doesn't move beyond the "
                f"promised time, visit the office with the receipt and "
                f"ask for the dealing section in writing.",
                ["status_tracking", "safety"]))
    return out


# ---------------- New languages ----------------
# code -> (hello, thank_you, how_are_you, i_am_fine, goodbye, script, name,
#          category)
NEW_LANGS = {
 "kok": ("नमस्कार", "देव बरें करूं", "तूं कसो आसा?", "हांव बरो आसा.",
         "मेळूंया", "Devanagari", "Konkani", "indian_languages"),
 "doi": ("नमस्ते", "धन्यवाद", "तुस कियां ओ?", "मैं ठीक आं।", "फिरी मिलगे",
         "Devanagari", "Dogri", "indian_languages"),
 "ar": ("مرحبا", "شكرا", "كيف حالك؟", "أنا بخير.", "إلى اللقاء",
        "Arabic", "Arabic", "world_languages"),
 "fr": ("Bonjour", "Merci", "Comment allez-vous ?", "Je vais bien.",
        "Au revoir", "Latin", "French", "world_languages"),
 "es": ("Hola", "Gracias", "¿Cómo está?", "Estoy bien.", "Adiós",
        "Latin", "Spanish", "world_languages"),
 "ru": ("Здравствуйте", "Спасибо", "Как дела?", "У меня всё хорошо.",
        "До свидания", "Cyrillic", "Russian", "world_languages"),
}


def new_languages(rng):
    out = []
    phrases = [(0, "hello"), (1, "thank you"), (2, "how are you"),
               (3, "I am fine"), (4, "goodbye")]
    contexts = ["school office", "hospital desk", "railway station",
                "market shop", "job interview", "library", "bank branch",
                "community meeting"]
    for code, vals in NEW_LANGS.items():
        name, category = vals[6], vals[7]
        for idx, eng in phrases:
            for person in NAMES[:20]:
                out.append(_single(category, code,
                    f"{person}: How do I say '{eng}' in {name}? Reply in "
                    f"{name} script.",
                    f"{vals[idx]}\n\nThat is '{eng}' in {name}, written in "
                    f"{vals[5]} script. Use the polite form with elders "
                    f"and officials.",
                    ["translation", "script"]))
            for city in CITIES[:15]:
                out.append(_single(category, code,
                    f"Translate '{eng}' to {name} for a sign in {city}. "
                    f"Only give the translation and script name.",
                    f"{vals[idx]} ({name}, {vals[5]} script)",
                    ["translation", "signage"]))
        for person, city in itertools.product(NAMES[:10], CITIES[:10]):
            out.append(_single(category, code,
                f"{vals[0]}! I am {person} from {city}. Reply in my "
                f"language and ask how I am.",
                f"{vals[0]}, {person}! {vals[2]}",
                ["reply_in_language", "greeting"]))
        for ci, context in enumerate(contexts):
            for pi, person in enumerate(NAMES[:10]):
                city = CITIES[(ci + pi) % len(CITIES)]
                out.append(_single(category, code,
                    f"I am {person} in {city}, visiting a {context}. "
                    f"Greet me in {name}, thank me for coming, and ask "
                    f"how I am. Use {name} script, then a short English "
                    f"gloss.",
                    f"{vals[0]}, {person}! {vals[1]}. {vals[2]}\n\n"
                    f"Gloss: hello, thank you, and how are you — in "
                    f"{name} ({vals[5]} script), suitable for a {context} "
                    f"in {city}.",
                    ["reply_in_language", "context", "greeting"]))
    return out


def expansion_rows(rng):
    """All v0.4 single-turn rows (new categories + new languages)."""
    rows = []
    for fn in (finance_money, data_analytics, health_wellness,
               creative_writing, government_services, new_languages):
        rows.extend(fn(rng))
    return rows
