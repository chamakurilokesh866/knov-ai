#!/usr/bin/env python3
"""v0.5 expansion for WiseNtry AI scratch SFT (100k+ train target).

More natural multi-turn conversations (new scenario families incl.
native-script Tamil/Bengali/Marathi/Kannada/Malayalam dialogues), new
categories (science_general, geography, technology_basics,
math_practice), deeper documents/coding/reasoning/study/career rows and
8 more world languages (Italian, Portuguese, Dutch, Japanese, Korean,
Thai, Vietnamese, Indonesian).

Honest provenance: authored scenario templates with programmatically
varied names, cities, numbers and phrasing, computed correct answers,
same ``templated_authored_seed`` source label. No teacher model, no
real user chats, no scraped text.
"""
from __future__ import annotations
import itertools
import math

SYSTEM = ("You are WiseNtry AI. Answer helpfully, in the user's language and "
          "script, with detail by default and honest uncertainty.")

NAMES = ["Lokesh", "Ananya", "Priya", "Arjun", "Sneha", "Rahul", "Kavya",
         "Vikram", "Meera", "Aditya", "Divya", "Kiran", "Nisha", "Ravi",
         "Pooja", "Suresh", "Aisha", "Manoj", "Rekha", "Nikhil", "Farhan",
         "Shruti", "Deepak", "Lakshmi", "Imran", "Tanvi", "Gopal", "Ritu",
         "Sanjay", "Geeta", "Varun", "Shalini", "Karthik", "Anjali",
         "Rohit", "Mala", "Sameer", "Ishita", "Pranav", "Zoya", "Harsha",
         "Keerthi", "Mohan", "Sana", "Tejas", "Vidya", "Yash", "Chitra",
         "Abhishek", "Bhavya", "Charan", "Deepika", "Eshwar", "Fatima",
         "Ganesh", "Hema", "Indira", "Jatin", "Kavitha", "Lalit", "Manasa",
         "Naveen", "Oviya", "Pavan", "Rashmi", "Sagar", "Trisha", "Uday",
         "Vaishnavi", "Wasim", "Yamini", "Zaid", "Amrutha", "Bhaskar",
         "Chandana", "Dinesh", "Elina", "Firoz", "Gayatri", "Hari",
         "Irfan", "Jyothi"]
CITIES = ["Hyderabad", "Bengaluru", "Chennai", "Mumbai", "Delhi", "Kolkata",
          "Pune", "Ahmedabad", "Kochi", "Jaipur", "Lucknow", "Indore",
          "Vijayawada", "Coimbatore", "Nagpur", "Surat", "Patna", "Bhopal",
          "Mysuru", "Madurai", "Visakhapatnam", "Thiruvananthapuram",
          "Guwahati", "Chandigarh", "Berlin", "Munich", "Hamburg",
          "Warangal", "Tirupati", "Mangalore", "Kurnool", "Nellore",
          "Guntur", "Salem", "Trichy", "Kozhikode", "Thrissur", "Vadodara",
          "Rajkot", "Kanpur", "Agra", "Varanasi", "Ranchi", "Raipur",
          "Dehradun", "Shimla", "Goa", "Puducherry", "Frankfurt",
          "Stuttgart", "Cologne", "Leipzig", "Dresden", "Freiburg"]
OPENERS = ["Hi", "Hello", "Hey", "Namaste", "Hi there", "Hello hello",
           "Good morning", "Good evening", "Namaskar"]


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


# ---------------- Natural conversations v3: new families ----------------

def college_admission(rng):
    name, city = _who(rng)
    course = rng.choice(["B.Tech CSE", "B.Sc Data Science", "B.Com",
                         "MBBS", "B.Pharm", "BBA", "M.Sc Statistics",
                         "B.Des", "BA Economics", "B.Sc Nursing"])
    fee = rng.choice([45000, 65000, 85000, 120000, 180000, 250000])
    years = rng.choice([3, 4, 5]); total = fee * years
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Got "
                 f"admission for {course}, fee ₹{fee:,}/year for {years} "
                 f"years. Total cost and what to check?"),
        ("assistant", f"Fees alone: ₹{fee:,} × {years} = ₹{total:,}. Add "
                      f"hostel, food, books, transport and exam fees. Check "
                      f"accreditation, placement record (ask for median, not "
                      f"just highest package), refund policy and whether "
                      f"the fee can increase yearly."),
        ("user", "College is asking full first-year fee in 3 days. Pressure "
                 "tactic?"),
        ("assistant", "Deadlines are normal, but verify the college on the "
                      "official university/AICTE/UGC listings first, pay "
                      "only to the institution's account (never a personal "
                      "account), and get a stamped receipt with refund "
                      "terms."),
        ("user", rng.choice(["Parents prefer a college near home instead.",
                             "I also have a cheaper option with lower "
                             "placements."])),
        ("assistant", "Compare total cost vs outcomes honestly: course "
                      "quality, faculty, internships, city exposure and "
                      "your own effort matter more than brand alone. Make "
                      "a two-column list and decide with family, not under "
                      "deadline panic."),
    ]
    return _multi("en", turns, ["education", "money", "follow_up",
                                "correction", "casual"])


def hostel_life(rng):
    name, city = _who(rng)
    mates = rng.choice([2, 3, 4]); rent = rng.choice(
        [3500, 4500, 5500, 7000, 9000])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, {name} here, moving to a hostel "
                 f"in {city}, {mates} sharing, ₹{rent:,}/month. Survival "
                 f"tips?"),
        ("assistant", f"First week essentials: lock for your cupboard, "
                      f"extension board, bucket/mug, basic medicines, "
                      f"photocopies of documents, and a small emergency "
                      f"cash stash. At ₹{rent:,}, confirm if food, Wi-Fi "
                      f"and laundry are included or extra."),
        ("user", "Roommate snores and keeps lights on late. How to handle?"),
        ("assistant", "Talk politely first with a specific request: lights "
                      "off by 11, use a small lamp after. Earplugs/eye mask "
                      "help meanwhile. If it continues, ask the warden for "
                      "a room change — don't let sleep loss hit your "
                      "studies or health."),
        ("user", "Mess food is boring. Budget-friendly upgrades?"),
        ("assistant", "Keep curd, eggs, peanuts, bananas and instant oats "
                      "for protein gaps. One outside meal a week with "
                      "friends is fine; daily ordering is what breaks "
                      "student budgets."),
    ]
    return _multi("en", turns, ["student_life", "follow_up", "casual"])


def part_time_germany(rng):
    name = rng.choice(NAMES)
    job = rng.choice(["warehouse associate", "cafe assistant",
                      "delivery rider", "supermarket cashier",
                      "library assistant", "tutor"])
    hours = rng.choice([8, 10, 12, 15, 20])
    wage = rng.choice([13, 14, 15, 16, 17, 18])
    monthly = hours * wage * 4
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name}, Indian student in "
                 f"Berlin. Got a {job} offer, {hours} hrs/week at "
                 f"€{wage}/hour. Monthly pay and anything to check?"),
        ("assistant", f"Roughly {hours} × €{wage} × 4 weeks ≈ €{monthly:,}/"
                      f"month before deductions. Check: written contract, "
                      f"your student work limits (Werkstudent 20 hrs/week "
                      f"in lecture time is the usual rule), tax class, and "
                      f"that the employer registers you properly. Verify "
                      f"current rules with your university/expat office."),
        ("user", "They want me to start before signing anything. Okay?"),
        ("assistant", "Not okay. No contract, no work — you risk unpaid "
                      "wages and insurance problems if injured. A legit "
                      "employer signs first, even for mini-jobs."),
        ("user", "German is only A1. Will I manage at work?"),
        ("assistant", "For many student jobs, basic German + English works. "
                      "Learn 30 job-specific phrases, be honest about your "
                      "level, and keep improving — employers respect effort "
                      "and reliability."),
    ]
    return _multi("en", turns, ["career", "germany", "money", "follow_up",
                                "casual"])


def laptop_buying(rng):
    name, city = _who(rng)
    budget = rng.choice([35000, 45000, 55000, 70000, 90000, 120000])
    use = rng.choice(["coding and data science", "college and notes",
                      "video editing", "gaming plus studies",
                      "office work and Excel", "online classes"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Laptop "
                 f"for {use}, budget ₹{budget:,}. What specs matter?"),
        ("assistant", f"For {use} within ₹{budget:,}: prioritise 16 GB RAM, "
                      f"512 GB SSD, a recent CPU, and a good screen over "
                      f"flashy graphics. Check weight, battery, ports, "
                      f"warranty and service centres near {city}."),
        ("user", "Shopkeeper pushing extended warranty and antivirus bundle."),
        ("assistant", "Skip the antivirus bundle (built-in protection is "
                      "enough for most people). Extended warranty only if "
                      "it covers accidental damage at a fair price and you "
                      "travel a lot — read exclusions first."),
        ("user", rng.choice(["Wait, budget dropped by ₹10,000 actually.",
                             "Should I consider a refurbished one?"])),
        ("assistant", "Then protect RAM/SSD and compromise on screen size or "
                      "brand tier. Refurbished from the brand's own store "
                      "with warranty can be smart; random used laptops "
                      "without battery/health checks are a gamble."),
    ]
    return _multi("en", turns, ["shopping", "tech_help", "follow_up",
                                "correction", "casual"])


def learning_course(rng):
    name, city = _who(rng)
    skill = rng.choice(["Python", "SQL", "Power BI", "German A2",
                        "Excel", "React", "Machine Learning basics",
                        "spoken English", "Tally + GST", "video editing"])
    weeks = rng.choice([4, 6, 8, 12]); mins = rng.choice([30, 45, 60, 90])
    total_h = weeks * 7 * mins // 60
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Want to "
                 f"learn {skill} in {weeks} weeks, {mins} minutes daily. "
                 f"Realistic?"),
        ("assistant", f"That's about {total_h} hours total — enough for "
                      f"solid basics in {skill} if you practise, not just "
                      f"watch videos. Rule: 20% learn, 80% do small tasks. "
                      f"One tiny project every week beats ten certificates."),
        ("user", "I keep buying courses and not finishing. Fix?"),
        ("assistant", "One course at a time, fixed daily slot, phone in "
                      "another room. Track streaks on paper. Finish ugly "
                      "and complete rather than perfect and abandoned."),
        ("user", "How do I prove the skill for jobs?"),
        ("assistant", f"Build 2–3 small public projects in {skill}, write "
                      f"what problem each solves, and keep them on GitHub/"
                      f"portfolio. Employers trust proof over course lists."),
    ]
    return _multi("en", turns, ["study", "career", "follow_up", "casual"])


def youtube_channel(rng):
    name, city = _who(rng)
    niche = rng.choice(["cooking in Telugu", "study tips", "travel vlogs",
                        "tech reviews in Hindi", "comedy skits",
                        "farming tips", "job updates", "devotional songs"])
    subs = rng.choice([0, 120, 850, 3200, 15000])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}, YouTube "
                 f"channel on {niche}, {subs:,} subscribers. Growth tips "
                 f"that actually work?"),
        ("assistant", f"At {subs:,} subs, focus on: one clear audience, "
                      f"titles that promise a specific benefit, first 15 "
                      f"seconds hooking the payoff, and consistent posting "
                      f"you can sustain. Study your top 3 videos' retention "
                      f"graphs — viewers tell you what works."),
        ("user", "Should I buy subscribers to look big?"),
        ("assistant", "Never. Fake subs kill watch time, can get the "
                      "channel penalised, and brands check engagement. "
                      "Slow real growth compounds; bought numbers don't."),
        ("user", "When can I earn from it realistically?"),
        ("assistant", "Ad revenue needs Partner Program eligibility and "
                      "views in your niche; many creators earn earlier via "
                      "affiliate links, services or local business "
                      "promotions — disclose paid promotions clearly."),
    ]
    return _multi("en", turns, ["creative", "small_business", "follow_up",
                                "casual"])


def freelancing_client(rng):
    name, city = _who(rng)
    work = rng.choice(["a logo", "a website", "video editing",
                       "Excel dashboard", "content writing",
                       "social media posters", "a Python script"])
    price = rng.choice([3000, 5000, 8000, 15000, 25000, 40000])
    advance = price // 2
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Client "
                 f"wants {work} for ₹{price:,}. How to start safely?"),
        ("assistant", f"Written scope first: deliverables, revisions, "
                      f"timeline, payment terms. Take advance — 50% is "
                      f"₹{advance:,} — before starting, balance on delivery. "
                      f"Share watermarked previews until final payment."),
        ("user", "Client keeps adding extra work free. 'Small change' daily."),
        ("assistant", "Politely price it: \"Happy to add that; it will be "
                      "₹X and one extra day. Shall I update the scope?\" "
                      "Scope creep stops when changes have a price tag."),
        ("user", "Payment delayed 2 weeks after delivery. Next step?"),
        ("assistant", "Reminder with invoice + agreed terms, then a firmer "
                      "date-bound message. For future clients: smaller "
                      "milestones, advance always, and contracts even for "
                      "small work."),
    ]
    return _multi("en", turns, ["career", "money", "follow_up", "casual"])


def home_renovation(rng):
    name, city = _who(rng)
    work = rng.choice(["painting 2BHK", "kitchen cabinets", "bathroom "
                       "tiling", "false ceiling", "waterproofing terrace",
                       "wardrobes"])
    quote = rng.choice([40000, 75000, 120000, 200000, 350000])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} in {city}. Contractor "
                 f"quoted ₹{quote:,} for {work}. Fair? What to check?"),
        ("assistant", f"Get 2–3 itemised quotes for {work}: material brand/"
                      f"grade, labour, area measurement, timeline, payment "
                      f"stages. A single lump sum of ₹{quote:,} hides where "
                      f"money goes; itemised quotes expose it."),
        ("user", "He wants 70% advance before starting."),
        ("assistant", "Too much. Stage payments: small advance for material, "
                      "then on milestones, final 10% after finishing and "
                      "cleaning. Keep photos of each stage and bills for "
                      "materials in your name."),
        ("user", "Any written agreement needed for this size?"),
        ("assistant", "Yes — one page with scope, materials, price, dates, "
                      "payment stages and warranty, signed by both. It "
                      "prevents most disputes."),
    ]
    return _multi("en", turns, ["home", "money", "follow_up", "casual"])


def vehicle_service(rng):
    name, city = _who(rng)
    vehicle = rng.choice(["bike", "scooter", "hatchback car", "SUV",
                          "electric scooter"])
    km = rng.choice([5000, 10000, 20000, 40000, 60000])
    quote = rng.choice([1500, 3500, 6000, 9500, 15000])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. My "
                 f"{vehicle} at {km:,} km, service quote ₹{quote:,}. "
                 f"What's essential vs upsell?"),
        ("assistant", f"Essential at {km:,} km: engine oil/filter (or "
                      f"battery/health check for EV), brakes, tyres, "
                      f"coolant/chain as applicable. Ask for the job card "
                      f"with each item priced before approving ₹{quote:,}."),
        ("user", "They added 'engine decarbonising' and 'AC disinfectant'."),
        ("assistant", "Classic upsells unless symptoms exist. Ask what "
                      "problem each solves and what happens if skipped. "
                      "Keep old parts returned to you — proof of replacement."),
        ("user", "Authorised centre or local mechanic?"),
        ("assistant", "Under warranty: authorised. After warranty: a "
                      "trusted local mechanic with genuine parts is often "
                      "cheaper; keep service records either way for resale."),
    ]
    return _multi("en", turns, ["vehicle", "money", "follow_up", "casual"])


def pet_care(rng):
    name, city = _who(rng)
    pet = rng.choice(["puppy", "kitten", "adult dog", "adult cat",
                      "parrot", "goldfish"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Just got "
                 f"a {pet}. First-month care basics?"),
        ("assistant", f"Vet visit first: health check, vaccination and "
                      f"deworming schedule for your {pet}. Fixed feeding "
                      f"times, clean water always, safe space to rest, and "
                      f"no human medicines/chocolate/onion-type foods "
                      f"without vet advice."),
        ("user", "It cries at night. Neighbours complaining."),
        ("assistant", "New pets need settling time. Keep a worn cloth with "
                      "your scent near its bed, toilet break before sleep, "
                      "and a calm routine. Persistent distress, not eating, "
                      "or vomiting/diarrhoea means vet, not waiting."),
        ("user", "Monthly cost roughly?"),
        ("assistant", "Food, litter/essentials, vet buffer and grooming "
                      "vary by size and city; keep a separate small "
                      "emergency fund for pets — vet emergencies are when "
                      "owners feel the pinch."),
    ]
    return _multi("en", turns, ["pets", "family", "follow_up", "casual"])


def elder_care(rng):
    name, city = _who(rng)
    parent = rng.choice(["mother", "father", "grandmother", "grandfather"])
    age = rng.randint(62, 88)
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. My "
                 f"{parent} is {age} and lives alone. How do I support "
                 f"from far?"),
        ("assistant", f"Build a system, {name}: daily call at a fixed time, "
                      f"trusted neighbour with a spare key, medicines "
                      f"organiser, doctor/hospital numbers on the fridge, "
                      f"and monthly health check reminders. Video calls "
                      f"help you spot changes early."),
        ("user", "They refuse a helper at home. 'I can manage.'"),
        ("assistant", "Respect independence; start small — help only for "
                      "heavy tasks like cleaning or market trips, framed "
                      "as convenience, not incapacity. Involve them in "
                      "choosing the person."),
        ("user", "Scam calls are targeting them a lot."),
        ("assistant", "Set a family rule: no OTP/PIN/bank details to any "
                      "caller, ever; hang up and call you. Enable bank "
                      "transaction alerts to your phone too if they agree, "
                      "and keep large savings in accounts without UPI."),
    ]
    return _multi("en", turns, ["family", "safety", "follow_up", "casual"])


def scholarship_app(rng):
    name, city = _who(rng)
    level = rng.choice(["Class 12", "undergraduate", "postgraduate",
                        "study abroad", "ITI/diploma"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}, applying "
                 f"for {level} scholarships. How to find genuine ones?"),
        ("assistant", f"Start official: National Scholarship Portal, your "
                      f"state portal, university and trusted foundations. "
                      f"Genuine scholarships don't charge application fees "
                      f"to personal accounts. Note deadlines, income/"
                      f"category certificates needed, and renewals."),
        ("user", "A website asks ₹999 'processing fee' for guaranteed "
                 "scholarship."),
        ("assistant", "Red flag — guaranteed + fee to unknown account is a "
                      "common scam. Verify the organisation, check the "
                      "official portal listing, and never share OTP/bank "
                      "passwords."),
        ("user", "Essay writing tips for applications?"),
        ("assistant", "Specific beats generic: your goal, one real "
                      "challenge, what you did, how this scholarship "
                      "changes the next step. Keep it honest and within "
                      "the word limit; proofread aloud."),
    ]
    return _multi("en", turns, ["education", "safety", "follow_up",
                                "casual"])


def research_paper(rng):
    name, city = _who(rng)
    area = rng.choice(["NLP for Indian languages", "medical imaging",
                       "crop yield prediction", "fraud detection",
                       "traffic forecasting", "document OCR",
                       "recommendation systems", "air quality modelling"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Writing "
                 f"my first research paper on {area}. Structure help?"),
        ("assistant", f"Standard flow: problem → related work → method → "
                      f"experiments → results → limitations → conclusion. "
                      f"For {area}, state your dataset, baselines and "
                      f"metrics clearly; reviewers trust reproducible "
                      f"details over big claims."),
        ("user", "My results are only slightly better than baseline."),
        ("assistant", "Honest small gains with good analysis beat inflated "
                      "numbers. Show per-category/per-language breakdowns, "
                      "error cases, and what you'd improve. Never fabricate "
                      "or cherry-pick results."),
        ("user", "A journal emailed promising publication in 7 days for a fee."),
        ("assistant", "Likely predatory. Check indexing claims on official "
                      "sites, editorial board, and whether your institution "
                      "recognises it. Real review takes weeks to months."),
    ]
    return _multi("en", turns, ["research", "study", "follow_up", "casual"])


def data_portfolio(rng):
    name, city = _who(rng)
    project = rng.choice(["sales dashboard", "churn prediction",
                          "OCR invoice extractor", "job-market analysis",
                          "movie recommender", "weather forecaster",
                          "chatbot for college FAQs"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Building "
                 f"a {project} for my data portfolio. How to make it "
                 f"stand out?"),
        ("assistant", f"Treat the {project} like a product: clear problem, "
                      f"data source stated, README with screenshots, "
                      f"limitations section, and one insight a business "
                      f"would act on. Recruiters skim; make the first "
                      f"screen answer 'so what?'"),
        ("user", "Dataset is small and messy. Hide that?"),
        ("assistant", "No — document cleaning steps and limits honestly. "
                      "Handling messy real data is the skill; pretending "
                      "it's clean fools nobody technical."),
        ("user", "How many projects are enough?"),
        ("assistant", "Three strong, finished, explained projects beat ten "
                      "half-done notebooks. Depth, documentation and a live "
                      "demo link matter most."),
    ]
    return _multi("en", turns, ["career", "data", "follow_up", "casual"])


def german_bureaucracy(rng):
    name = rng.choice(NAMES)
    task, docs = rng.choice([
        ("Anmeldung (address registration)",
         "passport, Wohnungsgeberbestätigung from landlord, filled form"),
        ("residence permit extension",
         "passport, enrolment certificate, blocked account/financing "
         "proof, health insurance, biometric photo"),
        ("opening a bank account",
         "passport, Anmeldung, tax ID when it arrives, student ID"),
        ("getting a tax ID (Steuer-ID)",
         "it usually arrives by post after Anmeldung; keep the letter safe"),
        ("semester ticket / transport pass",
         "student ID and enrolment certificate"),
    ])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name}, new student in "
                 f"Germany. Need {task}. What documents and tips?"),
        ("assistant", f"Generally: {docs}. Book appointments early (slots "
                      f"fill fast), carry originals + copies, and check "
                      f"your city's official website for the exact current "
                      f"list — requirements vary by city and status."),
        ("user", "No appointments available for weeks. Panicking."),
        ("assistant", "Check early mornings for released slots, ask your "
                      "university international office, and keep proof you "
                      "tried booking. Don't pay random agents for "
                      "appointments."),
        ("user", "My German is A1. Will officials manage in English?"),
        ("assistant", "Often basic English works in big cities, but bring "
                      "translated document titles and key phrases. Polite "
                      "Guten Tag + prepared folder solves most visits."),
    ]
    return _multi("en", turns, ["germany", "documents", "follow_up",
                                "casual"])


def festival_cooking(rng):
    name, city = _who(rng)
    fest = rng.choice(["Sankranti", "Ugadi", "Onam", "Pongal", "Diwali",
                       "Eid", "Christmas", "Holi"])
    guests = rng.choice([6, 10, 15, 20, 30])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Cooking "
                 f"for {fest}, {guests} guests. Menu planning help?"),
        ("assistant", f"For {guests} guests: one rice/bread main, two "
                      f"curries (one rich, one light), dal/rasam, one "
                      f"fried item, sweet, and curd/buttermilk. Cook "
                      f"sweets and dry items a day early; keep the "
                      f"festival morning for fresh items only."),
        ("user", "How much rice for that many people?"),
        ("assistant", f"Roughly 60–75 g raw rice per person for a full "
                      f"meal with other items: about "
                      f"{guests * 70 / 1000:.1f} kg for {guests} guests. "
                      f"Cook slightly extra — leftover rice becomes lemon "
                      f"rice next day."),
        ("user", "One guest is diabetic, one Jain. Adjustments?"),
        ("assistant", "Keep a sugar-free sweet option and one no-onion-"
                      "garlic dish, labelled clearly. Asking guests "
                      "beforehand is hospitality, not formality."),
    ]
    return _multi("en", turns, ["cooking", "family", "follow_up",
                                "casual"])


def monsoon_safety(rng):
    name, city = _who(rng)
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} in {city}. Heavy "
                 f"monsoon rain this week, daily commute by "
                 f"{rng.choice(['bike', 'bus', 'metro', 'car', 'walking'])}. "
                 f"Safety checklist?"),
        ("assistant", f"Check weather/road alerts before leaving {city}, "
                      f"avoid waterlogged underpasses and open manholes, "
                      f"keep phone/documents in a waterproof pouch, and "
                      f"never touch fallen electric wires or poles in "
                      f"standing water."),
        ("user", "Water entered our street last year. Home prep?"),
        ("assistant", "Raise electronics/documents, keep torch, power "
                      "bank, drinking water and medicines ready, know your "
                      "area's relief/control-room number, and photograph "
                      "valuables for insurance."),
        ("user", "Mosquitoes and fever season also. Prevention?"),
        ("assistant", "No stagnant water in pots/coolers, use nets/"
                      "repellent, and see a doctor promptly for high "
                      "fever with body pain or rashes — don't self-"
                      "medicate antibiotics."),
    ]
    return _multi("en", turns, ["safety", "travel", "follow_up", "casual"])


def local_marketing(rng):
    name, city = _who(rng)
    business = rng.choice(["kirana store", "salon", "tiffin centre",
                           "tailor", "bakery", "mobile repair shop",
                           "tuition centre", "pharmacy"])
    budget = rng.choice([2000, 5000, 10000, 20000])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name}, running a {business} "
                 f"in {city}. Marketing budget ₹{budget:,}/month. Ideas?"),
        ("assistant", f"With ₹{budget:,}: Google Business Profile with "
                      f"photos/reviews (free), WhatsApp broadcast to "
                      f"existing customers (with permission), one local "
                      f"offer board, and pamphlets in nearby apartments. "
                      f"Track which brings customers — ask every new face "
                      f"'how did you hear of us?'"),
        ("user", "Instagram ads or pamphlets — which first?"),
        ("assistant", f"For a neighbourhood {business}, pamphlets + Google "
                      f"profile usually beat ads first. Test small: half "
                      f"budget each for one month, compare footfall."),
        ("user", "A competitor is copying my offers."),
        ("assistant", "Compete on service and trust: remember regulars' "
                      "preferences, honest pricing, quick complaint "
                      "resolution. Offers copy easily; reputation doesn't."),
    ]
    return _multi("en", turns, ["small_business", "marketing", "follow_up",
                                "casual"])


def mental_wellbeing(rng):
    name, city = _who(rng)
    stress = rng.choice(["exam pressure", "job search rejections",
                         "homesickness", "work deadlines",
                         "family expectations", "money worries"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Feeling "
                 f"low due to {stress}. Not looking for medical advice, "
                 f"just coping ideas."),
        ("assistant", f"Sorry you're going through this, {name}. Small "
                      f"anchors help: fixed sleep/wake time, daylight walk, "
                      f"one small completed task daily, talking to a "
                      f"trusted person, and limiting doom-scrolling. If "
                      f"low mood persists, affects daily life, or you ever "
                      f"feel unsafe, please reach out to a professional or "
                      f"a trusted helpline in your country right away."),
        ("user", "I compare myself with friends who seem ahead in life."),
        ("assistant", "Social media shows highlights, not full stories. "
                      "Compare with your past self: one skill, one habit, "
                      "one step this month. Your timeline is not a race "
                      "against theirs."),
        ("user", "Talking here helped a bit. Daily routine suggestion?"),
        ("assistant", "Morning light + walk, work in focused blocks with "
                      "breaks, one social touchpoint, screens down before "
                      "bed. Keep it boring and repeatable — routine is "
                      "medicine for chaotic weeks. I'm glad it helped."),
    ]
    return _multi("en", turns, ["wellness", "support", "follow_up",
                                "casual"])


def neighbour_society(rng):
    name, city = _who(rng)
    issue = rng.choice(["parking disputes", "loud music at night",
                        "water timing conflicts", "pet rules",
                        "maintenance fund transparency",
                        "lift breakdowns"])
    turns = [
        ("user", f"{rng.choice(OPENERS)}, I'm {name} from {city}. Apartment "
                 f"society issue: {issue}. How to resolve peacefully?"),
        ("assistant", f"Start with facts and courtesy: note dates/times, "
                      f"speak to the person/committee politely first, then "
                      f"a written request citing society bye-laws. Most "
                      f"{issue} settle with clear rules applied equally."),
        ("user", "Committee is not responding to emails."),
        ("assistant", "Send a registered letter/email with a deadline, "
                      "raise it in the general body meeting, and check "
                      "your state cooperative housing complaint route if "
                      "still ignored. Keep copies of everything."),
        ("user", "I don't want enemies in my own building."),
        ("assistant", "Wise. Separate the issue from the person, propose "
                      "solutions not blame, and thank people when they "
                      "cooperate. You have to live next to them after the "
                      "dispute ends."),
    ]
    return _multi("en", turns, ["home", "communication", "follow_up",
                                "casual"])


def _native_shopping(rng, code, greet, intro, ask, thanks, reply_thanks,
                     item, price):
    name, city = _who(rng)
    qty = rng.choice([1, 2, 3, 4, 5, 8, 10])
    total = price * qty
    turns = [
        ("user", intro.format(greet=greet, name=name, city=city, qty=qty,
                              item=item, price=price)),
        ("assistant", ask.format(greet=greet, name=name, qty=qty,
                                 price=price, total=total)),
        ("user", thanks),
        ("assistant", reply_thanks),
        ("user", rng.choice(["👍", "🙏", "Okay", "Super"])),
        ("assistant", ask.format(greet=greet, name=name, qty=qty,
                                 price=price, total=total).split("!")[0]
         + "!"),
    ]
    return _multi(code, turns, ["native_script", "follow_up", "casual",
                                "money"])


def tamil_native(rng):
    return _native_shopping(
        rng, "ta", "வணக்கம்",
        "{greet}, நான் {name}, {city} இலிருந்து. எனக்கு {qty} கிலோ {item} "
        "வேண்டும், விலை கிலோ ₹{price}. மொத்தம் எவ்வளவு?",
        "{greet} {name}! {qty} × ₹{price} = ₹{total} ஆகும். அதிகம் "
        "வாங்கினால் விலை குறைக்கச் சொல்லுங்கள்.",
        "நன்றி! நாளை மீண்டும் வருகிறேன்.",
        "மகிழ்ச்சி! நான் தமிழிலேயே பதில் தருகிறேன்.",
        rng.choice(["அரிசி", "பருப்பு", "சர்க்கரை", "மாவு"]), 55)


def bengali_native(rng):
    return _native_shopping(
        rng, "bn", "নমস্কার",
        "{greet}, আমি {name}, {city} থেকে। আমার {qty} কেজি {item} দরকার, "
        "দাম কেজি ₹{price}। মোট কত হবে?",
        "{greet} {name}! {qty} × ₹{price} = ₹{total} হবে। বেশি নিলে "
        "দাম কমাতে বলুন।",
        "ধন্যবাদ! কাল আবার আসব।",
        "খুশি হলাম! আমি বাংলাতেই উত্তর দেব।",
        rng.choice(["চাল", "ডাল", "চিনি", "আটা"]), 52)


def marathi_native(rng):
    return _native_shopping(
        rng, "mr", "नमस्कार",
        "{greet}, मी {name}, {city}हून. मला {qty} किलो {item} हवे आहेत, "
        "भाव किलो ₹{price}. एकूण किती?",
        "{greet} {name}! {qty} × ₹{price} = ₹{total} होतील. जास्त "
        "घेतल्यास भाव कमी करायला सांगा.",
        "धन्यवाद! उद्या पुन्हा येतो.",
        "आनंद झाला! मी मराठीतच उत्तर देईन.",
        rng.choice(["तांदूळ", "डाळ", "साखर", "पीठ"]), 58)


def kannada_native(rng):
    return _native_shopping(
        rng, "kn", "ನಮಸ್ಕಾರ",
        "{greet}, ನಾನು {name}, {city} ಇಂದ. ನನಗೆ {qty} ಕೆಜಿ {item} ಬೇಕು, "
        "ಬೆಲೆ ಕೆಜಿ ₹{price}. ಒಟ್ಟು ಎಷ್ಟು?",
        "{greet} {name}! {qty} × ₹{price} = ₹{total} ಆಗುತ್ತದೆ. ಹೆಚ್ಚು "
        "ತೆಗೆದುಕೊಂಡರೆ ಬೆಲೆ ಕಡಿಮೆ ಮಾಡಲು ಹೇಳಿ.",
        "ಧನ್ಯವಾದಗಳು! ನಾಳೆ ಮತ್ತೆ ಬರುತ್ತೇನೆ.",
        "ಸಂತೋಷ! ನಾನು ಕನ್ನಡದಲ್ಲೇ ಉತ್ತರಿಸುತ್ತೇನೆ.",
        rng.choice(["ಅಕ್ಕಿ", "ಬೇಳೆ", "ಸಕ್ಕರೆ", "ಹಿಟ್ಟು"]), 56)


def malayalam_native(rng):
    return _native_shopping(
        rng, "ml", "നമസ്കാരം",
        "{greet}, ഞാൻ {name}, {city} നിന്ന്. എനിക്ക് {qty} കിലോ {item} "
        "വേണം, വില കിലോ ₹{price}. ആകെ എത്ര?",
        "{greet} {name}! {qty} × ₹{price} = ₹{total} ആകും. കൂടുതൽ "
        "എടുത്താൽ വില കുറയ്ക്കാൻ പറയൂ.",
        "നന്ദി! നാളെ വീണ്ടും വരാം.",
        "സന്തോഷം! ഞാൻ മലയാളത്തിൽ തന്നെ മറുപടി തരാം.",
        rng.choice(["അരി", "പരിപ്പ്", "പഞ്ചസാര", "മാവ്"]), 54)


NATURAL_V3_FAMILIES = [college_admission, hostel_life, part_time_germany,
                       laptop_buying, learning_course, youtube_channel,
                       freelancing_client, home_renovation, vehicle_service,
                       pet_care, elder_care, scholarship_app,
                       research_paper, data_portfolio, german_bureaucracy,
                       festival_cooking, monsoon_safety, local_marketing,
                       mental_wellbeing, neighbour_society, tamil_native,
                       bengali_native, marathi_native, kannada_native,
                       malayalam_native]


def natural_conversations_v3(rng, target=30000):
    """Generate ``target`` unique-first-prompt multi-turn conversations
    from the v0.5 scenario families."""
    out, seen_first = [], set()
    attempts = 0
    while len(out) < target and attempts < target * 40:
        attempts += 1
        r = NATURAL_V3_FAMILIES[len(out) % len(NATURAL_V3_FAMILIES)](rng) \
            if attempts % 7 else rng.choice(NATURAL_V3_FAMILIES)(rng)
        first = r["messages"][1]["content"]
        if first in seen_first:
            continue
        seen_first.add(first)
        out.append(r)
    return out


# ---------------- Single-turn expansion v0.5 ----------------

def documents_v2(rng):
    out = []
    vendors = ["Sri Traders", "Nova Supplies", "GreenLeaf Services",
               "City Printers", "Alpha Logistics", "Bright Books",
               "Kaveri Foods", "Metro Electronics"]
    items = [("notebooks", 120), ("printer paper", 450), ("textbooks", 650),
             ("desk lamps", 980), ("backpacks", 1240), ("water bottles", 240),
             ("first-aid kits", 560), ("laptop stands", 1500)]
    for i, (vendor, (item, price), qty, tax) in enumerate(itertools.product(
            vendors, items, (1, 2, 3, 4, 5, 8), (0, 5, 12, 18))):
        subtotal = qty * price
        tax_amt = round(subtotal * tax / 100)
        total = subtotal + tax_amt
        day, month = 1 + i % 28, 1 + i % 12
        doc = (f"Receipt R-{7000 + i}\n{vendor}\nDate: {day:02d}/{month:02d}"
               f"/2026\n{item} x {qty} @ ₹{price:,}\nSubtotal: "
               f"₹{subtotal:,}\nGST {tax}%: ₹{tax_amt:,}\nTotal: ₹{total:,}")
        out.append(_single("documents", "en",
            f"Extract vendor, date, item, quantity, subtotal, GST and total "
            f"from this receipt. Verify the arithmetic.\n\n{doc}",
            f"- Vendor: {vendor}\n- Date: {day:02d}/{month:02d}/2026\n"
            f"- Item: {item} × {qty} @ ₹{price:,}\n"
            f"- Subtotal: ₹{subtotal:,}\n- GST {tax}%: ₹{tax_amt:,}\n"
            f"- Total: ₹{total:,}\n\nCheck: {qty} × ₹{price:,} = "
            f"₹{subtotal:,}; plus {tax}% GST (₹{tax_amt:,}) = ₹{total:,}. "
            f"Matches the receipt.",
            ["receipt", "extraction", "gst", "field_accuracy"]))
    # Salary slips
    for person, basic, allow in itertools.product(
            NAMES[:24], (18000, 20000, 30000, 40000, 50000, 65000, 80000, 100000),
            (2000, 5000, 8000, 12000)):
        hra = basic * 40 // 100
        pf = basic * 12 // 100
        gross = basic + hra + allow
        net = gross - pf
        doc = (f"Salary Slip — {person}\nBasic: ₹{basic:,}\nHRA (40%): "
               f"₹{hra:,}\nAllowances: ₹{allow:,}\nPF deduction (12% of "
               f"basic): ₹{pf:,}\nNet pay: ₹{net:,}")
        out.append(_single("documents", "en",
            f"From this salary slip, state gross pay, total deductions and "
            f"net pay. Verify.\n\n{doc}",
            f"- Gross pay: ₹{basic:,} + ₹{hra:,} + ₹{allow:,} = "
            f"₹{gross:,}\n- Deductions: PF ₹{pf:,}\n- Net pay: ₹{gross:,} "
            f"− ₹{pf:,} = **₹{net:,}**\n\nMatches the slip. Tax/TDS, if "
            f"applicable, would reduce net further.",
            ["salary_slip", "extraction", "field_accuracy"]))
    # Utility bills
    for city, units, rate in itertools.product(
            CITIES[:24], (60, 80, 120, 180, 240, 320, 450, 600, 800, 1000),
            (5, 6, 8)):
        amount = units * rate
        fixed = 100
        out.append(_single("documents", "en",
            f"Electricity bill, {city}: {units} units at ₹{rate}/unit plus "
            f"₹{fixed} fixed charge. Total payable and per-unit effective "
            f"cost?",
            f"Energy charge: {units} × ₹{rate} = ₹{amount:,}. "
            f"Total = ₹{amount:,} + ₹{fixed} = **₹{amount + fixed:,}**. "
            f"Effective cost ≈ ₹{(amount + fixed) / units:.2f}/unit "
            f"including the fixed charge.",
            ["utility_bill", "calculation"]))
    # Marksheets
    for person, maths, science in itertools.product(
            NAMES[:24], (55, 68, 74, 82, 90, 97), (58, 66, 75, 84, 91, 96)):
        english, social, hindi = 70, 76, 80
        total = maths + science + english + social + hindi
        pct = total / 5
        doc = (f"Marksheet — {person}\nMaths: {maths}\nScience: {science}\n"
               f"English: {english}\nSocial: {social}\nHindi: {hindi}\n"
               f"(each out of 100)")
        out.append(_single("documents", "en",
            f"Compute total, percentage and highest subject from this "
            f"marksheet.\n\n{doc}",
            f"Total = {maths}+{science}+{english}+{social}+{hindi} = "
            f"**{total}/500**. Percentage = **{pct:.1f}%**. Highest subject: "
            f"{'Maths' if maths >= science else 'Science'} "
            f"({max(maths, science)}).",
            ["marksheet", "extraction", "calculation"]))
    # Travel tickets
    pairs = [(CITIES[i], CITIES[i + 7]) for i in range(24)]
    for (src, dst), cls, pax, day in itertools.product(
            pairs, ("Sleeper", "3AC", "2AC", "Chair Car"), (1, 2, 3, 4),
            (3, 7, 11, 15, 19)):
        fare = {"Sleeper": 450, "3AC": 1150, "2AC": 1650,
                "Chair Car": 680}[cls]
        total = fare * pax
        doc = (f"E-Ticket\n{src} → {dst}\nClass: {cls}\nPassengers: {pax}\n"
               f"Date: {day:02d}/08/2026\nFare per passenger: ₹{fare:,}\n"
               f"Total: ₹{total:,}")
        out.append(_single("documents", "en",
            f"Extract route, class, passengers, date and total fare from "
            f"this ticket.\n\n{doc}",
            f"- Route: {src} → {dst}\n- Class: {cls}\n- Passengers: {pax}\n"
            f"- Date: {day:02d}/08/2026\n- Total fare: {pax} × ₹{fare:,} "
            f"= **₹{total:,}**",
            ["ticket", "extraction", "field_accuracy"]))
    # Rent receipts
    for tenant, city, rent in itertools.product(
            NAMES[:20], CITIES[:14], (6000, 9000, 12000, 16000, 22000)):
        out.append(_single("documents", "en",
            f"Draft a rent receipt: {tenant} paid ₹{rent:,} rent for a "
            f"flat in {city} for June 2026, paid by UPI.",
            f"**Rent Receipt**\nReceived from {tenant} the sum of "
            f"₹{rent:,} towards rent for June 2026 for the flat in "
            f"{city}, paid via UPI.\n\nLandlord signature: ______  "
            f"Date: ______\n(Attach UPI transaction reference for records; "
            f"HRA claims may need landlord PAN above thresholds — verify "
            f"current rules.)",
            ["rent_receipt", "template"]))
    # Bank statement summary
    for person, opening, credit in itertools.product(
            NAMES[:24], (5000, 12000, 25000, 40000, 75000, 120000),
            (3000, 8000, 15000, 30000, 60000)):
        debit = credit // 2
        closing = opening + credit - debit
        doc = (f"Statement — {person}\nOpening balance: ₹{opening:,}\n"
               f"Credits: ₹{credit:,}\nDebits: ₹{debit:,}\n"
               f"Closing balance: ₹{closing:,}")
        out.append(_single("documents", "en",
            f"Verify the closing balance in this statement summary.\n\n{doc}",
            f"Closing = opening + credits − debits = ₹{opening:,} + "
            f"₹{credit:,} − ₹{debit:,} = **₹{closing:,}**. Matches the "
            f"statement.",
            ["bank_statement", "extraction", "calculation"]))
    return out


def coding_v2(rng):
    out = []
    # GCD / LCM
    for a, b in itertools.product(range(12, 132, 6), range(8, 108, 5)):
        g = math.gcd(a, b); l = a * b // g
        out.append(_single("coding", "en",
            f"Python: gcd and lcm of {a} and {b}. Code and output.",
            f"```python\nimport math\nprint(math.gcd({a}, {b}), "
            f"math.lcm({a}, {b}))\n```\n\nOutput:\n```\n{g} {l}\n```\n"
            f"Check: gcd × lcm = {g} × {l} = {g * l} = {a} × {b}.",
            ["python", "math"]))
    # Prime check
    def is_prime(n):
        return n > 1 and all(n % d for d in range(2, int(n ** .5) + 1))
    for n in range(11, 220, 3):
        out.append(_single("coding", "en",
            f"Is {n} prime? Show a short Python check and answer.",
            f"```python\nn = {n}\nprint(n > 1 and all(n % d for d in "
            f"range(2, int(n**0.5) + 1)))\n```\n\nOutput: "
            f"`{is_prime(n)}` — {n} is "
            f"{'prime' if is_prime(n) else 'not prime'}. Testing divisors "
            f"only up to √n is enough.",
            ["python", "prime"]))
    # Fibonacci
    fib = [0, 1]
    for _ in range(60):
        fib.append(fib[-1] + fib[-2])
    for n in range(5, 45):
        out.append(_single("coding", "en",
            f"Python: {n}th Fibonacci number (starting F(0)=0, F(1)=1).",
            f"```python\na, b = 0, 1\nfor _ in range({n}):\n    a, b = b, "
            f"a + b\nprint(a)\n```\n\nOutput:\n```\n{fib[n]}\n```",
            ["python", "fibonacci"]))
    # List operations
    for a, b, c in itertools.product((3, 7, 12, 20), (5, 9, 14, 25),
                                     (2, 8, 16, 30)):
        vals = [a, b, c, b, a + c]
        out.append(_single("coding", "en",
            f"Python list {vals}: sum, max, min, sorted unique values?",
            f"```python\nvals = {vals}\nprint(sum(vals), max(vals), "
            f"min(vals), sorted(set(vals)))\n```\n\nOutput:\n```\n"
            f"{sum(vals)} {max(vals)} {min(vals)} {sorted(set(vals))}\n```",
            ["python", "lists"]))
        evens = [v for v in vals if v % 2 == 0]
        out.append(_single("coding", "en",
            f"Python: filter even numbers from {vals} with a comprehension.",
            f"```python\nvals = {vals}\nprint([v for v in vals if v % 2 "
            f"== 0])\n```\n\nOutput:\n```\n{evens}\n```",
            ["python", "comprehension"]))
    # Dict counting
    word_sets = [["apple", "banana", "apple", "mango", "banana", "apple"],
                 ["red", "blue", "red", "green", "blue", "red"],
                 ["cat", "dog", "cat", "cat", "bird", "dog"],
                 ["hi", "hello", "hi", "hey", "hello", "hi"]]
    for words in word_sets:
        for person in NAMES[:20]:
            counts = {}
            for w in words:
                counts[w] = counts.get(w, 0) + 1
            out.append(_single("coding", "en",
                f"{person} asks: Python count occurrences in {words} "
                f"using a dict.",
                f"```python\nfrom collections import Counter\n"
                f"print(Counter({words}))\n```\n\nCounts: {counts}. "
                f"Counter is a dict subclass built for exactly this.",
                ["python", "dict", "counter"]))
    # Debugging explanations
    errors = [
        ("IndexError: list index out of range",
         "you accessed an index beyond the list length; check len() and "
         "remember indexes start at 0"),
        ("KeyError: 'name'",
         "the dict has no 'name' key; use .get('name') or check keys first"),
        ("TypeError: unsupported operand type(s) for +: 'int' and 'str'",
         "you added a number and text; convert with int()/str() first"),
        ("IndentationError: unexpected indent",
         "spaces/tabs are inconsistent; use 4 spaces per level everywhere"),
        ("NameError: name 'total' is not defined",
         "the variable is used before assignment or misspelled"),
        ("ZeroDivisionError: division by zero",
         "guard the denominator: if it can be 0, handle that case first"),
        ("ValueError: invalid literal for int()",
         "the text isn't a number; validate input before converting"),
        ("AttributeError: 'NoneType' object has no attribute 'append'",
         "the variable is None — a function probably returned nothing"),
        ("ModuleNotFoundError: No module named 'pandas'",
         "install it in the same environment (pip install pandas) or "
         "activate the right venv"),
        ("SyntaxError: expected ':'",
         "a colon is missing after if/for/def line"),
        ("FileNotFoundError: [Errno 2] No such file or directory",
         "check the path and working directory; use absolute paths while "
         "debugging"),
        ("RecursionError: maximum recursion depth exceeded",
         "the base case is missing or never reached"),
    ]
    for err, fix in errors:
        for person in NAMES[:40]:
            out.append(_single("coding", "en",
                f"{person} got this Python error: {err}. What does it mean "
                f"and how to fix?",
                f"**{err}** means {fix}. Read the last line of the "
                f"traceback first, then the line number it points to — "
                f"that pair solves most beginner errors.",
                ["python", "debugging"]))
    # SQL joins
    joins = [("orders", "customers", "customer_id"),
             ("students", "classes", "class_id"),
             ("employees", "departments", "department_id"),
             ("sales", "regions", "region_id"),
             ("books", "authors", "author_id"),
             ("patients", "wards", "ward_id")]
    for left, right, key in joins:
        for kind in ("INNER", "LEFT", "RIGHT"):
            for limit in (5, 10, 25, 50, 100):
                out.append(_single("coding", "en",
                    f"SQL {kind} JOIN {left} with {right} on {key}, "
                    f"limit {limit}. Explain the join type.",
                    f"```sql\nSELECT *\nFROM {left}\n{kind} JOIN {right}\n"
                    f"  ON {left}.{key} = {right}.{key}\nLIMIT {limit};\n"
                    f"```\n{kind} JOIN " +
                    {"INNER": "keeps only rows matching in both tables.",
                     "LEFT": f"keeps all {left} rows, NULLs where "
                             f"{right} has no match.",
                     "RIGHT": f"keeps all {right} rows, NULLs where "
                              f"{left} has no match."}[kind],
                    ["sql", "join"]))
    # JavaScript array methods
    for a, b, c in itertools.product((2, 5, 9), (3, 7, 12), (4, 8, 15)):
        vals = [a, b, c]
        doubled = [v * 2 for v in vals]
        out.append(_single("coding", "en",
            f"JavaScript: double every number in {vals} using map.",
            f"```js\nconst vals = {vals};\nconsole.log(vals.map(v => "
            f"v * 2)); // {doubled}\n```\nmap returns a new array; the "
            f"original is unchanged.",
            ["javascript", "map"]))
        out.append(_single("coding", "en",
            f"JavaScript: sum of {vals} using reduce.",
            f"```js\nconst vals = {vals};\nconsole.log(vals.reduce("
            f"(s, v) => s + v, 0)); // {sum(vals)}\n```\nThe 0 is the "
            f"starting value of the accumulator.",
            ["javascript", "reduce"]))
    # Regex
    regex_tasks = [
        ("validate a 10-digit Indian mobile number starting 6-9",
         r"^[6-9]\d{9}$"),
        ("match a simple email", r"^[\w.]+@[\w.]+\.\w+$"),
        ("find all numbers in text", r"\d+"),
        ("match a date DD/MM/YYYY", r"^\d{2}/\d{2}/\d{4}$"),
        ("match Indian PIN code", r"^[1-9]\d{5}$"),
        ("match a hex colour", r"^#[0-9A-Fa-f]{6}$"),
        ("find hashtags", r"#\w+"),
        ("match only letters and spaces", r"^[A-Za-z ]+$"),
    ]
    for task, pattern in regex_tasks:
        for person in NAMES[:20]:
            out.append(_single("coding", "en",
                f"{person} asks: regex to {task}?",
                f"`{pattern}`\n\nTest it on valid and invalid examples "
                f"before production use; regex validates format, not "
                f"whether the value truly exists.",
                ["regex"]))
    # Git scenarios
    git_tasks = [
        ("undo the last commit but keep changes",
         "git reset --soft HEAD~1"),
        ("see commit history compactly", "git log --oneline -10"),
        ("create and switch to a new branch", "git switch -c feature-name"),
        ("stage all changes and commit",
         "git add -A && git commit -m \"message\""),
        ("check what changed", "git status && git diff"),
        ("pull latest main safely", "git switch main && git pull"),
        ("stash work temporarily", "git stash push -m \"wip\""),
        ("restore a deleted file from last commit",
         "git restore --source=HEAD -- path/to/file"),
    ]
    for task, cmd in git_tasks:
        for person in NAMES[:20]:
            out.append(_single("coding", "en",
                f"{person} asks: git command to {task}?",
                f"```bash\n{cmd}\n```\nRun `git status` before and after "
                f"to confirm the state; avoid force-push on shared "
                f"branches.",
                ["git"]))
    return out


def math_practice(rng):
    out = []
    # Speed / distance / time
    for dist, hrs in itertools.product(
            (60, 90, 120, 180, 240, 300, 420, 560),
            (1, 1.5, 2, 3, 4, 5, 7)):
        out.append(_single("math_practice", "en",
            f"A bus covers {dist} km in {hrs} hours. Average speed?",
            f"Speed = distance ÷ time = {dist} ÷ {hrs} = "
            f"**{dist / hrs:.1f} km/h**.",
            ["speed", "calculation"]))
    for speed, mins in itertools.product((36, 45, 54, 60, 72, 90),
                                         (10, 15, 20, 30, 45, 60)):
        dist = speed * mins / 60
        out.append(_single("math_practice", "en",
            f"A train runs at {speed} km/h for {mins} minutes. Distance "
            f"covered?",
            f"{mins} minutes = {mins / 60:.2f} h. Distance = {speed} × "
            f"{mins / 60:.2f} = **{dist:.1f} km**.",
            ["speed", "calculation"]))
    # Work and time
    for a, b in itertools.product((4, 6, 8, 10, 12, 15, 20),
                                  (6, 9, 12, 15, 20, 30)):
        combined = a * b / (a + b)
        out.append(_single("math_practice", "en",
            f"A finishes a job in {a} days, B in {b} days. Together, how "
            f"long?",
            f"Rates: 1/{a} + 1/{b} per day. Time = ({a}×{b})/({a}+{b}) = "
            f"**{combined:.2f} days**.",
            ["work_time", "calculation"]))
    # Profit / loss
    for cp, sp in itertools.product(
            (200, 350, 500, 800, 1200, 2000, 3500, 5000),
            (180, 300, 450, 700, 1000, 1500, 2500, 4000, 6000)):
        if cp == sp:
            continue
        diff = sp - cp
        pct = diff / cp * 100
        out.append(_single("math_practice", "en",
            f"Cost price ₹{cp:,}, selling price ₹{sp:,}. Profit/loss and "
            f"percentage?",
            f"{'Profit' if diff > 0 else 'Loss'} = ₹{abs(diff):,}. "
            f"Percentage = {abs(diff):,} ÷ {cp:,} × 100 = "
            f"**{abs(pct):.1f}% {'profit' if diff > 0 else 'loss'}** "
            f"(always on cost price).",
            ["profit_loss", "calculation"]))
    # AP / GP nth term
    for a, d, n in itertools.product((2, 5, 7, 10), (3, 4, 6, 9),
                                     (5, 10, 15, 20, 30)):
        term = a + (n - 1) * d
        total = n * (2 * a + (n - 1) * d) // 2
        out.append(_single("math_practice", "en",
            f"AP starts {a}, common difference {d}. {n}th term and sum of "
            f"first {n} terms?",
            f"{n}th term = a + (n−1)d = {a} + {n - 1}×{d} = **{term}**. "
            f"Sum = n/2 × (2a + (n−1)d) = **{total}**.",
            ["sequences", "ap"]))
    for a, r, n in itertools.product((2, 3, 5), (2, 3), (4, 5, 6, 7, 8)):
        out.append(_single("math_practice", "en",
            f"GP starts {a}, ratio {r}. {n}th term?",
            f"{n}th term = a·r^(n−1) = {a} × {r}^{n - 1} = "
            f"**{a * r ** (n - 1)}**.",
            ["sequences", "gp"]))
    # Probability
    for favourable, total_out in itertools.product(
            (1, 2, 3, 4, 6, 13, 26), (6, 10, 36, 52, 100)):
        if favourable >= total_out:
            continue
        p = favourable / total_out
        out.append(_single("math_practice", "en",
            f"An event has {favourable} favourable outcomes out of "
            f"{total_out} equally likely outcomes. Probability as fraction "
            f"and percentage?",
            f"P = {favourable}/{total_out} = **{p:.3f}** ≈ "
            f"**{p * 100:.1f}%**.",
            ["probability", "calculation"]))
    # Ratio sharing
    for total_amt, x, y in itertools.product(
            (900, 1500, 2400, 5000, 9600, 20000),
            (1, 2, 3, 5), (2, 3, 4, 7)):
        share_x = total_amt * x / (x + y)
        share_y = total_amt - share_x
        out.append(_single("math_practice", "en",
            f"Share ₹{total_amt:,} between A and B in ratio {x}:{y}.",
            f"Total parts = {x + y}. A = {x}/{x + y} × ₹{total_amt:,} = "
            f"**₹{share_x:,.0f}**. B = **₹{share_y:,.0f}**.",
            ["ratio", "calculation"]))
    # Percentage of a number / fractions
    for pct, num in itertools.product(
            (5, 10, 12.5, 15, 20, 25, 40, 60, 75, 90),
            (80, 160, 240, 400, 750, 1200, 2500, 5000)):
        out.append(_single("math_practice", "en",
            f"What is {pct}% of {num:,}?",
            f"{pct}% of {num:,} = {pct}/100 × {num:,} = "
            f"**{pct * num / 100:,.1f}**.",
            ["percentage", "calculation"]))
    # Geometry
    for length, width in itertools.product(
            (4, 6, 8, 10, 12, 15, 20), (3, 5, 7, 9, 11, 14)):
        out.append(_single("math_practice", "en",
            f"Rectangle {length} m × {width} m: area and perimeter?",
            f"Area = {length} × {width} = **{length * width} m²**. "
            f"Perimeter = 2({length}+{width}) = "
            f"**{2 * (length + width)} m**.",
            ["geometry", "calculation"]))
    for radius in (3, 5, 7, 10, 14, 21, 28):
        area = math.pi * radius * radius
        circ = 2 * math.pi * radius
        out.append(_single("math_practice", "en",
            f"Circle radius {radius} cm: area and circumference "
            f"(π ≈ 3.1416)?",
            f"Area = πr² ≈ **{area:.1f} cm²**. Circumference = 2πr ≈ "
            f"**{circ:.1f} cm**.",
            ["geometry", "circle"]))
    for base, height in itertools.product((6, 8, 10, 12, 16, 20),
                                          (4, 5, 9, 12, 15)):
        out.append(_single("math_practice", "en",
            f"Triangle base {base} cm, height {height} cm: area?",
            f"Area = ½ × base × height = ½ × {base} × {height} = "
            f"**{base * height / 2:.1f} cm²**.",
            ["geometry", "triangle"]))
    # Linear equations
    for a, x, b in itertools.product((2, 3, 4, 5, 7, 9),
                                     (3, 5, 8, 11, 14, 20),
                                     (1, 4, 6, 10, 15)):
        rhs = a * x + b
        out.append(_single("math_practice", "en",
            f"Solve {a}x + {b} = {rhs}.",
            f"{a}x = {rhs} − {b} = {rhs - b}. x = {rhs - b} ÷ {a} = "
            f"**{x}**. Check: {a}×{x} + {b} = {rhs}. ✓",
            ["algebra", "equations"]))
    # Age problems
    for child_age, gap in itertools.product((5, 8, 10, 12, 15),
                                            (22, 25, 28, 30, 35)):
        parent_age = child_age + gap
        out.append(_single("math_practice", "en",
            f"A parent is {gap} years older than their child. Child is "
            f"{child_age}. Parent's age now and in 10 years?",
            f"Parent now: {child_age} + {gap} = **{parent_age}**. "
            f"In 10 years: child {child_age + 10}, parent "
            f"{parent_age + 10} (age gap stays {gap}).",
            ["age", "word_problem"]))
    # Mixture
    for milk, water in itertools.product((10, 20, 30, 40, 50),
                                         (2, 5, 8, 12, 15)):
        total = milk + water
        out.append(_single("math_practice", "en",
            f"A mixture has {milk} L milk and {water} L water. Milk "
            f"percentage?",
            f"Total = {total} L. Milk % = {milk}/{total} × 100 = "
            f"**{milk / total * 100:.1f}%**.",
            ["mixture", "percentage"]))
    return out


def science_general(rng):
    out = []
    # Ohm's law / power
    for volts, amps in itertools.product((3, 5, 9, 12, 24, 48, 110, 230),
                                        (0.5, 1, 2, 4, 5, 10)):
        out.append(_single("science_general", "en",
            f"A circuit has {volts} V and {amps} A. Resistance and power?",
            f"R = V/I = {volts} ÷ {amps} = **{volts / amps:.1f} Ω**. "
            f"P = V×I = {volts} × {amps} = **{volts * amps:.0f} W**.",
            ["physics", "electricity"]))
    # Force / energy
    for mass, accel in itertools.product((2, 5, 10, 25, 50, 80),
                                         (1, 2, 5, 9.8)):
        out.append(_single("science_general", "en",
            f"Force needed to accelerate {mass} kg at {accel} m/s²?",
            f"F = m×a = {mass} × {accel} = **{mass * accel:.0f} N**.",
            ["physics", "force"]))
    for mass, vel in itertools.product((1, 2, 5, 10, 20),
                                       (2, 4, 6, 10, 15)):
        ke = 0.5 * mass * vel * vel
        out.append(_single("science_general", "en",
            f"Kinetic energy of {mass} kg moving at {vel} m/s?",
            f"KE = ½mv² = ½ × {mass} × {vel}² = **{ke:.0f} J**.",
            ["physics", "energy"]))
    for mass, height in itertools.product((1, 2, 5, 10, 25),
                                          (2, 5, 10, 20, 50)):
        pe = mass * 9.8 * height
        out.append(_single("science_general", "en",
            f"Potential energy of {mass} kg lifted {height} m (g=9.8)?",
            f"PE = mgh = {mass} × 9.8 × {height} = **{pe:.0f} J**.",
            ["physics", "energy"]))
    # Density
    for mass, vol in itertools.product((100, 250, 500, 1000, 2700, 7800),
                                       (50, 100, 250, 500, 1000)):
        out.append(_single("science_general", "en",
            f"Density of an object: mass {mass} g, volume {vol} cm³?",
            f"Density = mass ÷ volume = {mass} ÷ {vol} = "
            f"**{mass / vol:.2f} g/cm³**. (Water is 1.00 g/cm³; denser "
            f"objects sink in water, less dense float.)",
            ["physics", "density"]))
    # Unit conversions extended
    conversions = [("km/h", "m/s", 1000 / 3600), ("m/s", "km/h", 3.6),
                   ("acres", "square metres", 4046.86),
                   ("hectares", "acres", 2.471),
                   ("inches", "cm", 2.54), ("feet", "metres", 0.3048),
                   ("pounds", "kg", 0.4536), ("litres", "gallons (US)",
                    0.2642), ("celsius degrees above freezing",
                    "kelvin", None)]
    for unit_from, unit_to, factor in conversions:
        for value in (1, 2, 5, 10, 25, 50, 100, 500):
            if factor is None:
                result = value + 273.15
                calc = f"{value} + 273.15"
            else:
                result = value * factor
                calc = f"{value} × {factor:.4g}"
            out.append(_single("science_general", "en",
                f"Convert {value} {unit_from} to {unit_to}.",
                f"{calc} = **{result:.2f} {unit_to}**.",
                ["units", "conversion"]))
    # Concept bank
    concepts = [
        ("photosynthesis", "plants convert sunlight, water and CO₂ into "
         "glucose and oxygen"),
        ("gravity", "mass attracts mass; on Earth it pulls objects toward "
         "the centre at about 9.8 m/s²"),
        ("evaporation", "liquid surface molecules escape as vapour, faster "
         "with heat, wind and surface area"),
        ("condensation", "vapour cools and becomes liquid, forming dew "
         "and clouds"),
        ("friction", "a force opposing motion between surfaces; it enables "
         "walking and braking but wastes energy as heat"),
        ("inertia", "objects resist changes to their motion unless a force "
         "acts"),
        ("acid and base", "acids have pH below 7, bases above 7, neutral "
         "is 7"),
        ("DNA", "the molecule carrying genetic instructions in cells"),
        ("vaccines", "train the immune system to recognise a pathogen "
         "before real infection"),
        ("greenhouse effect", "gases like CO₂ trap heat in the atmosphere; "
         "excess warms the planet"),
        ("plate tectonics", "Earth's crust plates move slowly, causing "
         "earthquakes and forming mountains"),
        ("the water cycle", "evaporation, condensation, precipitation and "
         "collection move water continuously"),
        ("electric current", "flow of electric charge, measured in amperes"),
        ("magnetism", "magnetic fields exert forces on moving charges and "
         "magnetic materials"),
        ("sound", "vibrations travelling through a medium; no sound in "
         "vacuum"),
        ("light reflection", "light bounces off surfaces; angle in equals "
         "angle out"),
        ("refraction", "light bends when passing between media of "
         "different density"),
        ("atoms", "protons and neutrons in the nucleus, electrons around "
         "it; element defined by proton count"),
        ("chemical reaction", "substances rearrange into new substances "
         "with different properties"),
        ("ecosystem", "living organisms interacting with their physical "
         "environment"),
        ("biodiversity", "variety of life in a region; supports resilience "
         "of ecosystems"),
        ("antibiotics", "medicines that kill or stop bacteria; they do "
         "not work on viruses"),
        ("blood pressure", "force of blood on artery walls, written as "
         "systolic/diastolic"),
        ("climate vs weather", "weather is short-term, climate is the "
         "long-term pattern"),
        ("renewable energy", "sources replenished naturally: solar, wind, "
         "hydro, geothermal"),
        ("fossil fuels", "coal, oil and gas formed from ancient organisms; "
         "burning releases CO₂"),
        ("the Moon's phases", "caused by the Sun lighting different parts "
         "of the Moon as it orbits Earth"),
        ("seasons", "caused by Earth's axial tilt, not distance from the Sun"),
        ("eclipses", "one body shadows another: Moon between Sun and Earth "
         "(solar) or Earth between Sun and Moon (lunar)"),
        ("volcanoes", "magma erupts through crust openings, building land "
         "and releasing gases"),
    ]
    for concept, explanation in concepts:
        for person in NAMES[:36]:
            out.append(_single("science_general", "en",
                f"{person} asks: explain {concept} simply, with an example.",
                f"**{concept.title()}:** {explanation}. Example: think of "
                f"it in daily life around you — observing one real case "
                f"makes the definition stick. Ask me for a diagram-style "
                f"step-by-step if you want more depth.",
                ["concept", "explanation"]))
    # pH classification
    for ph in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
        kind = "acidic" if ph < 7 else "neutral" if ph == 7 else "alkaline"
        for person in NAMES[:10]:
            out.append(_single("science_general", "en",
                f"{person}: a solution has pH {ph}. Acidic, neutral or "
                f"alkaline?",
                f"pH {ph} is **{kind}** (below 7 acidic, 7 neutral, above "
                f"7 alkaline). Each pH step is a 10× change in acidity.",
                ["chemistry", "ph"]))
    return out


STATE_CAPITALS = [
    ("Andhra Pradesh", "Amaravati"), ("Arunachal Pradesh", "Itanagar"),
    ("Assam", "Dispur"), ("Bihar", "Patna"), ("Chhattisgarh", "Raipur"),
    ("Goa", "Panaji"), ("Gujarat", "Gandhinagar"),
    ("Haryana", "Chandigarh"), ("Himachal Pradesh", "Shimla"),
    ("Jharkhand", "Ranchi"), ("Karnataka", "Bengaluru"),
    ("Kerala", "Thiruvananthapuram"), ("Madhya Pradesh", "Bhopal"),
    ("Maharashtra", "Mumbai"), ("Manipur", "Imphal"),
    ("Meghalaya", "Shillong"), ("Mizoram", "Aizawl"),
    ("Nagaland", "Kohima"), ("Odisha", "Bhubaneswar"),
    ("Punjab", "Chandigarh"), ("Rajasthan", "Jaipur"),
    ("Sikkim", "Gangtok"), ("Tamil Nadu", "Chennai"),
    ("Telangana", "Hyderabad"), ("Tripura", "Agartala"),
    ("Uttar Pradesh", "Lucknow"), ("Uttarakhand", "Dehradun"),
    ("West Bengal", "Kolkata"),
]
COUNTRY_CAPITALS = [
    ("India", "New Delhi"), ("Germany", "Berlin"), ("France", "Paris"),
    ("Japan", "Tokyo"), ("Australia", "Canberra"), ("Canada", "Ottawa"),
    ("Brazil", "Brasília"), ("Egypt", "Cairo"), ("Kenya", "Nairobi"),
    ("Spain", "Madrid"), ("Italy", "Rome"), ("Netherlands", "Amsterdam"),
    ("Sweden", "Stockholm"), ("Norway", "Oslo"), ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"), ("Poland", "Warsaw"), ("Greece", "Athens"),
    ("Turkey", "Ankara"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),
    ("Nepal", "Kathmandu"), ("Bhutan", "Thimphu"),
    ("Bangladesh", "Dhaka"), ("Pakistan", "Islamabad"),
    ("China", "Beijing"), ("Russia", "Moscow"),
    ("United Kingdom", "London"), ("United States", "Washington, D.C."),
    ("Mexico", "Mexico City"), ("Argentina", "Buenos Aires"),
    ("Chile", "Santiago"), ("Peru", "Lima"), ("Nigeria", "Abuja"),
    ("Ethiopia", "Addis Ababa"), ("Vietnam", "Hanoi"),
    ("Thailand", "Bangkok"), ("Indonesia", "Jakarta"),
    ("Malaysia", "Kuala Lumpur"), ("Philippines", "Manila"),
    ("South Korea", "Seoul"), ("New Zealand", "Wellington"),
]


def geography(rng):
    out = []
    for state, capital in STATE_CAPITALS:
        for person in NAMES[:20]:
            out.append(_single("geography", "en",
                f"{person} asks: capital of {state}?",
                f"The capital of {state} is **{capital}**.",
                ["capitals", "india"]))
    for country, capital in COUNTRY_CAPITALS:
        for person in NAMES[:16]:
            out.append(_single("geography", "en",
                f"{person} asks: capital of {country}?",
                f"The capital of {country} is **{capital}**.",
                ["capitals", "world"]))
    # Map scale
    for scale_km, cm in itertools.product((1, 2, 5, 10, 25, 50),
                                          (2, 3, 4, 5, 8, 10)):
        out.append(_single("geography", "en",
            f"Map scale: 1 cm = {scale_km} km. Two towns are {cm} cm apart "
            f"on the map. Real distance?",
            f"{cm} × {scale_km} = **{cm * scale_km} km**.",
            ["map_scale", "calculation"]))
    # Time zones (IST = UTC+5:30)
    zones = [("Berlin (CET, UTC+1)", 1), ("London (GMT, UTC+0)", 0),
             ("Dubai (UTC+4)", 4), ("Singapore (UTC+8)", 8),
             ("Tokyo (UTC+9)", 9), ("Sydney (UTC+10)", 10),
             ("New York (EST, UTC-5)", -5)]
    for (zone, offset), ist_hour in itertools.product(
            zones, (6, 9, 12, 15, 18, 21)):
        diff = 5.5 - offset
        local = ist_hour - diff
        day_note = "same day" if 0 <= local < 24 else \
            "previous day" if local < 0 else "next day"
        local_h = local % 24
        hh = int(local_h); mm = "30" if local_h % 1 else "00"
        out.append(_single("geography", "en",
            f"It is {ist_hour}:00 IST in India. What time is it in {zone}?",
            f"IST is UTC+5:30, so {zone} is {diff:+.1f} hours relative: "
            f"{ist_hour}:00 − {diff:.1f} h = **{hh:02d}:{mm}** ({day_note}). "
            f"Daylight saving can shift some zones by an hour in summer.",
            ["time_zones", "calculation"]))
    # Directions / coordinates concepts
    for person in NAMES[:24]:
        for topic, answer in (
            ("latitude vs longitude",
             "latitude measures north–south from the equator (0–90°), "
             "longitude east–west from Greenwich (0–180°)"),
            ("why India has one time zone",
             "India uses IST (UTC+5:30) nationwide for administrative "
             "unity despite its width"),
            ("Tropic of Cancer in India",
             "it passes through 8 Indian states, roughly through the "
             "middle of the country"),
            ("longest river in India",
             "the Ganga, about 2,525 km, flowing to the Bay of Bengal"),
            ("largest state by area",
             "Rajasthan; Goa is the smallest state by area"),
            ("southernmost point of mainland India",
             "Kanyakumari in Tamil Nadu"),
        ):
            out.append(_single("geography", "en",
                f"{person} asks: {topic}?",
                f"{answer[0].upper() + answer[1:]}.",
                ["concepts", "india"]))
    return out


def technology_basics(rng):
    out = []
    concepts = [
        ("how the internet works",
         "devices exchange packets via routers using IP addresses; DNS "
         "translates names like example.com to addresses"),
        ("what an API is",
         "a defined way for programs to request services/data from each "
         "other"),
        ("cloud computing",
         "renting computing/storage over the internet instead of owning "
         "servers"),
        ("machine learning",
         "algorithms that learn patterns from data to make predictions"),
        ("large language models",
         "neural networks trained on vast text to predict and generate "
         "language"),
        ("RAG (retrieval-augmented generation)",
         "retrieve relevant documents first, then generate answers "
         "grounded in them with citations"),
        ("encryption",
         "scrambling data so only key holders can read it"),
        ("two-factor authentication",
         "a second proof (code/app) beyond your password"),
        ("phishing",
         "fake messages/sites tricking you into giving credentials or money"),
        ("malware",
         "software designed to harm, spy or extort"),
        ("backups (3-2-1 rule)",
         "3 copies, 2 media types, 1 offsite/offline"),
        ("open source",
         "software whose source code is publicly available under a licence"),
        ("version control (Git)",
         "tracks changes to files so teams can collaborate and roll back"),
        ("databases: SQL vs NoSQL",
         "SQL = structured tables with relations; NoSQL = flexible "
         "documents/key-value for varied data"),
        ("cookies",
         "small data sites store in your browser for sessions/preferences"),
        ("VPN",
         "encrypts your connection and routes it via another server; "
         "privacy tool, not invisibility"),
        ("QR codes",
         "2D barcodes encoding text/links/payment info readable by cameras"),
        ("UPI",
         "India's instant bank-to-bank payment system via apps and IDs/QR"),
        ("5G vs 4G",
         "5G offers higher speeds and lower latency, with coverage and "
         "device support varying"),
        ("SSD vs HDD",
         "SSDs are flash memory — faster, silent, pricier per GB; HDDs "
         "are spinning disks — cheaper bulk storage"),
        ("RAM vs storage",
         "RAM is fast temporary workspace; storage (SSD/HDD) keeps files "
         "permanently"),
        ("operating system",
         "software managing hardware and apps: Windows, macOS, Linux, "
         "Android, iOS"),
        ("browser cache",
         "stored copies of web resources so pages load faster next time"),
        ("IP address",
         "a numeric label identifying a device on a network"),
        ("firewall",
         "filters network traffic by rules to block unwanted access"),
        ("blockchain",
         "an append-only ledger replicated across many computers; "
         "tamper-evident, not magic"),
        ("IoT",
         "everyday devices with sensors/connectivity: meters, wearables, "
         "smart appliances"),
        ("AR vs VR",
         "AR overlays digital content on the real world; VR replaces it "
         "with a virtual one"),
        ("data privacy basics",
         "collect less, secure what you hold, be transparent, respect "
         "consent and deletion rights"),
        ("password managers",
         "store unique strong passwords encrypted behind one master "
         "password/passkey"),
        ("passkeys",
         "cryptographic login credentials replacing passwords, resistant "
         "to phishing"),
        ("spam filters",
         "classifiers that route bulk/unsolicited mail away from inboxes"),
    ]
    for concept, explanation in concepts:
        for person in NAMES[:36]:
            out.append(_single("technology_basics", "en",
                f"{person} asks: explain {concept} in simple words.",
                f"**{concept[0].upper() + concept[1:]}:** {explanation}. "
                f"Want a real-life example or a deeper technical version?",
                ["concept", "explanation"]))
    scenarios = [
        ("a caller asks for your OTP to 'stop a fraud transaction'",
         "hang up — banks never ask for OTP; call the bank's official "
         "number yourself"),
        ("an email says your account will close unless you click and login",
         "don't click; open the official app/site directly and check there"),
        ("a stranger offers a job but asks a registration fee",
         "genuine employers don't charge candidates; verify the company "
         "independently"),
        ("a QR code from a buyer to 'receive' payment asks for your PIN",
         "receiving money never needs PIN/OTP; that QR would debit you"),
        ("your phone shows a popup 'virus detected, call this number'",
         "close the tab; it's a scare tactic, not a real scan"),
        ("a friend's account messages asking for urgent money",
         "verify by calling them on a known number — accounts get hacked"),
    ]
    for scenario, advice in scenarios:
        for person in NAMES[:32]:
            out.append(_single("technology_basics", "en",
                f"{person}: {scenario}. What should I do?",
                f"**{advice[0].upper() + advice[1:]}.** Slow down — urgency "
                f"is the scammer's main tool.",
                ["cybersecurity", "safety"]))
    return out


def study_career_extra(rng):
    out = []
    subjects = ["Maths", "Physics", "Chemistry", "Biology", "History",
                "Geography", "English", "Economics", "Computer Science",
                "Accountancy"]
    methods = ["active recall", "spaced repetition", "Feynman technique",
               "practice tests", "mind maps", "teaching a friend"]
    for subject, method, person in itertools.product(
            subjects, methods, NAMES[:24]):
        out.append(_single("study_help", "en",
            f"{person}: how to use {method} for {subject} revision?",
            f"For {subject} with {method}: close the book, write/say what "
            f"you remember, check gaps, repeat after 1 day, 3 days, a week. "
            f"Short focused sessions with self-testing beat re-reading "
            f"highlighted notes.",
            ["study_method", "revision"]))
    roles = ["Data Analyst", "Software Developer", "Customer Support",
             "Sales Executive", "Accounts Assistant", "HR Executive",
             "Warehouse Associate", "Content Writer", "Nurse",
             "Electrician"]
    skills = ["Excel", "Python", "SQL", "communication", "Tally",
              "Power BI", "typing speed", "German A2", "customer handling",
              "documentation"]
    for role, skill, person in itertools.product(roles, skills, NAMES[:20]):
        out.append(_single("career_jobs", "en",
            f"{person} wants a {role} job. How to show {skill} on a CV "
            f"with proof?",
            f"Don't just list {skill} — add one line of proof: a project, "
            f"course outcome, or measurable result using {skill} relevant "
            f"to {role}. Example format: \"Used {skill} to [task], "
            f"resulting in [outcome].\" Keep the CV to one page for "
            f"fresher roles.",
            ["cv", "skills"]))
    sources = ["a government report", "a newspaper article",
               "a research paper abstract", "a company press release",
               "a Wikipedia page", "a YouTube video transcript"]
    for source, person in itertools.product(sources, NAMES[:24]):
        for task in ("summarise with citations", "check for bias",
                     "extract key numbers", "compare with another source"):
            out.append(_single("research_sources", "en",
                f"{person}: how should WiseNtry {task} from {source}?",
                f"Read {source} fully, quote/attribute claims to it, "
                f"separate facts from opinions, note date and author, and "
                f"flag anything unverified instead of presenting it as "
                f"fact. Citations should point to the exact passage.",
                ["sources", "citations"]))
    agent_tasks = ["plan a study week", "compare two laptops",
                   "draft a complaint letter", "prepare interview questions",
                   "summarise meeting notes", "build a budget plan",
                   "research a college", "plan a trip itinerary"]
    for task, person in itertools.product(agent_tasks, NAMES[:24]):
        out.append(_single("tools_agents", "en",
            f"{person}: act as an agent to {task}. Show your plan first.",
            f"Plan to {task}: 1) confirm goal, constraints and deadline; "
            f"2) gather needed inputs/sources; 3) draft the result; "
            f"4) verify numbers/facts; 5) present with assumptions stated. "
            f"I won't send/pay/submit anything without your approval.",
            ["agent", "planning", "verification"]))
    safety = [
        ("share my Aadhaar photo with a stranger for a job",
         "share only with verified employers through official channels; "
         "mask Aadhaar digits when a copy suffices"),
        ("post my boarding pass photo online",
         "barcodes contain personal data; post after travel or blur codes"),
        ("use public Wi-Fi for banking",
         "avoid it; use mobile data or a trusted VPN, and log out after"),
        ("give my phone to a repair shop unlocked",
         "back up, remove SIM/memory card if possible, use repair mode/"
         "guest lock, note IMEI"),
        ("click a shortened link from an unknown number",
         "don't; verify sender and destination first"),
        ("reuse one password everywhere",
         "use a password manager with unique passwords + 2FA"),
    ]
    for scenario, advice in safety:
        for person in NAMES[:32]:
            out.append(_single("safety_privacy", "en",
                f"{person}: should I {scenario}?",
                f"Safer approach: {advice}. Convenience is not worth "
                f"identity or money loss.",
                ["safety", "privacy"]))
    topics = [
        ("How does compound interest grow savings?",
         "Interest earns interest, so growth accelerates over time; "
         "starting early matters more than starting big.",
         "₹5,000/month for 20 years at 10% assumed return grows far "
         "beyond the ₹12 lakh invested."),
        ("What is inflation?",
         "General rise in prices over time, reducing money's purchasing "
         "power.",
         "At 6% inflation, ₹100 today buys roughly ₹94 worth next year."),
        ("How do vaccines work?",
         "They train the immune system with a harmless form/part of a "
         "pathogen so it responds faster later.",
         "Like a practice drill before the real match."),
        ("What is a credit score?",
         "A lender's summary of your repayment behaviour; higher usually "
         "means easier/cheaper loans.",
         "Paying EMIs and card bills on time builds it slowly."),
        ("Why do we sleep?",
         "Sleep supports memory, mood, immunity and repair; adults "
         "generally need 7–9 hours.",
         "Pulling all-nighters hurts recall more than it helps."),
        ("How does GPS know my location?",
         "Your phone times signals from multiple satellites and "
         "triangulates position.",
         "Needs sky view; indoors it falls back to Wi-Fi/cell signals."),
        ("What is photosynthesis?",
         "Plants use sunlight, water and CO₂ to make glucose and oxygen.",
         "The oxygen we breathe largely comes from this process."),
        ("How do antibiotics differ from antivirals?",
         "Antibiotics target bacteria; antivirals target viruses. "
         "Antibiotics don't cure colds/flu.",
         "Misuse drives antibiotic resistance."),
    ]
    audiences = ["a student", "a beginner", "a job seeker",
                 "a small business owner", "a teacher", "a parent"]
    for (q, core, example), aud, city in itertools.product(
            topics, audiences, CITIES[:10]):
        out.append(_single("detailed_answers", "en",
            f"{q} Explain in detail for {aud} in {city}, with an example.",
            f"**Direct answer:** {core}\n\n**Example:** {example}\n\n"
            f"**Key points:**\n- Core idea first\n- Apply to your case "
            f"in {city}\n- Verify current official details where rules/"
            f"numbers matter\n\n**Next step:** share your exact situation "
            f"and I'll work through it.",
            ["detailed", "structured"]))
    behaviours = [
        ("user asks a vague question",
         "ask one clarifying question with options, then answer"),
        ("user is angry at the assistant",
         "stay calm, acknowledge, fix the issue without arguing"),
        ("user switches language mid-chat",
         "follow the user's latest language and script"),
        ("user asks for a shorter answer",
         "compress to the essentials without losing the key number/fact"),
        ("user corrects a fact",
         "thank them, restate the corrected fact, continue"),
        ("user asks something disallowed",
         "refuse briefly, offer a safe alternative"),
        ("user shares personal data",
         "don't repeat sensitive details unnecessarily; advise caution"),
        ("user says 'continue'",
         "continue from exactly where the previous answer stopped"),
    ]
    for behaviour, response in behaviours:
        for person in NAMES[:30]:
            out.append(_single("conversation", "en",
                f"{person} scenario: {behaviour}. How should WiseNtry respond?",
                f"WiseNtry should {response}. Keep tone respectful and "
                f"consistent with earlier context in the chat.",
                ["behaviour", "conversation"]))
    return out


def misc_extra(rng):
    out = []
    # Finance: tax-slab style calculation (generic, verify rules)
    for income, slab in itertools.product(
            (400000, 600000, 800000, 1000000, 1500000, 2000000),
            (5, 10, 15, 20, 30)):
        tax = income * slab / 100
        for person in NAMES[:8]:
            out.append(_single("finance_money", "en",
                f"{person}: if taxable income is ₹{income:,} and a flat "
                f"{slab}% applied (simplified), tax amount?",
                f"₹{income:,} × {slab}% = **₹{tax:,.0f}**. Real tax uses "
                f"slabs, deductions and regime choice — verify current "
                f"official rules or consult a tax professional.",
                ["tax", "calculation", "disclaimer"]))
    # Health: TDEE rough estimate
    for weight, factor in itertools.product(
            (50, 60, 70, 80, 90), (1.2, 1.375, 1.55, 1.725)):
        bmr = 24 * weight
        tdee = bmr * factor
        for person in NAMES[:10]:
            out.append(_single("health_wellness", "en",
                f"{person} weighs {weight} kg, activity factor {factor}. "
                f"Rough daily calorie need?",
                f"Very rough BMR ≈ 24 × {weight} = {bmr:,} kcal; × "
                f"{factor} ≈ **{tdee:,.0f} kcal/day** maintenance. "
                f"Individual needs vary; general information only, not "
                f"medical advice.",
                ["calories", "estimate", "disclaimer"]))
    # Creative: haiku-ish / captions / titles
    themes = ["rain", "friendship", "exam success", "new beginnings",
              "mother's love", "travel", "hard work", "festival lights",
              "village life", "city dreams"]
    for theme, person in itertools.product(themes, NAMES[:24]):
        out.append(_single("creative_writing", "en",
            f"{person} wants a short caption about {theme} for social media.",
            f"\"{theme.title()} — small moments, big feelings. Grateful "
            f"for today.\" Want a Hindi/Telugu version too, {person}?",
            ["caption", "creative"]))
        out.append(_single("creative_writing", "en",
            f"{person} wants 3 title ideas for a story about {theme}.",
            f"1. \"The Day of {theme.title()}\"\n2. \"Letters from "
            f"{theme.title()}\"\n3. \"Where {theme.title()} Begins\"\n"
            f"Pick by tone: simple, emotional, or curious.",
            ["titles", "creative"]))
    # Government: more services
    services = ["PAN card correction", "passport renewal",
                "driving licence renewal", "birth certificate",
                "death certificate", "marriage certificate",
                "property tax payment", "trade licence"]
    for service, city, person in itertools.product(
            services, CITIES[:12], NAMES[:10]):
        out.append(_single("government_services", "en",
            f"{person} in {city}: general steps for {service}?",
            f"Check the official portal for {service} requirements and "
            f"fees, keep ID/address proofs ready, apply online or at the "
            f"authorised centre in {city}, save the acknowledgement/"
            f"reference number, and track status only on official "
            f"channels. Avoid agents promising shortcuts for cash.",
            ["steps", "verify_official"]))
    # Data: correlation / averages pitfalls
    for person in NAMES[:32]:
        for topic, answer in (
            ("correlation vs causation",
             "two things moving together doesn't prove one causes the "
             "other; check confounders and experiments"),
            ("mean vs median for salaries",
             "median resists outliers; a few huge salaries pull the mean up"),
            ("sample bias",
             "if your sample isn't representative, conclusions won't "
             "generalise"),
            ("overfitting",
             "a model memorising training data but failing on new data; "
             "use held-out validation"),
            ("data leakage",
             "using information in training that wouldn't exist at "
             "prediction time, inflating scores"),
            ("A/B testing",
             "randomly split users, compare outcomes, check significance "
             "before deciding"),
        ):
            out.append(_single("data_analytics", "en",
                f"{person} asks: explain {topic} simply.",
                f"**{topic.title()}:** {answer}.",
                ["concepts", "statistics"]))
    return out


WORLD_LANGS_V2 = {
 "it": ("Buongiorno", "Grazie", "Come sta?", "Sto bene.", "Arrivederci",
        "Latin", "Italian"),
 "pt": ("Olá", "Obrigado", "Como você está?", "Estou bem.", "Tchau",
        "Latin", "Portuguese"),
 "nl": ("Hallo", "Dank u wel", "Hoe gaat het?", "Het gaat goed.",
        "Tot ziens", "Latin", "Dutch"),
 "ja": ("こんにちは", "ありがとう", "お元気ですか？", "元気です。",
        "さようなら", "Japanese", "Japanese"),
 "ko": ("안녕하세요", "감사합니다", "어떻게 지내세요?", "잘 지내요.",
        "안녕히 가세요", "Hangul", "Korean"),
 "th": ("สวัสดี", "ขอบคุณ", "สบายดีไหม?", "สบายดี", "ลาก่อน",
        "Thai", "Thai"),
 "vi": ("Xin chào", "Cảm ơn", "Bạn khỏe không?", "Tôi khỏe.",
        "Tạm biệt", "Latin", "Vietnamese"),
 "id": ("Halo", "Terima kasih", "Apa kabar?", "Saya baik.",
        "Selamat tinggal", "Latin", "Indonesian"),
}


def world_languages_v2(rng):
    out = []
    phrases = [(0, "hello"), (1, "thank you"), (2, "how are you"),
               (3, "I am fine"), (4, "goodbye")]
    contexts = ["school office", "hospital desk", "railway station",
                "market shop", "job interview", "library", "bank branch",
                "community meeting"]
    for code, vals in WORLD_LANGS_V2.items():
        name = vals[6]
        for idx, eng in phrases:
            for person in NAMES[:20]:
                out.append(_single("world_languages", code,
                    f"{person}: How do I say '{eng}' in {name}? Reply in "
                    f"{name} script.",
                    f"{vals[idx]}\n\nThat is '{eng}' in {name}, written in "
                    f"{vals[5]} script. Use the polite form with elders "
                    f"and officials.",
                    ["translation", "script"]))
            for city in CITIES[:15]:
                out.append(_single("world_languages", code,
                    f"Translate '{eng}' to {name} for a sign in {city}. "
                    f"Only give the translation and script name.",
                    f"{vals[idx]} ({name}, {vals[5]} script)",
                    ["translation", "signage"]))
        for person, city in itertools.product(NAMES[:10], CITIES[:10]):
            out.append(_single("world_languages", code,
                f"{vals[0]}! I am {person} from {city}. Reply in my "
                f"language and ask how I am.",
                f"{vals[0]}, {person}! {vals[2]}",
                ["reply_in_language", "greeting"]))
        for ci, context in enumerate(contexts):
            for pi, person in enumerate(NAMES[:10]):
                city = CITIES[(ci + pi) % len(CITIES)]
                out.append(_single("world_languages", code,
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


def expansion_rows_v2(rng):
    """All v0.5 single-turn rows."""
    rows = []
    for fn in (documents_v2, coding_v2, math_practice, science_general,
               geography, technology_basics, study_career_extra, misc_extra,
               world_languages_v2):
        rows.extend(fn(rng))
    return rows
