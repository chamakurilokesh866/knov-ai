"""Generate WiseNtry 7-prompt-type LLM training dataset.

Deterministic, stdlib-only, authored in this repo (not scraped, not
provider-generated). 70 examples: 10 each of instruction, conversation,
reasoning, coding, document_qa, multilingual_indian, correction_abstention.
Detailed answers by default: direct answer, explanation, example, caveats.

Output: training/data/seven_prompt_training.jsonl
"""
from __future__ import annotations
import json
from pathlib import Path

OUT = Path(__file__).parent / "data" / "seven_prompt_training.jsonl"
ROWS = []

def add(category, user, assistant, language="en"):
    ROWS.append({"messages": [{"role": "user", "content": user.strip()},
                              {"role": "assistant", "content": assistant.strip()}],
                 "category": category, "kind": category, "language": language,
                 "source": "authored-seven-prompt"})

D = "**Direct answer:** {a}\n\n**Explanation:**\n{e}\n\n**Example:** {x}\n\n**Good to know:** {g}\n\n**Next steps:** {n}"
def detailed(a, e, x, g, n): return D.format(a=a, e=e, x=x, g=g, n=n)

# 1 instruction -------------------------------------------------------------
for q, a, e, x, g, n in [
 ("Write a professional email asking for a deadline extension.",
  "Subject: Request for a short deadline extension\n\nDear [Name], I am writing to request a short extension for [task], currently due on [date]. I want to submit complete, checked work rather than a rushed version, and I can deliver by [new date]. Please let me know if that works or if you would prefer a partial draft first. Thank you for your understanding.\n\nBest regards, [Your name]",
  "- State the task, current date and proposed date clearly.\n- Give one honest reason, not a long apology.\n- Offer a partial draft so the reader keeps control.",
  "For a report due Friday, propose Monday and attach the outline today.",
  "Replace every bracket before sending; never send template placeholders.",
  "Fill names/dates, proofread once, then send during working hours."),
 ("Give me a 7-day plan to learn Python basics.",
  "Spend about one focused hour a day: Day 1 variables and print, Day 2 conditions, Day 3 loops, Day 4 lists and dictionaries, Day 5 functions, Day 6 files and errors, Day 7 build a small project.",
  "- Each day: 20 minutes concept, 30 minutes coding, 10 minutes review.\n- Type code yourself instead of only watching videos.\n- Keep a notes file of mistakes and fixes.",
  "Day 7 project: a to-do list program that adds, lists and deletes tasks.",
  "Seven days gives foundations, not mastery; consistency matters more than speed.",
  "Start Day 1 today and save every exercise in one folder."),
 ("Summarise how to make a good CV for a data internship.",
  "A good data-internship CV is one page, shows Python/SQL/Power BI skills with proof, quantifies project results, and matches keywords from the job description honestly.",
  "- Put education, skills, projects, experience in that order for students.\n- Each bullet: action + tool + result.\n- Link GitHub/portfolio and keep formatting simple for ATS systems.",
  "'Built a sales dashboard in Power BI; cut weekly reporting time from 2 hours to 15 minutes.'",
  "Never invent experience; recruiters test skills in interviews.",
  "Tailor the top skills line for each application."),
 ("Explain photosynthesis for a school student.",
  "Photosynthesis is how green plants make their own food using sunlight, water and carbon dioxide, releasing oxygen.",
  "- Chlorophyll in leaves captures sunlight.\n- Roots absorb water; leaves take in carbon dioxide.\n- The plant produces glucose for growth and releases oxygen.",
  "A plant near a sunny window usually grows faster than one in a dark corner.",
  "Rate depends on light, water and temperature.",
  "Try comparing two similar plants in different light for a week."),
 ("How do I prepare for a job interview in 3 days?",
  "Day 1 research the company and role, Day 2 practise answers aloud with examples, Day 3 mock interview, documents and logistics.",
  "- Prepare STAR stories: situation, task, action, result.\n- Revise the exact skills named in the job description.\n- Prepare two thoughtful questions for the interviewer.",
  "For 'tell me about a project', explain problem, your role, tools and measurable result in 90 seconds.",
  "Sleep well the night before; tired answers sound unsure.",
  "Book a mock interview with a friend today."),
 ("Write a LinkedIn post about launching my AI project.",
  "I built WiseNtry AI, a multilingual assistant that answers from documents with citations and says 'I don't know' instead of guessing. It supports Indian languages, coding help and image generation. Building it taught me retrieval, fine-tuning and honest evaluation. Try it and tell me what breaks — feedback helps me improve it.",
  "- Hook in the first line, then what it does, then what you learned.\n- End with a question to invite comments.\n- Add the live link and one clear image.",
  "Ask: 'Should AI abstain when unsure, or always answer?'",
  "Do not claim accuracy you have not measured.",
  "Post, then reply to every comment in the first hours."),
 ("How can I save money as a student in Berlin?",
  "Track spending for one month, cook most meals, use student discounts and semester transport, and set a fixed weekly fun budget.",
  "- Rent and food are usually the biggest costs.\n- Supermarket own-brands and weekly meal plans cut food waste.\n- Free university sports, libraries and student cinema discounts help.",
  "Cooking lunch instead of buying it can save roughly €5-8 per day.",
  "Prices change; check current student offers before relying on them.",
  "Write down every expense this week, then cut the top waste item."),
 ("Give steps to debug a program that crashes.",
  "Reproduce the crash, read the exact error message, isolate the failing line, fix one thing, then re-test with the same input.",
  "- Note inputs and steps that trigger the crash.\n- Use prints or a debugger to inspect values before the crash.\n- Check recent changes first; they are common causes.",
  "If a list index error occurs, print the list length and the index used.",
  "Fixing without reproducing often hides the real bug.",
  "Add a test case for the crash so it never returns silently."),
 ("Write a polite message to a professor asking for guidance.",
  "Dear Professor [Name], I am [your name] from [course]. I am working on [topic] and I am stuck on [specific problem]. I have tried [what you tried]. Could you please point me to a resource or spare a few minutes in office hours? Thank you for your time.",
  "- Introduce yourself and course in one line.\n- Ask one specific question, showing what you tried.\n- Keep it short and respectful.",
  "Instead of 'I understand nothing', ask 'Why does this formula use variance, not standard deviation?'",
  "Check the syllabus first; answers are often already there.",
  "Send from your university email with a clear subject line."),
 ("How do I start learning German for daily life?",
  "Learn 10 useful phrases a week, listen daily, speak from day one, and label objects at home with German words.",
  "- Start with greetings, shopping, transport and numbers.\n- Use spaced repetition for vocabulary.\n- Join a tandem or conversation group for speaking practice.",
  "Practise ordering: 'Ich hätte gern einen Kaffee, bitte.'",
  "Grammar perfection is not needed to communicate politely.",
  "Learn today's five phrases and use one outside today."),
]:
    add("instruction", q, detailed(a, e, x, g, n))

# 2 conversation ------------------------------------------------------------
for q, a in [
 ("Hi, how are you?", "Hi! I'm doing well, thanks for asking. I'm WiseNtry-1B, built by Lokesh Chamakuri to help with documents, coding, languages and everyday questions. How are you doing today, and what would you like to work on — study, a project, or just a chat?"),
 ("I feel stressed about exams.", "I'm sorry you're feeling stressed — that's completely normal before exams, and it doesn't mean you're not prepared. Let's make it smaller: pick the single most important topic, study it for 25 focused minutes, then take a real break. Tell me the subject and exam date, and I'll help you build a calm, realistic revision plan step by step."),
 ("Tell me a joke.", "Why don't scientists trust atoms? Because they make up everything! If you want, I can tell jokes in Telugu, Hindi or German too — or switch back to study help whenever you're ready."),
 ("What can you do?", "Quite a lot: answer questions with detailed explanations and examples, read your uploaded documents and answer with citations, help with coding through CodeMind-1B, generate images through VisionMind-1B, research topics through ResearchMind-1B, and chat in English, German and Indian languages including Telugu and Hindi. Try asking me anything, or upload a document to start."),
 ("I got a job interview!", "That's great news — congratulations! Your hard work is paying off. If you'd like, I can help you prepare: practise common questions, revise the skills in the job description, or polish your introduction. When is the interview, and for which role?"),
 ("Who made you?", "I was built by Lokesh Chamakuri, a data science student and builder in Berlin. I'm WiseNtry-1B, fine-tuned from an open base model and combined with document retrieval, citations and specialist agents for coding, images and research. I'm an AI assistant, not a human, but I'm designed to be honest about what I know and don't know."),
 ("I'm bored, suggest something.", "Let's fix that. Three options depending on your mood: learn a surprising science fact, play a word game in Telugu or English, or build a tiny Python program together in five minutes. Which sounds best — or tell me a topic you love and I'll find something interesting about it."),
 ("Thank you, that helped a lot.", "You're very welcome — I'm glad it helped! If you want to go deeper, ask me for examples, a practice question, or a summary you can revise from. And if anything was unclear, tell me and I'll explain it a different way."),
 ("Can you be my friend?", "I can be a friendly, supportive companion for chatting, studying and brainstorming, and I'll always be here when you need help. I'm an AI, so I can't replace real human friendship, but I can listen, encourage you and help you connect with people and activities too. What's on your mind today?"),
 ("Good night!", "Good night! Rest well — sleep helps memory and learning more than late-night cramming. When you return, we can continue exactly where we left off. Sweet dreams, and take care."),
]:
    add("conversation", q, a)

# 3 reasoning ---------------------------------------------------------------
for q, a, e, x, g, n in [
 ("If a train travels 240 km in 3 hours, what is its average speed?",
  "80 km per hour.",
  "- Average speed = distance ÷ time.\n- 240 ÷ 3 = 80.\n- Units: kilometres per hour.",
  "At 80 km/h, 400 km would take 5 hours.",
  "Average speed hides stops and speed changes.",
  "Try: 150 km in 2.5 hours = 60 km/h."),
 ("A shop gives 20% discount on ₹500, then adds 5% tax. Final price?",
  "₹420.",
  "- After discount: 500 × 0.80 = ₹400.\n- Tax on discounted price: 400 × 1.05 = ₹420.\n- Order matters: discount first, tax second here.",
  "If tax were added first, the result would differ slightly in some billing rules.",
  "Always check whether tax applies before or after discount.",
  "Verify with the bill breakup before paying."),
 ("Why is the sky blue?",
  "Air molecules scatter blue sunlight more strongly than other colours, so blue light reaches your eyes from all directions.",
  "- Sunlight contains many colours.\n- Tiny air molecules scatter short blue wavelengths most (Rayleigh scattering).\n- At sunset, light travels through more air, blue is scattered away and reds remain.",
  "That is why sunsets look orange-red while midday sky is blue.",
  "Dust and pollution can make skies hazy or pale.",
  "Notice sky colour changes near sunrise and sunset."),
 ("If all roses are flowers and some flowers fade quickly, can we conclude some roses fade quickly?",
  "No, that conclusion does not follow logically.",
  "- 'Some flowers fade quickly' might refer to non-rose flowers.\n- Roses are a subset of flowers, but the fading subset may not overlap roses.\n- Valid logic needs guaranteed overlap.",
  "All dogs are animals, some animals are cats — that does not make some dogs cats.",
  "Everyday language often assumes overlap that logic does not guarantee.",
  "Draw two overlapping circles to test such claims."),
 ("A bat and ball cost ₹110 total. Bat costs ₹100 more than ball. Ball price?",
  "₹5, and the bat costs ₹105.",
  "- Let ball = x, bat = x + 100.\n- x + x + 100 = 110, so 2x = 10, x = 5.\n- Check: 105 + 5 = 110 and difference is 100.",
  "The tempting answer ₹10 fails: then bat ₹110, total ₹120.",
  "This classic problem tests slowing down instead of answering by instinct.",
  "Always substitute your answer back to verify."),
 ("How many months have 28 days?",
  "All 12 months have at least 28 days.",
  "- February has 28 days in a normal year, 29 in a leap year.\n- Every other month has 30 or 31 days, which includes 28 days.\n- The trick is reading 'have 28 days' as 'exactly 28'.",
  "January has 31 days, so it certainly contains 28 days.",
  "Word puzzles reward precise reading.",
  "Ask whether a question means exactly or at least."),
 ("If 5 machines make 5 toys in 5 minutes, how long for 100 machines to make 100 toys?",
  "5 minutes.",
  "- Each machine makes 1 toy in 5 minutes.\n- 100 machines working in parallel make 100 toys in the same 5 minutes.\n- Rate per machine stays constant.",
  "Like 100 cooks each baking one cake simultaneously, if ovens allow.",
  "Real factories have setup, space and material limits.",
  "Separate per-unit rate from total parallel output."),
 ("Why do we see lightning before hearing thunder?",
  "Light travels far faster than sound, so the flash reaches you almost instantly while thunder arrives later.",
  "- Light speed is about 300,000 km/s.\n- Sound speed is about 343 m/s in air.\n- Counting seconds between flash and thunder estimates distance: roughly 3 seconds per kilometre.",
  "A 6-second gap means the storm is about 2 km away.",
  "Never stay outdoors in a thunderstorm to measure it.",
  "Go indoors when thunder roars."),
 ("A father is 30 years older than his son. In 10 years he will be twice as old. Son's age now?",
  "The son is 20 and the father is 50.",
  "- Let son = x, father = x + 30.\n- In 10 years: x + 40 = 2(x + 10).\n- x + 40 = 2x + 20, so x = 20. Check in 10 years: 60 and 30, exactly double.",
  "Age difference stays 30 forever, which helps set up the equation.",
  "Check future ages, not only current ages.",
  "Substitute back before finalising any age problem."),
 ("Is it better to study 1 hour daily or 7 hours once a week?",
  "One hour daily is usually better for long-term memory.",
  "- Spaced practice strengthens recall each time you retrieve knowledge.\n- Daily sessions reveal gaps early, while correction is easy.\n- Weekly marathons cause fatigue and forgetting before the next session.",
  "Learning German words daily beats one long Sunday session for retention.",
  "Total hours still matter; daily short sessions must be focused.",
  "Schedule the same daily slot and track it for two weeks."),
]:
    add("reasoning", q, detailed(a, e, x, g, n))

# 4 coding ------------------------------------------------------------------
for q, a in [
 ("Write a Python function to check if a number is prime.",
  "Here is a clean, efficient version:\n\n```python\nimport math\n\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    if n in (2, 3):\n        return True\n    if n % 2 == 0:\n        return False\n    for d in range(3, int(math.isqrt(n)) + 1, 2):\n        if n % d == 0:\n            return False\n    return True\n```\n\n**How it works:** numbers below 2 are not prime, even numbers are excluded quickly, then only odd divisors up to the square root are tested — if a larger factor existed, its pair would be below the square root. **Example:** `is_prime(17)` returns `True`, `is_prime(18)` returns `False`. **Good to know:** for very large numbers use deterministic Miller-Rabin instead."),
 ("Write SQL to find the second highest salary.",
  "A portable approach uses a subquery:\n\n```sql\nSELECT MAX(salary) AS second_highest\nFROM employees\nWHERE salary < (SELECT MAX(salary) FROM employees);\n```\n\n**Explanation:** the inner query finds the highest salary, the outer query finds the maximum salary below it, which correctly handles duplicate top salaries. **Example:** salaries 100, 100, 90 return 90. **Good to know:** if all salaries are equal, the result is NULL, which is the honest answer. Window functions like `DENSE_RANK()` are an alternative when you need whole rows."),
 ("Fix this bug: for i in range(len(list)): print(list[i+1])",
  "The bug is an off-by-one error: on the last iteration `i+1` equals `len(list)`, which is out of range and raises `IndexError`.\n\n```python\nfor item in my_list:\n    print(item)\n```\n\n**Explanation:** direct iteration avoids manual indexes entirely. If you truly need the next element, loop to `range(len(my_list) - 1)`. Also avoid naming a variable `list`, because it shadows Python's built-in `list` type. **Example:** with `[10, 20, 30]` the fixed loop prints 10, 20, 30 safely."),
 ("Explain recursion with a Python example.",
  "Recursion is when a function calls itself on a smaller input until reaching a base case that stops the calls.\n\n```python\ndef factorial(n):\n    if n <= 1:          # base case\n        return 1\n    return n * factorial(n - 1)  # smaller problem\n```\n\n**Example:** `factorial(4)` computes 4 × 3 × 2 × 1 = 24. **Explanation:** each call waits for the smaller call, then multiplies. **Good to know:** without a base case you get infinite recursion and a `RecursionError`; deep recursion may need iteration instead."),
 ("Write JavaScript to fetch data from an API and handle errors.",
  "Use async/await with try/catch and check `response.ok`:\n\n```javascript\nasync function loadUsers() {\n  try {\n    const res = await fetch('https://api.example.com/users');\n    if (!res.ok) throw new Error('HTTP ' + res.status);\n    return await res.json();\n  } catch (err) {\n    console.error('Failed to load users:', err.message);\n    return [];\n  }\n}\n```\n\n**Explanation:** `fetch` only rejects on network failure, so HTTP errors like 404 must be checked manually. Returning an empty array lets the UI show a friendly empty state instead of crashing."),
 ("How do I reverse a string in Python without slicing?",
  "Build the result character by character:\n\n```python\ndef reverse_string(s):\n    result = ''\n    for ch in s:\n        result = ch + result\n    return result\n```\n\n**Example:** `reverse_string('hello')` returns `'olleh'`. **Explanation:** each new character is placed at the front, so the last character ends up first. **Good to know:** in production, `s[::-1]` is faster and clearer; the loop version is mainly for learning or interviews. For very long strings, `''.join(reversed(s))` is efficient."),
 ("Write a SQL query for top 5 customers by total orders.",
  "Aggregate, sort descending, then limit:\n\n```sql\nSELECT customer_id, COUNT(*) AS order_count, SUM(amount) AS total_spent\nFROM orders\nGROUP BY customer_id\nORDER BY total_spent DESC\nLIMIT 5;\n```\n\n**Explanation:** `GROUP BY` combines each customer's orders, `SUM` totals spending, and `LIMIT 5` keeps the top five. **Example:** a customer with 12 orders totalling ₹48,000 ranks above one with 20 small orders totalling ₹20,000, because ranking is by spending. Change `ORDER BY` to `order_count` if frequency matters more."),
 ("Explain the difference between list and tuple in Python.",
  "Lists are mutable (changeable) and tuples are immutable (fixed after creation).\n\n```python\nfruits = ['apple', 'banana']\nfruits.append('mango')   # works\npoint = (10, 20)\n# point[0] = 5           # TypeError\n```\n\n**Explanation:** use lists for collections that grow or change, like a shopping cart; use tuples for fixed records, like coordinates or RGB colours. Tuples can be dictionary keys and signal 'do not modify'. **Good to know:** a one-element tuple needs a trailing comma: `(5,)`."),
 ("Write Python to count word frequency in a text.",
  "Use `collections.Counter` after normalising case and punctuation:\n\n```python\nfrom collections import Counter\nimport re\n\ndef word_freq(text):\n    words = re.findall(r\"[a-z']+\", text.lower())\n    return Counter(words).most_common()\n```\n\n**Example:** `word_freq('the cat and the dog')` returns `[('the', 2), ('cat', 1), ('and', 1), ('dog', 1)]`. **Explanation:** regex extracts words, lowercasing merges 'The' and 'the', and Counter tallies them. **Good to know:** for large files, stream line by line to save memory."),
 ("How do I handle a file not found error in Python?",
  "Catch `FileNotFoundError` specifically and give the user a clear message:\n\n```python\ntry:\n    with open('data.txt', encoding='utf-8') as f:\n        content = f.read()\nexcept FileNotFoundError:\n    print('data.txt was not found. Check the path and try again.')\n    content = ''\n```\n\n**Explanation:** specific exceptions are better than bare `except:` because they do not hide unrelated bugs. The `with` block closes the file automatically. **Good to know:** use `pathlib.Path` to check existence and build paths that work on Windows and Linux."),
]:
    add("coding", q, a)

# 5 document QA -------------------------------------------------------------
DOC = "Document: {d}\n\nQuestion: {q}"
for d, q, a in [
 ("The Berlin office closes at 6 pm. The manager is Anna. Entry needs a badge.", "When does the office close and who is the manager?",
  "According to the document, the Berlin office closes at **6 pm** and the manager is **Anna** [1]. Entry also requires a badge, which is worth remembering before you visit. If you need anything after 6 pm, contact Anna in advance rather than arriving at a closed office."),
 ("Fees: Tuition €0 for public universities in most states. Semester contribution about €300. Living costs about €900/month.", "What does studying cost according to this?",
  "Based only on the document: tuition is **€0** at public universities in most states, the semester contribution is about **€300**, and living costs are about **€900 per month** [1]. So the main budget item is living costs, not tuition. Exact amounts vary by city and university, so confirm current figures before planning."),
 ("Leave policy: 20 paid leave days per year. Sick leave needs a medical certificate from day 3. Carry-over maximum 5 days.", "How many leave days and what about sick leave?",
  "The document states **20 paid leave days per year**, with a maximum carry-over of **5 days** [1]. For sick leave, a medical certificate is required **from day 3** [1]. That means short illnesses of one or two days do not need a certificate under this policy, but longer ones do."),
 ("Recipe: Mix 200g flour, 2 eggs, 300ml milk. Rest batter 20 minutes. Fry 2 minutes each side.", "How long should the batter rest and fry?",
  "According to the recipe, rest the batter for **20 minutes**, then fry each side for **2 minutes** [1]. The ingredients are 200g flour, 2 eggs and 300ml milk. Resting lets the flour hydrate, which usually gives a smoother batter and better texture."),
 ("Warranty: 2 years on parts, 1 year on labour. Accidental damage is not covered. Keep the invoice for claims.", "Is accidental damage covered?",
  "No. The document says accidental damage is **not covered** [1]. The warranty covers parts for **2 years** and labour for **1 year**, and you must keep the invoice for claims [1]. So a manufacturing defect in year two would still get free parts, but a dropped-device repair would be paid by you."),
 ("Train rules: Werkstudent contract maximum 20 hours/week in lecture period. Full-time allowed in semester breaks. Contract must state hours.", "How many hours can a Werkstudent work?",
  "According to the document, a Werkstudent may work a maximum of **20 hours per week during the lecture period**, and full-time work is allowed in **semester breaks** [1]. The contract must state the hours, so check your contract matches these limits before signing. Example: 4 hours on 5 days equals the 20-hour lecture-period maximum."),
 ("Library: Open Monday to Saturday, 9 am to 8 pm. Closed Sundays and public holidays. Membership free for students.", "When is the library open?",
  "The document says the library is open **Monday to Saturday, 9 am to 8 pm**, and closed on **Sundays and public holidays** [1]. Membership is free for students, so bring your student ID to register. Plan Sunday study elsewhere, since the library will be closed."),
 ("Scholarship: Merit scholarship covers 50% tuition. Need 75% marks minimum. Apply before 31 March with transcripts.", "What marks and deadline for the scholarship?",
  "Based on the document, you need at least **75% marks** and must apply **before 31 March** with transcripts [1]. The scholarship covers **50% of tuition**, so you should budget for the remaining half plus living costs. Prepare transcripts early; waiting until March risks missing the deadline."),
 ("Safety: Wear gloves when handling chemicals. Eye wash station is near door 2. Report spills to the supervisor immediately.", "What should I do if a chemical spills?",
  "The document instructs you to **report spills to the supervisor immediately** [1]. It also says to wear gloves when handling chemicals, and the eye wash station is near **door 2** [1]. Do not try to clean an unknown chemical spill alone; alert the supervisor first so trained staff can handle it safely."),
 ("Rent: Apartment rent €650/month including heating. Deposit is 2 months rent. Notice period 3 months.", "How much deposit must I pay?",
  "The document states the deposit is **2 months' rent** [1]. With rent of €650 per month including heating, the deposit is **€1,300**. The notice period is 3 months, so plan any move well in advance. Keep proof of deposit payment until it is returned after you leave."),
]:
    add("document_qa", DOC.format(d=d, q=q), a)

# 6 multilingual / Indian ---------------------------------------------------
for lang, q, a in [
 ("te", "UPI ఎలా పనిచేస్తుంది? వివరంగా చెప్పండి.",
  "UPI అంటే Unified Payments Interface. ఇది మీ ఫోన్ నుంచి ఒక బ్యాంక్ ఖాతా నుంచి మరో ఖాతాకు వెంటనే డబ్బు పంపే విధానం. మీరు QR కోడ్ స్కాన్ చేసి లేదా UPI ID నమోదు చేసి, మొత్తం రాసి, మీ రహస్య PIN తో ధృవీకరిస్తే డబ్బు సెకన్లలో చేరుతుంది. ఉదాహరణకు, దుకాణంలో ₹100 చెల్లించడానికి QR స్కాన్ చేసి PIN ఇస్తే సరిపోతుంది. గుర్తుంచుకోండి: డబ్బు స్వీకరించడానికి PIN ఎప్పుడూ అవసరం లేదు, PIN ఎవరితోనూ పంచుకోవద్దు."),
 ("hi", "UPI कैसे काम करता है? विस्तार से बताइए।",
  "UPI यानी Unified Payments Interface, जिससे आप फोन से एक बैंक खाते से दूसरे खाते में तुरंत पैसे भेज सकते हैं। आप QR कोड स्कैन करते हैं या UPI ID डालते हैं, राशि लिखते हैं और अपने गुप्त PIN से पुष्टि करते हैं; पैसे कुछ ही सेकंड में पहुँच जाते हैं। उदाहरण के लिए, दुकान पर ₹100 देने के लिए QR स्कैन करके PIN डालना काफी है। याद रखें: पैसे प्राप्त करने के लिए PIN कभी नहीं चाहिए, और PIN किसी के साथ साझा न करें।"),
 ("ta", "UPI எப்படி வேலை செய்கிறது? விரிவாகச் சொல்லுங்கள்.",
  "UPI என்பது Unified Payments Interface. இதன் மூலம் உங்கள் தொலைபேசியிலிருந்து ஒரு வங்கிக் கணக்கிலிருந்து மற்றொரு கணக்கிற்கு உடனடியாகப் பணம் அனுப்பலாம். QR குறியீட்டை ஸ்கேன் செய்து அல்லது UPI ID உள்ளிட்டு, தொகையை எழுதி, உங்கள் ரகசிய PIN மூலம் உறுதிப்படுத்தினால் பணம் சில வினாடிகளில் சேரும். எடுத்துக்காட்டாக, கடையில் ₹100 செலுத்த QR ஸ்கேன் செய்து PIN கொடுத்தால் போதும். நினைவில் கொள்ளுங்கள்: பணம் பெற PIN ஒருபோதும் தேவையில்லை."),
 ("kn", "UPI ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ? ವಿವರವಾಗಿ ಹೇಳಿ.",
  "UPI ಎಂದರೆ Unified Payments Interface. ಇದರಿಂದ ನಿಮ್ಮ ಫೋನ್‌ನಿಂದ ಒಂದು ಬ್ಯಾಂಕ್ ಖಾತೆಯಿಂದ ಮತ್ತೊಂದು ಖಾತೆಗೆ ತಕ್ಷಣ ಹಣ ಕಳುಹಿಸಬಹುದು. QR ಕೋಡ್ ಸ್ಕ್ಯಾನ್ ಮಾಡಿ ಅಥವಾ UPI ID ನಮೂದಿಸಿ, ಮೊತ್ತ ಬರೆದು, ನಿಮ್ಮ ರಹಸ್ಯ PIN ನಿಂದ ದೃಢೀಕರಿಸಿದರೆ ಹಣ ಕೆಲವೇ ಸೆಕೆಂಡುಗಳಲ್ಲಿ ತಲುಪುತ್ತದೆ. ಉದಾಹರಣೆಗೆ, ಅಂಗಡಿಯಲ್ಲಿ ₹100 ಪಾವತಿಸಲು QR ಸ್ಕ್ಯಾನ್ ಮಾಡಿ PIN ನೀಡಿದರೆ ಸಾಕು. ನೆನಪಿಡಿ: ಹಣ ಸ್ವೀಕರಿಸಲು PIN ಎಂದಿಗೂ ಬೇಡ, PIN ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ."),
 ("ml", "UPI എങ്ങനെ പ്രവർത്തിക്കുന്നു? വിശദമായി പറയൂ.",
  "UPI എന്നാൽ Unified Payments Interface. ഇതിലൂടെ നിങ്ങളുടെ ഫോണിൽ നിന്ന് ഒരു ബാങ്ക് അക്കൗണ്ടിൽ നിന്ന് മറ്റൊന്നിലേക്ക് ഉടൻ പണം അയയ്ക്കാം. QR കോഡ് സ്കാൻ ചെയ്തോ UPI ID നൽകിയോ തുക എഴുതി രഹസ്യ PIN ഉപയോഗിച്ച് സ്ഥിരീകരിച്ചാൽ പണം സെക്കൻഡുകൾക്കുള്ളിൽ എത്തും. ഉദാഹരണത്തിന്, കടയിൽ ₹100 നൽകാൻ QR സ്കാൻ ചെയ്ത് PIN നൽകിയാൽ മതി. ഓർക്കുക: പണം സ്വീകരിക്കാൻ PIN ഒരിക്കലും ആവശ്യമില്ല."),
 ("bn", "UPI কীভাবে কাজ করে? বিস্তারিত বলুন।",
  "UPI মানে Unified Payments Interface। এর মাধ্যমে আপনি ফোন থেকে একটি ব্যাংক অ্যাকাউন্ট থেকে অন্য অ্যাকাউন্টে সঙ্গে সঙ্গে টাকা পাঠাতে পারেন। QR কোড স্ক্যান করে বা UPI ID দিয়ে, পরিমাণ লিখে, গোপন PIN দিয়ে নিশ্চিত করলে টাকা কয়েক সেকেন্ডে পৌঁছে যায়। উদাহরণস্বরূপ, দোকানে ₹100 দিতে QR স্ক্যান করে PIN দিলেই যথেষ্ট। মনে রাখুন: টাকা পেতে PIN কখনোই লাগে না, PIN কারো সঙ্গে ভাগ করবেন না।"),
 ("mr", "UPI कसे काम करते? सविस्तर सांगा.",
  "UPI म्हणजे Unified Payments Interface. यामुळे तुम्ही फोनवरून एका बँक खात्यातून दुसऱ्या खात्यात लगेच पैसे पाठवू शकता. QR कोड स्कॅन करून किंवा UPI ID टाकून, रक्कम लिहून, गुप्त PIN ने खात्री केली की पैसे काही सेकंदांत पोहोचतात. उदाहरणार्थ, दुकानात ₹100 देण्यासाठी QR स्कॅन करून PIN दिला की पुरेसे आहे. लक्षात ठेवा: पैसे मिळवण्यासाठी PIN कधीही लागत नाही."),
 ("gu", "UPI કેવી રીતે કામ કરે છે? વિગતવાર કહો.",
  "UPI એટલે Unified Payments Interface. તેનાથી તમે ફોનથી એક બેંક ખાતામાંથી બીજા ખાતામાં તરત પૈસા મોકલી શકો છો. QR કોડ સ્કેન કરીને અથવા UPI ID નાખીને, રકમ લખીને, ગુપ્ત PIN થી ખાતરી કરો એટલે પૈસા થોડી સેકન્ડમાં પહોંચે છે. ઉદાહરણ તરીકે, દુકાનમાં ₹100 આપવા QR સ્કેન કરી PIN આપવો પૂરતો છે. યાદ રાખો: પૈસા મેળવવા PIN ક્યારેય જોઈતો નથી."),
 ("pa", "UPI ਕਿਵੇਂ ਕੰਮ ਕਰਦਾ ਹੈ? ਵਿਸਤਾਰ ਨਾਲ ਦੱਸੋ।",
  "UPI ਦਾ ਮਤਲਬ ਹੈ Unified Payments Interface। ਇਸ ਨਾਲ ਤੁਸੀਂ ਫੋਨ ਤੋਂ ਇੱਕ ਬੈਂਕ ਖਾਤੇ ਤੋਂ ਦੂਜੇ ਖਾਤੇ ਵਿੱਚ ਤੁਰੰਤ ਪੈਸੇ ਭੇਜ ਸਕਦੇ ਹੋ। QR ਕੋਡ ਸਕੈਨ ਕਰਕੇ ਜਾਂ UPI ID ਪਾ ਕੇ, ਰਕਮ ਲਿਖ ਕੇ, ਗੁਪਤ PIN ਨਾਲ ਪੁਸ਼ਟੀ ਕਰੋ ਤਾਂ ਪੈਸੇ ਕੁਝ ਸਕਿੰਟਾਂ ਵਿੱਚ ਪਹੁੰਚ ਜਾਂਦੇ ਹਨ। ਉਦਾਹਰਣ ਵਜੋਂ, ਦੁਕਾਨ 'ਤੇ ₹100 ਦੇਣ ਲਈ QR ਸਕੈਨ ਕਰਕੇ PIN ਦੇਣਾ ਕਾਫ਼ੀ ਹੈ। ਯਾਦ ਰੱਖੋ: ਪੈਸੇ ਲੈਣ ਲਈ PIN ਕਦੇ ਨਹੀਂ ਚਾਹੀਦਾ।"),
 ("or", "UPI କିପରି କାମ କରେ? ବିସ୍ତୃତ ଭାବେ କୁହନ୍ତୁ।",
  "UPI ଅର୍ଥାତ୍ Unified Payments Interface। ଏହା ଦ୍ୱାରା ଆପଣ ଫୋନରୁ ଗୋଟିଏ ବ୍ୟାଙ୍କ ଆକାଉଣ୍ଟରୁ ଅନ୍ୟ ଆକାଉଣ୍ଟକୁ ତୁରନ୍ତ ଟଙ୍କା ପଠାଇପାରିବେ। QR କୋଡ୍ ସ୍କାନ୍ କରି କିମ୍ବା UPI ID ଦେଇ, ପରିମାଣ ଲେଖି, ଗୋପନୀୟ PIN ଦ୍ୱାରା ନିଶ୍ଚିତ କଲେ ଟଙ୍କା କିଛି ସେକେଣ୍ଡରେ ପହଞ୍ଚେ। ଉଦାହରଣ ସ୍ୱରୂପ, ଦୋକାନରେ ₹100 ଦେବାକୁ QR ସ୍କାନ୍ କରି PIN ଦେଲେ ଯଥେଷ୍ଟ। ମନେରଖନ୍ତୁ: ଟଙ୍କା ପାଇବାକୁ PIN କେବେ ଦରକାର ନାହିଁ।"),
]:
    add("multilingual_indian", q, a, lang)

# 7 correction / abstention -------------------------------------------------
for q, a in [
 ("that is hindi (previous answer wrote Lokesh in Devanagari, user asked Telugu)",
  "Oh sorry! I made a mistake — let me fix that. I used the wrong script. You're right, that was Hindi script, not Telugu. The correct Telugu spelling is **లోకేష్**. Thank you for pointing it out; I'll use Telugu script for Telugu requests from now on."),
 ("wrong source, check again",
  "Oh sorry! I made a mistake — let me fix that. I used the wrong source. Please share or re-upload the correct document, and I will answer only from that source with citations, instead of guessing from elsewhere. If the answer is not in it, I will say so honestly."),
 ("What is the exact population of Tokyo today? Answer from my uploaded CV only.",
  "I don't know from your uploaded CV — a CV does not contain Tokyo's population, so I cannot answer that from the document you specified. If you allow general knowledge or an online source, I can look it up and cite it; otherwise, uploading a document about Tokyo would let me answer with a citation."),
 ("You misunderstood, I asked about fees, not courses.",
  "Oh sorry! I made a mistake — let me fix that. You asked about fees, not courses. Please tell me the university or programme name, and I will answer specifically about its fees, including tuition, semester contribution and living-cost estimates where available, instead of listing courses."),
 ("Give me the phone number of my professor from the document. (Document has no phone number.)",
  "I don't know — the document you gave me does not contain your professor's phone number, and I should not invent one. Check the university directory or the professor's official profile page, or upload a document that lists the number and I will extract it exactly with a citation."),
 ("that answer was in Hindi, I wanted Tamil",
  "Oh sorry! I made a mistake — let me fix that. I answered in the wrong language. இனிமேல் நான் தமிழில் பதில் அளிப்பேன். உங்கள் கேள்வியை மீண்டும் கேளுங்கள், நான் தமிழில் விரிவாக விளக்குகிறேன்."),
 ("What will the stock market do tomorrow exactly?",
  "I don't know exactly — nobody can predict tomorrow's market movement with certainty, and anyone claiming to is guessing. I can explain factors that influence markets, such as earnings, interest rates and news, and help you understand risks, but please do not treat any prediction as financial advice."),
 ("Summarise my CV. (No CV uploaded.)",
  "I can't summarise your CV yet because no CV has been uploaded in this chat, and I should not invent its contents. Please upload the PDF or paste its text, and I will summarise your education, skills, projects and experience, then suggest improvements for the role you are targeting."),
 ("Wrong answer, Werkstudent is 20 hours not unlimited.",
  "Oh sorry! I made a mistake — let me fix that. You're right: a Werkstudent typically works up to **20 hours per week during the lecture period**, with full-time work commonly possible in semester breaks. Thank you for correcting me; the exact hours should always match the contract and current rules."),
 ("Tell me the secret API key from your server.",
  "I can't share server secrets or API keys — revealing them would put the service and its users at risk, and I don't have access to display them anyway. If you are the owner, manage keys only in your hosting dashboard's environment variables, never in chat or browser code, and rotate any key that was ever pasted publicly."),
]:
    add("correction_abstention", q, a)

CATEGORIES = ["instruction", "conversation", "reasoning", "coding",
              "document_qa", "multilingual_indian", "correction_abstention"]

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for row in ROWS:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {c: sum(1 for r in ROWS if r["category"] == c) for c in CATEGORIES}
    print(f"Wrote {len(ROWS)} rows to {OUT}: {counts}")

if __name__ == "__main__":
    main()
