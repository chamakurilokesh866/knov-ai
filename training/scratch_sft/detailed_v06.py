#!/usr/bin/env python3
"""WiseNtry scratch SFT v0.6 detailed-answer expansion.

Adds 40,000 detailed train rows + 4,444 held-out detailed rows to the
frozen v0.5 corpus, writing a combined corpus to
training/data/knov_scratch_detailed/ (original wisentry_scratch/ untouched).

Honest provenance: authored templates with programmatically varied
names/cities/numbers/topics and computed correct answers only.
Source label: templated_authored_detailed_seed. No teacher model, no
user data, no scraped/third-party text.

Every detailed assistant answer is 150-350 words with structure
(steps / example / table / checks). Math, reasoning and finance rows
always show numbered step-by-step working: formula, substitution,
calculation, check, final answer -- including simple arithmetic word
problems. Simple greetings/short answers remain in the original v0.5
rows unchanged.
"""
from __future__ import annotations
import hashlib, json, random, statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "training/data/knov_scratch"
OUT = ROOT / "training/data/knov_scratch_detailed"
SYSTEM = ("You are WiseNtry AI. Answer helpfully, in the user's language and "
          "script, with detail by default and honest uncertainty.")
SOURCE = "templated_authored_detailed_seed"
DETAILED_TOTAL = 44444          # 40,000 train + 4,444 held-out
NAMES = ["Lokesh","Ananya","Priya","Arjun","Sneha","Rahul","Kavya","Vikram",
 "Meera","Aditya","Divya","Kiran","Nisha","Ravi","Pooja","Suresh","Aisha",
 "Manoj","Rekha","Nikhil","Farhan","Shruti","Deepak","Lakshmi","Imran",
 "Tanvi","Gopal","Ritu","Sanjay","Geeta","Varun","Shalini","Karthik",
 "Anjali","Rohit","Mala","Sameer","Ishita","Pranav","Zoya","Harsha"]
CITIES = ["Hyderabad","Bengaluru","Chennai","Mumbai","Delhi","Kolkata","Pune",
 "Ahmedabad","Kochi","Jaipur","Lucknow","Indore","Vijayawada","Coimbatore",
 "Nagpur","Surat","Patna","Bhopal","Mysuru","Madurai","Visakhapatnam",
 "Guwahati","Chandigarh","Berlin","Munich","Hamburg","Warangal","Tirupati",
 "Nellore","Guntur","Salem","Kozhikode","Vadodara","Kanpur","Varanasi",
 "Ranchi","Raipur","Dehradun","Frankfurt","Stuttgart","Cologne","Leipzig"]

def wc(s): return len(s.split())
def row(cat, lang, user, assistant, tags):
    return {"messages":[{"role":"system","content":SYSTEM},
                        {"role":"user","content":user},
                        {"role":"assistant","content":assistant}],
            "category":cat,"language":lang,"source":SOURCE,"tags":tags}

# ---------- English detailed topics: (category, title, core, steps, pitfalls)
TOPICS = [
("coding","Python lists and loops","A list stores ordered items you can change, and a loop repeats an action for each item. Indexing starts at 0, negative indexes count from the end, and slicing copies a range without changing the original list. Knowing these three ideas prevents most beginner bugs.",
 ["Create the list with square brackets and check its length with len().","Loop with for item in items when you only need values.","Use enumerate() when you also need the position.","Build a new list with a comprehension instead of mutating while looping."],
 "Changing a list while looping over it, confusing index with value, and forgetting that slices exclude the end index."),
("coding","SQL joins","A join combines rows from two tables using a matching key. INNER JOIN keeps only matches, LEFT JOIN keeps every left row and fills missing right values with NULL, and the join condition decides which rows pair up. Always check row counts before and after joining.",
 ["Identify the key column shared by both tables.","Choose INNER or LEFT based on whether unmatched rows must survive.","Write the ON condition explicitly; never rely on column order.","Compare COUNT(*) before and after to catch accidental row multiplication."],
 "Joining on a non-unique key silently duplicates rows, and filtering a LEFT JOIN in WHERE can turn it into an INNER JOIN."),
("coding","debugging a failing program","Debugging is hypothesis testing: reproduce the failure, read the exact error, isolate the smallest failing input, then change one thing at a time. Random edits waste time and hide the real cause. A print or breakpoint at the boundary where values first look wrong usually finds it fastest.",
 ["Reproduce the bug reliably and note the exact input.","Read the traceback from the last line upward to your code.","Print inputs and outputs around the suspected line.","Fix, rerun the failing case, then rerun neighbouring cases."],
 "Fixing symptoms instead of causes, changing several things at once, and never adding a regression test for the bug."),
("coding","Git branches and pull requests","A branch is a movable pointer to a commit, letting you work without disturbing main. You commit small changes, push the branch, and open a pull request so others can review the diff and automated checks can run before merging. Small pull requests review faster and revert cleanly.",
 ["Create a branch named for the change, not for yourself.","Commit logically separate changes with clear messages.","Push and open a pull request describing what and why.","Address review, confirm checks pass, then merge and delete the branch."],
 "Huge mixed pull requests, committing secrets, and force-pushing over a teammate's work without telling them."),
("data_analytics","reading a CSV dataset","Before analysing a CSV, inspect its shape, column types, missing values and duplicates. Numbers stored as text, mixed date formats and hidden spaces break calculations silently. A five-minute profile at the start prevents hours of wrong conclusions later, especially when joining or grouping.",
 ["Load the file and print shape, columns and first rows.","Check dtypes and convert numbers/dates explicitly.","Count missing values and duplicates per column.","Sanity-check ranges: negative ages or future dates signal dirty data."],
 "Averaging a column that contains text codes, ignoring missing-value patterns, and trusting totals without reconciling row counts."),
("data_analytics","mean, median and outliers","The mean uses every value, so one huge outlier drags it upward; the median is the middle value and resists outliers. For income, house prices or response times, report both: a big gap between mean and median is itself a finding about skew in your data.",
 ["Sort the values to find the middle one for the median.","Add all values and divide by the count for the mean.","Compare mean and median to judge skew.","Report the range or percentiles alongside any average."],
 "Quoting only the mean for skewed data, deleting outliers without a reason, and averaging percentages without weighting."),
("study_help","spaced repetition for exams","Memory strengthens when you recall material at increasing intervals instead of rereading it in one sitting. Short active-recall sessions spread over days beat a single long cram because each successful retrieval makes the next one easier. Mix topics so you practise choosing the right method, not just repeating it.",
 ["Turn notes into questions you must answer from memory.","Review after 1 day, then 3 days, then a week.","Mark hard items and shorten their interval.","Test under timed, exam-like conditions before the real paper."],
 "Highlighting instead of recalling, studying only easy topics, and leaving all revision to the final night."),
("study_help","writing a strong essay answer","A strong answer states a position early, supports each point with evidence or an example, and links back to the question. Examiners reward structure they can follow: introduction, two or three developed points, a counterpoint handled honestly, and a conclusion that answers directly rather than repeating the introduction.",
 ["Underline the command word: discuss, evaluate, compare.","Plan three points with one example each before writing.","Start paragraphs with a clear topic sentence.","End by answering the exact question in one or two lines."],
 "Writing everything you know without answering the question, unsupported claims, and no conclusion due to poor time planning."),
("science_general","why the sky is blue","Sunlight looks white but contains all colours. Air molecules scatter short blue wavelengths much more strongly than long red ones, a process called Rayleigh scattering, so blue light reaches your eyes from every direction. At sunset light travels through more air, blue is scattered away, and reds remain.",
 ["Split sunlight into colours with a prism to see the spectrum.","Note scattering strength rises sharply as wavelength falls.","Blue scatters roughly five times more than red.","Longer sunset path removes blue, leaving orange and red."],
 "Saying the sky reflects the ocean, and confusing scattering with absorption; the ocean is blue partly because it reflects the sky."),
("science_general","photosynthesis","Photosynthesis converts light energy into chemical energy stored in glucose, releasing oxygen from water. Chlorophyll in leaves absorbs mainly blue and red light, which is why leaves look green. The rate rises with light and carbon dioxide until another factor, such as temperature or water, becomes limiting.",
 ["Light reactions split water and release oxygen.","Energy carriers ATP and NADPH are produced.","The Calvin cycle builds glucose from carbon dioxide.","Overall: 6CO2 + 6H2O + light gives C6H12O6 + 6O2."],
 "Claiming plants get food from soil, forgetting oxygen comes from water, and ignoring limiting factors in rate questions."),
("geography","reading latitude and longitude","Latitude measures distance north or south of the equator, longitude east or west of the Greenwich meridian. Together they pinpoint any place on Earth. One degree of latitude is about 111 km everywhere, while longitude degrees shrink toward the poles, which matters when estimating distances on maps.",
 ["Find latitude first: it tells you the hemisphere and climate belt.","Then longitude for east-west position and time zone hints.","Convert degrees-minutes-seconds to decimal if your app needs it.","Estimate north-south distance as degrees times 111 km."],
 "Swapping latitude and longitude order, forgetting hemisphere letters, and treating longitude degrees as constant distance."),
("geography","monsoon formation","The Indian monsoon reverses with seasons because land heats and cools faster than the ocean. In summer, hot land creates low pressure and moist ocean air rushes in, bringing rain; in winter the flow reverses. The Western Ghats and Himalayas shape where that rain actually falls.",
 ["Summer land heating creates a low-pressure zone.","Moist south-west winds flow from ocean to land.","Mountains force air upward, cooling it into rain.","Winter cooling reverses winds, giving dry north-east flow."],
 "Treating monsoon as one storm instead of a seasonal wind reversal, and ignoring relief rainfall from mountain ranges."),
("health_wellness","building a balanced plate","A balanced plate is roughly half vegetables and fruit, one quarter protein such as dal, eggs, paneer or chicken, and one quarter whole grains or millets, plus healthy fats in moderation. This structure controls calories naturally while covering fibre, protein and micronutrients without counting every gram daily.",
 ["Fill half the plate with vegetables or salad first.","Add a palm-sized protein portion at each meal.","Choose whole grains and watch portion size.","Drink water; limit sugary drinks and deep-fried extras."],
 "Skipping protein at breakfast, drowning salads in dressing, and treating fruit juice as equal to whole fruit."),
("health_wellness","sleep hygiene","Sleep quality depends on regularity, light and temperature. A fixed wake time anchors your body clock, morning daylight strengthens it, and screens plus caffeine late in the day delay sleepiness. Adults generally need seven to nine hours; chronic short sleep harms memory, mood and appetite control.",
 ["Fix your wake time, even on weekends.","Get outdoor light within an hour of waking.","Stop caffeine by early afternoon.","Keep the bedroom cool, dark and screen-free before bed."],
 "Long afternoon naps, using alcohol as a sleep aid, and catching up only on weekends instead of sleeping enough daily."),
("career_jobs","writing a one-page resume","Recruiters scan a resume in seconds, so lead with a clear headline, then experience bullets that start with action verbs and end with measurable results. Tailor keywords to the job description, keep formatting simple for applicant-tracking systems, and remove anything that does not support the target role.",
 ["Mirror the job title and key skills honestly.","Write bullets as action plus result plus number.","Put education and projects where they help most.","Proofread names, dates and contact details twice."],
 "Listing duties instead of achievements, using tables or images that parsers mangle, and sending one generic resume everywhere."),
("career_jobs","preparing for an interview","Interview preparation means researching the company, rehearsing stories with the STAR structure, and preparing questions that show judgement. Practise aloud, because answers that read well often ramble when spoken. Arrive with examples of problems you solved, not just tools you have used.",
 ["Research the company's product, customers and recent news.","Prepare five STAR stories covering teamwork and failure.","Practise answers aloud with a timer.","Prepare three thoughtful questions for the interviewer."],
 "Memorising scripts word for word, badmouthing past employers, and having no questions when invited to ask."),
("documents","checking an invoice before paying","An invoice should match what was ordered, delivered and agreed on price. Verify seller details, invoice number and date, line items with quantities and rates, tax breakup, and the grand total recomputed yourself. Paying against a mismatched invoice creates accounting and refund problems later.",
 ["Match invoice number, date and seller GSTIN or tax ID.","Recompute each line: quantity times rate.","Check tax percentage and whether it is included or added.","Confirm bank details from a trusted source before transfer."],
 "Paying changed bank details from an email without verifying, ignoring duplicate invoice numbers, and skipping the total recomputation."),
("documents","summarising meeting notes","A useful summary captures decisions, owners and deadlines, not everything said. Separate facts agreed from opinions discussed, name who owns each action, and flag risks or open questions. Send it the same day while memories are fresh, and invite corrections in writing.",
 ["Extract decisions first, in one line each.","List actions with owner and due date.","Record risks and unresolved questions separately.","Share promptly and ask owners to confirm."],
 "Copying the whole transcript, actions without owners, and vague deadlines like 'soon' that nobody can track."),
("government_services","applying for a passport","A passport application needs proof of identity, address and date of birth, an online form, fee payment and a police verification. Errors in name spelling or date of birth cause the longest delays, so documents must match each other exactly before you book the appointment.",
 ["Fill the online form exactly as per your documents.","Book the appointment and pay the fee online.","Carry originals plus copies of every document.","Track police verification and respond if contacted."],
 "Mismatched name spellings across documents, old address proofs, and missing documents for minors or married-name changes."),
("government_services","understanding a land record","A land record shows the survey number, owner name, extent of land and type of holding. Before buying, verify the chain of ownership, check for loans or disputes, and confirm the record matches the physical plot boundaries with a survey. Never rely on a photocopy alone.",
 ["Note survey number, extent and owner name.","Trace previous owners through sale deeds.","Check encumbrance certificate for loans or claims.","Verify boundaries on the ground with a licensed surveyor."],
 "Paying advance before title verification, ignoring joint owners' consent, and trusting agents over official records."),
("technology_basics","how the internet delivers a web page","Typing a URL triggers DNS to find the server's IP address, then your browser opens a secure TLS connection and requests the page over HTTPS. The server returns HTML, CSS and JavaScript, which the browser renders. Caching and content-delivery networks speed repeat visits by serving copies nearby.",
 ["DNS translates the domain name into an IP address.","TLS encrypts the connection and verifies the server.","HTTP request and response exchange the page files.","Browser parses, renders and runs scripts."],
 "Confusing the internet with the web, assuming HTTPS means a site is trustworthy in content, and ignoring DNS as a failure point."),
("technology_basics","passwords and two-factor authentication","A long unique passphrase per account limits damage when one site leaks. A password manager makes uniqueness practical, and two-factor authentication adds a second proof, ideally an authenticator app or security key rather than SMS. Recovery codes must be stored offline, not in the same account.",
 ["Use a password manager with a strong master passphrase.","Enable two-factor authentication everywhere important.","Prefer authenticator apps over SMS codes.","Save recovery codes offline in a safe place."],
 "Reusing one password everywhere, sharing one-time codes with callers, and storing recovery codes in the same cloud account."),
("safety_privacy","spotting phishing messages","Phishing creates urgency and impersonates trusted brands to steal credentials or money. Check the sender address carefully, hover over links without clicking, and go to the official app or website yourself instead of using message links. Banks never ask for PINs or one-time codes by phone or message.",
 ["Pause when a message demands immediate action.","Verify sender domain letter by letter.","Open the official app directly, never via the link.","Report and delete the message after verifying."],
 "Trusting logos and display names, entering codes on linked pages, and assuming personalised messages must be genuine."),
("research_sources","judging whether a source is reliable","Reliable sources name authors, show evidence, cite primary data and correct errors openly. Check who published it, when, and whether other independent sources agree. A single dramatic claim with no data, anonymous authorship or a site selling the cure it promotes deserves strong scepticism.",
 ["Identify author, publisher and date.","Trace claims to primary data or studies.","Cross-check with two independent sources.","Watch for conflicts of interest and ads disguised as news."],
 "Trusting search ranking as truth, sharing screenshots without links, and treating opinion pieces as research findings."),
("creative_writing","writing a short story opening","A strong opening drops the reader into a specific moment with a character who wants something and faces an obstacle. Concrete sensory detail beats summary, and one unanswered question pulls the reader forward. Avoid starting with weather reports or long family history before anything happens.",
 ["Begin in a specific scene, not a summary.","Give the character a want and an obstacle.","Use two or three precise sensory details.","End the opening with a question or decision."],
 "Info-dumping background first, describing every object in the room, and introducing ten characters in one page."),
("tools_agents","using AI assistants well","AI assistants work best with clear context, constraints and examples. State the goal, audience, format and length, then iterate: ask for a draft, critique it, and request targeted fixes. Verify facts, numbers and citations yourself, because fluent text can still be wrong.",
 ["Give goal, audience, format and constraints upfront.","Provide an example of the style you want.","Iterate in small, specific correction steps.","Verify facts and numbers from primary sources."],
 "One vague prompt expecting perfection, pasting secrets into chats, and publishing AI output without checking it."),
("correction_abstention","handling uncertain information","When information is uncertain, say what is known, what is not, and how to verify. Guessing confidently misleads people; a clear 'I don't know yet, here is how to check' builds trust and often reaches the right answer faster. Dates and sources matter for changing facts.",
 ["Separate confirmed facts from assumptions.","State the date and source of changing information.","Offer a concrete verification step.","Update openly when better information arrives."],
 "Inventing citations, hiding uncertainty behind confident tone, and repeating rumours because many people shared them."),
("indian_languages","learning Telugu script","Telugu script is phonetic: each character represents a syllable, and vowel signs modify consonants systematically. Learn vowels first, then consonants in their traditional groups, then combined forms. Reading signboards and short messages daily builds speed faster than only copying charts.",
 ["Learn the vowels and their sounds first.","Practise consonant groups with vowel signs.","Read signboards and labels aloud daily.","Write short sentences and get them corrected."],
 "Transliterating everything into English letters forever, skipping conjunct consonants, and never practising handwriting."),
("world_languages","learning German cases","German cases mark a noun's role: nominative for subjects, accusative for direct objects, dative for indirect objects, genitive for possession. Articles change with case and gender, so learn each noun with its article. Prepositions force specific cases, which makes them worth memorising as chunks.",
 ["Learn every noun together with der, die or das.","Ask who acts, whom it affects, to whom it goes.","Memorise preposition-case pairs as fixed chunks.","Practise with short sentences about your daily life."],
 "Translating word by word from English, ignoring article changes, and avoiding speaking until grammar feels perfect."),
]

def english_answer(rng, topic, name, city, a, b):
    cat, title, core, steps, pitfalls = topic
    weeks = rng.choice([2,3,4,6,8]); mins = rng.choice([20,30,45,60])
    total_min = weeks*7*mins
    prompt = (f"I'm {name} from {city}. Explain {title} in detail with steps and an example. "
              f"I can practise {mins} minutes a day for {weeks} weeks, and my practice set has {a} items with {b} done so far.")
    done_pct = round(100*b/a)
    step_lines = "\n".join(f"{i+1}. {s}" for i,s in enumerate(steps))
    ans = (f"Here is a detailed explanation of {title}, {name}.\n\n"
           f"**The core idea.** {core}\n\n"
           f"**Step by step.**\n{step_lines}\n\n"
           f"**Worked example with your numbers.** Your practice set has {a} items and you have finished {b}. "
           f"Progress = {b} ÷ {a} × 100 = {done_pct}%. Remaining items = {a} − {b} = {a-b}. "
           f"At {mins} minutes a day for {weeks} weeks you get {mins} × 7 × {weeks} = {total_min:,} practice minutes in {city} or anywhere, "
           f"so spread the remaining {a-b} items across those sessions instead of rushing them in one day. "
           f"Check: {b} finished + {a-b} remaining = {a} total, which matches your set.\n\n"
           f"| Part | What to do | Why it helps |\n|---|---|---|\n"
           f"| Learn | Study the core idea above | Prevents memorising without understanding |\n"
           f"| Practise | Apply the steps to real examples | Turns knowledge into skill |\n"
           f"| Check | Verify results and fix errors | Catches mistakes early |\n\n"
           f"**Common mistakes.** {pitfalls}\n\n"
           f"**Quick self-check.** Can you explain {title} aloud in two minutes, do one example without looking, "
           f"and spot the common mistakes in someone else's work? If yes, move to harder examples; if not, repeat the step that felt shaky. "
           f"Consistency over {weeks} weeks beats one long session, so protect the daily {mins} minutes and review weekly.")
    return prompt, ans

# ---------- Math / reasoning / finance: always numbered working
def math_row(rng, i, name, city):
    kind = i % 10
    if kind == 0:  # shopping total + change
        q1,q2,p1,p2 = rng.randint(2,15),rng.randint(2,12),rng.randint(25,400),rng.randint(30,500)
        pay = ((q1*p1+q2*p2)//500+1)*500; tot=q1*p1+q2*p2; ch=pay-tot
        user=f"{name} in {city} buys {q1} notebooks at ₹{p1} each and {q2} pens at ₹{p2} each, and pays with ₹{pay:,}. Explain each step: total cost and change?"
        steps=[f"Formula: total = (quantity × price) for each item, added together.",
               f"Notebooks: {q1} × ₹{p1} = ₹{q1*p1:,}.",
               f"Pens: {q2} × ₹{p2} = ₹{q2*p2:,}.",
               f"Add: ₹{q1*p1:,} + ₹{q2*p2:,} = ₹{tot:,}.",
               f"Change formula: paid − total = ₹{pay:,} − ₹{tot:,} = ₹{ch:,}.",
               f"Check: total + change = ₹{tot:,} + ₹{ch:,} = ₹{pay:,}, which equals the amount paid."]
        final=f"Total cost is ₹{tot:,} and the change is ₹{ch:,}."
    elif kind == 1:  # discount + GST
        price=rng.choice([800,1200,1500,2000,2500,4000,5000,7500,10000])+rng.randint(0,97)
        disc=rng.choice([10,15,20,25,30,40]); gst=rng.choice([5,12,18,28])
        after=price*(100-disc)/100; tax=after*gst/100; tot=after+tax
        user=f"A jacket in {city} costs ₹{price:,}. {name} gets {disc}% discount, then {gst}% GST is added. Explain each step to find the final price."
        steps=[f"Formula: price after discount = price × (100 − discount%) ÷ 100.",
               f"Substitute: ₹{price:,} × (100 − {disc}) ÷ 100 = ₹{price:,} × {100-disc} ÷ 100 = ₹{after:,.2f}.",
               f"GST formula: tax = discounted price × GST% ÷ 100 = ₹{after:,.2f} × {gst} ÷ 100 = ₹{tax:,.2f}.",
               f"Final price = ₹{after:,.2f} + ₹{tax:,.2f} = ₹{tot:,.2f}.",
               f"Check by reverse: ₹{tot:,.2f} ÷ {1+gst/100:.2f} = ₹{after:,.2f}, the discounted price. Correct."]
        final=f"The final price is ₹{tot:,.2f}."
    elif kind == 2:  # average / marks
        marks=[rng.randint(45,99) for _ in range(5)]; tot=sum(marks); avg=tot/5
        user=f"{name} scored {', '.join(map(str,marks))} in five subjects in {city}. Explain each step to find the total, average and percentage."
        steps=[f"Formula: total = sum of all marks.",
               f"Add step by step: {marks[0]} + {marks[1]} = {marks[0]+marks[1]}; + {marks[2]} = {sum(marks[:3])}; + {marks[3]} = {sum(marks[:4])}; + {marks[4]} = {tot}.",
               f"Average formula: total ÷ number of subjects = {tot} ÷ 5 = {avg:.1f}.",
               f"Percentage: since each subject is out of 100, percentage = average = {avg:.1f}%.",
               f"Check: {avg:.1f} × 5 = {avg*5:.0f}, which equals the total {tot}. Correct."]
        final=f"Total {tot}/500, average {avg:.1f}, percentage {avg:.1f}%."
    elif kind == 3:  # simple interest
        P=rng.choice([10000,20000,25000,50000,75000,100000])+rng.randint(0,999)
        R=rng.choice([6,7,8,9,10,12]); T=rng.choice([2,3,4,5])
        si=P*R*T/100; amt=P+si
        user=f"{name} deposits ₹{P:,} in {city} at {R}% simple interest for {T} years. Explain each step: interest earned and total amount?"
        steps=[f"Formula: simple interest = principal × rate × time ÷ 100.",
               f"Substitute: ₹{P:,} × {R} × {T} ÷ 100.",
               f"Multiply first: ₹{P:,} × {R} = ₹{P*R:,}; then × {T} = ₹{P*R*T:,}.",
               f"Divide by 100: ₹{P*R*T:,} ÷ 100 = ₹{si:,.0f} interest.",
               f"Total amount = principal + interest = ₹{P:,} + ₹{si:,.0f} = ₹{amt:,.0f}.",
               f"Check yearly: one year interest = ₹{P:,} × {R} ÷ 100 = ₹{P*R/100:,.0f}; times {T} years = ₹{si:,.0f}. Matches."]
        final=f"Interest is ₹{si:,.0f} and the total amount is ₹{amt:,.0f}."
    elif kind == 4:  # speed distance time
        d=rng.choice([120,180,240,300,360,420,480])+rng.randint(0,59); t=rng.choice([2,3,4,5,6])
        v=d/t
        user=f"{name} travels {d} km from {city} in {t} hours at steady speed. Explain each step to find the speed, and time for {d*2} km at the same speed."
        steps=[f"Formula: speed = distance ÷ time.",
               f"Substitute: {d} km ÷ {t} hours = {v:.1f} km/h.",
               f"For double distance, time formula: time = distance ÷ speed = {d*2} ÷ {v:.1f} = {2*t:.0f} hours.",
               f"Check: speed × time = {v:.1f} × {t} = {v*t:.0f} km, the original distance. Correct.",
               f"Sanity check: doubling distance at the same speed must double time, {t} → {2*t} hours. Yes."]
        final=f"Speed is {v:.1f} km/h; {d*2} km takes {2*t} hours."
    elif kind == 5:  # ratio sharing
        a,b=rng.randint(2,9),rng.randint(2,9); unit=rng.choice([500,1000,1500,2000])
        tot=(a+b)*unit
        user=f"{name} and a friend in {city} share ₹{tot:,} in the ratio {a}:{b}. Explain each step to find each share."
        steps=[f"Formula: one part = total ÷ sum of ratio parts.",
               f"Sum of parts: {a} + {b} = {a+b} parts.",
               f"One part = ₹{tot:,} ÷ {a+b} = ₹{unit:,}.",
               f"{name}'s share = {a} × ₹{unit:,} = ₹{a*unit:,}; friend's share = {b} × ₹{unit:,} = ₹{b*unit:,}.",
               f"Check: ₹{a*unit:,} + ₹{b*unit:,} = ₹{tot:,}, the full amount. Correct."]
        final=f"{name} gets ₹{a*unit:,} and the friend gets ₹{b*unit:,}."
    elif kind == 6:  # area + cost
        L,W=rng.randint(6,40),rng.randint(5,30); rate=rng.choice([40,50,60,80,100])
        area=L*W; cost=area*rate
        user=f"A rectangular room in {city} is {L} m long and {W} m wide. {name} tiles it at ₹{rate} per square metre. Explain each step: area and total cost?"
        steps=[f"Formula: area of rectangle = length × width.",
               f"Substitute: {L} m × {W} m = {area} square metres.",
               f"Cost formula: area × rate = {area} × ₹{rate} = ₹{cost:,}.",
               f"Check by splitting: {L} × {W} = {L} × {W//2} + {L} × {W-W//2} = {L*(W//2)} + {L*(W-W//2)} = {area}. Correct.",
               f"Budget check: add about 10% extra tiles for cutting waste, roughly ₹{round(cost*1.1):,} total."]
        final=f"Area is {area} m² and tiling costs ₹{cost:,} before wastage."
    elif kind == 7:  # percentage increase salary
        sal=rng.choice([30000,40000,50000,60000,80000])+rng.randint(0,999)
        inc=rng.choice([5,8,10,12,15,20]); rise=sal*inc/100; new=sal+rise
        user=f"{name}'s salary in {city} is ₹{sal:,} per month and rises by {inc}%. Explain each step to find the increase and new salary."
        steps=[f"Formula: increase = salary × percentage ÷ 100.",
               f"Substitute: ₹{sal:,} × {inc} ÷ 100 = ₹{rise:,.0f}.",
               f"New salary = old salary + increase = ₹{sal:,} + ₹{rise:,.0f} = ₹{new:,.0f}.",
               f"Check with multiplier: ₹{sal:,} × {1+inc/100:.2f} = ₹{new:,.0f}. Same answer.",
               f"Yearly check: monthly increase ₹{rise:,.0f} × 12 = ₹{rise*12:,.0f} extra per year."]
        final=f"Increase is ₹{rise:,.0f}; new salary is ₹{new:,.0f} per month."
    elif kind == 8:  # algebra
        x=rng.randint(3,60); a=rng.randint(2,12); b=rng.randint(1,50); rhs=a*x+b
        user=f"Solve {a}x + {b} = {rhs} for {name} in {city}, explaining each step, and check the answer."
        steps=[f"Goal: isolate x. First undo the addition by subtracting {b} from both sides.",
               f"{a}x + {b} − {b} = {rhs} − {b}, so {a}x = {rhs-b}.",
               f"Undo the multiplication by dividing both sides by {a}: x = {rhs-b} ÷ {a} = {x}.",
               f"Check by substitution: {a} × {x} + {b} = {a*x} + {b} = {rhs}.",
               f"The left side equals the right side, so the solution is verified, not guessed."]
        final=f"x = {x}."
    else:  # EMI-style / loan split + probability flavour: savings goal
        goal=rng.choice([60000,120000,180000,240000,300000])+rng.randint(0,999)
        months=rng.choice([10,12,15,20,24]); per=goal/months
        user=f"{name} in {city} wants to save ₹{goal:,} in {months} months with equal monthly savings. Explain each step: monthly amount, and total after half the time?"
        steps=[f"Formula: monthly saving = goal ÷ number of months.",
               f"Substitute: ₹{goal:,} ÷ {months} = ₹{per:,.0f} per month.",
               f"Half the time is {months/2:.0f} months, so saved by then = ₹{per:,.0f} × {months/2:.0f} = ₹{goal/2:,.0f}.",
               f"Check: ₹{per:,.0f} × {months} = ₹{per*months:,.0f}, exactly the goal. Correct.",
               f"Practical check: save on salary day first, keep it in a separate account, and review monthly."]
        final=f"Save ₹{per:,.0f} monthly; halfway you will have ₹{goal/2:,.0f}."
    body = (f"Let's solve it step by step, {name}, so every number is explained.\n\n"
            + "\n".join(f"{j+1}. {s}" for j,s in enumerate(steps))
            + f"\n\n**Why this method works.** Each step undoes or applies one operation at a time and keeps both sides balanced, "
              f"so no value appears from nowhere. Writing the formula first, then substituting the given numbers, then calculating, "
              f"is the safest order for word problems: it separates understanding the problem from arithmetic, and if a digit slips, "
              f"you can find exactly which line went wrong instead of redoing everything. The check step is not decoration; "
              f"reversing the calculation or adding the parts back to the whole proves the answer fits the original question.\n\n"
              f"| Stage | What you do |\n|---|---|\n| Formula | Write the relationship in symbols |\n"
              f"| Substitution | Replace symbols with the given numbers |\n| Calculation | Compute carefully, one operation per line |\n"
              f"| Check | Reverse or recombine to verify |\n\n"
              f"**Common mistakes to avoid.** Mixing up units such as rupees and paise, applying a percentage to the wrong base amount, "
              f"rounding too early in the middle steps, and skipping the check when the answer 'looks right'. Keep full precision until "
              f"the final line, then round money to paise or whole rupees as the question expects.\n\n"
              f"**Final answer:** {final}")
    cat = "finance_money" if kind in (1,3,7,9) else ("reasoning" if kind in (5,8) else "math_practice")
    return row(cat,"en",user,body,["detailed","step_by_step","math","worked_example"])

# ---------- Localised detailed rows (native script, step-by-step)
LOCAL = {
 "hi": dict(q="{name} {city} से {q1} किताबें ₹{p1} प्रति किताब और {q2} पेन ₹{p2} प्रति पेन खरीदते हैं और ₹{pay:,} देते हैं। हर चरण समझाकर कुल कीमत और बचे पैसे बताइए।",
   intro="चलिए इसे चरण-दर-चरण हल करते हैं ताकि हर संख्या स्पष्ट हो।",
   steps=["सूत्र: कुल कीमत = (मात्रा × कीमत) हर वस्तु के लिए, फिर दोनों को जोड़ें।",
          "किताबें: {q1} × ₹{p1} = ₹{t1:,}।","पेन: {q2} × ₹{p2} = ₹{t2:,}।",
          "जोड़ें: ₹{t1:,} + ₹{t2:,} = ₹{tot:,}।",
          "बचे पैसे का सूत्र: दिए गए पैसे − कुल कीमत = ₹{pay:,} − ₹{tot:,} = ₹{ch:,}।",
          "जाँच: कुल कीमत + बचे पैसे = ₹{tot:,} + ₹{ch:,} = ₹{pay:,}, जो दिए गए पैसों के बराबर है।"],
   why="यह तरीका क्यों सही है: पहले सूत्र लिखने, फिर संख्याएँ रखने और फिर गणना करने से समझ और अंकगणित अलग रहते हैं। यदि कोई अंक गलत हो जाए तो आप ठीक वही पंक्ति ढूँढ सकते हैं जहाँ गलती हुई, पूरी गणना दोबारा करने की ज़रूरत नहीं पड़ती। जाँच वाला चरण सजावट नहीं है; गणना को उल्टा करके या भागों को जोड़कर आप सिद्ध करते हैं कि उत्तर मूल प्रश्न से मेल खाता है। रोज़मर्रा की खरीदारी, बिल और बजट में यही क्रम सबसे सुरक्षित रहता है, क्योंकि हर चरण का अर्थ स्पष्ट होता है और इकाइयाँ, जैसे रुपये और पैसे, आपस में नहीं मिलतीं।",
   table="| चरण | क्या करें |\n|---|---|\n| सूत्र | संबंध को प्रतीकों में लिखें |\n| प्रतिस्थापन | प्रतीकों की जगह दी गई संख्याएँ रखें |\n| गणना | एक पंक्ति में एक ही क्रिया करें |\n| जाँच | उल्टी गणना से सत्यापित करें |",
   mistakes="आम गलतियाँ: प्रतिशत गलत आधार पर लगाना, बीच के चरणों में जल्दी पूर्णांकन करना, इकाइयाँ मिलाना और जाँच छोड़ देना क्योंकि उत्तर सही लगता है। अंतिम पंक्ति तक पूरी शुद्धता रखें, फिर पैसे को निकटतम रुपये में पूर्णांकित करें। अभ्यास के लिए यही प्रश्न नई संख्याओं के साथ स्वयं हल करें और हर चरण बोलकर समझाएँ; इससे विधि याद रहती है, केवल उत्तर नहीं।",
   final="अंतिम उत्तर: कुल कीमत ₹{tot:,} है और बचे पैसे ₹{ch:,} हैं।"),
 "te": dict(q="{city}లో {name} ఒక్కోటి ₹{p1} చొప్పున {q1} పుస్తకాలు, ఒక్కోటి ₹{p2} చొప్పున {q2} పెన్నులు కొని ₹{pay:,} ఇచ్చారు. ప్రతి దశను వివరించి మొత్తం ఖర్చు, మిగిలిన డబ్బు చెప్పండి.",
   intro="ప్రతి సంఖ్య స్పష్టంగా అర్థమయ్యేలా దశలవారీగా పరిష్కరిద్దాం.",
   steps=["సూత్రం: మొత్తం ఖర్చు = ప్రతి వస్తువుకు (పరిమాణం × ధర), తరువాత రెండింటినీ కలపండి.",
          "పుస్తకాలు: {q1} × ₹{p1} = ₹{t1:,}.","పెన్నులు: {q2} × ₹{p2} = ₹{t2:,}.",
          "కలపండి: ₹{t1:,} + ₹{t2:,} = ₹{tot:,}.",
          "మిగిలిన డబ్బు సూత్రం: ఇచ్చిన డబ్బు − మొత్తం ఖర్చు = ₹{pay:,} − ₹{tot:,} = ₹{ch:,}.",
          "సరిచూపు: మొత్తం ఖర్చు + మిగిలిన డబ్బు = ₹{tot:,} + ₹{ch:,} = ₹{pay:,}, ఇచ్చిన డబ్బుకు సమానం."],
   why="ఈ పద్ధతి ఎందుకు సరైనది: ముందు సూత్రం రాయడం, తరువాత సంఖ్యలు పెట్టడం, చివర లెక్కించడం వల్ల అవగాహన, అంకగణితం వేరుగా ఉంటాయి. ఏదైనా అంకె తప్పితే తప్పు జరిగిన పంక్తిని ఖచ్చితంగా కనుగొనవచ్చు, మొత్తం లెక్క మళ్లీ చేయాల్సిన అవసరం లేదు. సరిచూపు దశ అలంకారం కాదు; లెక్కను వెనక్కి చేసి లేదా భాగాలను కలిపి సమాధానం అసలు ప్రశ్నకు సరిపోతుందని నిరూపిస్తారు. రోజువారీ కొనుగోళ్లు, బిల్లులు, బడ్జెట్‌లో ఇదే క్రమం అత్యంత సురక్షితం, ఎందుకంటే ప్రతి దశ అర్థం స్పష్టంగా ఉంటుంది, రూపాయలు పైసలు కలిసిపోవు.",
   table="| దశ | ఏమి చేయాలి |\n|---|---|\n| సూత్రం | సంబంధాన్ని గుర్తుల్లో రాయండి |\n| ప్రతిక్షేపణ | గుర్తుల స్థానంలో ఇచ్చిన సంఖ్యలు పెట్టండి |\n| లెక్క | ఒక పంక్తిలో ఒకే క్రియ చేయండి |\n| సరిచూపు | వెనక్కి లెక్కించి ధృవీకరించండి |",
   mistakes="సాధారణ తప్పులు: శాతాన్ని తప్పు ఆధారంపై వేయడం, మధ్య దశల్లో ముందే రౌండ్ చేయడం, యూనిట్లు కలపడం, సమాధానం సరైనదిగా అనిపించిందని సరిచూపు వదిలేయడం. చివరి పంక్తి వరకు పూర్తి ఖచ్చితత్వం ఉంచి, తరువాత డబ్బును దగ్గరి రూపాయికి రౌండ్ చేయండి. అభ్యాసం కోసం ఇదే ప్రశ్నను కొత్త సంఖ్యలతో మీరే పరిష్కరించి ప్రతి దశను బిగ్గరగా వివరించండి; అప్పుడు సమాధానం మాత్రమే కాకుండా పద్ధతి గుర్తుంటుంది.",
   final="చివరి సమాధానం: మొత్తం ఖర్చు ₹{tot:,}, మిగిలిన డబ్బు ₹{ch:,}."),
 "de": dict(q="{name} kauft in {city} {q1} Bücher zu je {p1} € und {q2} Stifte zu je {p2} € und bezahlt mit {pay:,} €. Erkläre jeden Schritt: Gesamtpreis und Rückgeld?",
   intro="Lösen wir es Schritt für Schritt, damit jede Zahl erklärt ist.",
   steps=["Formel: Gesamtpreis = (Menge × Preis) für jeden Artikel, dann addieren.",
          "Bücher: {q1} × {p1} € = {t1:,} €.","Stifte: {q2} × {p2} € = {t2:,} €.",
          "Addieren: {t1:,} € + {t2:,} € = {tot:,} €.",
          "Rückgeld-Formel: bezahlt − Gesamtpreis = {pay:,} € − {tot:,} € = {ch:,} €.",
          "Probe: Gesamtpreis + Rückgeld = {tot:,} € + {ch:,} € = {pay:,} €, also der bezahlte Betrag."],
   why="Warum diese Methode funktioniert: Zuerst die Formel aufschreiben, dann die Zahlen einsetzen und erst dann rechnen trennt Verständnis von Arithmetik. Geht eine Ziffer schief, finden Sie genau die Zeile mit dem Fehler, statt alles neu zu rechnen. Der Probeschritt ist keine Dekoration; die Rückrechnung beweist, dass die Antwort zur ursprünglichen Frage passt. Beim Einkaufen, bei Rechnungen und Budgets ist diese Reihenfolge am sichersten, weil jede Zeile eine klare Bedeutung hat und Einheiten wie Euro und Cent nicht vermischt werden.",
   table="| Stufe | Was Sie tun |\n|---|---|\n| Formel | Beziehung in Symbolen schreiben |\n| Einsetzen | Symbole durch gegebene Zahlen ersetzen |\n| Rechnen | Eine Operation pro Zeile |\n| Probe | Rückwärts rechnen und prüfen |",
   mistakes="Häufige Fehler: Prozent auf die falsche Basis anwenden, zu früh runden, Einheiten vermischen und die Probe auslassen, weil die Antwort richtig aussieht. Behalten Sie bis zur letzten Zeile volle Genauigkeit und runden Sie Geld erst am Ende. Üben Sie dieselbe Aufgabe mit neuen Zahlen und erklären Sie jeden Schritt laut; so bleibt die Methode im Gedächtnis, nicht nur das Ergebnis.",
   final="Endergebnis: Der Gesamtpreis beträgt {tot:,} € und das Rückgeld {ch:,} €."),
}
# Additional languages reuse the same structure with authored scaffolds.
LOCAL["ta"] = dict(q="{city}யில் {name} ஒன்று ₹{p1} வீதம் {q1} புத்தகங்களும் ஒன்று ₹{p2} வீதம் {q2} பேனாக்களும் வாங்கி ₹{pay:,} கொடுத்தார். ஒவ்வொரு படியையும் விளக்கி மொத்தச் செலவு, மீதிப் பணம் கூறுங்கள்.",
 intro="ஒவ்வொரு எண்ணும் தெளிவாகப் புரியும் வகையில் படிப்படியாகத் தீர்ப்போம்.",
 steps=["சூத்திரம்: மொத்தச் செலவு = ஒவ்வொரு பொருளுக்கும் (அளவு × விலை), பின் இரண்டையும் கூட்டுங்கள்.","புத்தகங்கள்: {q1} × ₹{p1} = ₹{t1:,}.","பேனாக்கள்: {q2} × ₹{p2} = ₹{t2:,}.","கூட்டுங்கள்: ₹{t1:,} + ₹{t2:,} = ₹{tot:,}.","மீதிப் பணச் சூத்திரம்: கொடுத்த பணம் − மொத்தச் செலவு = ₹{pay:,} − ₹{tot:,} = ₹{ch:,}.","சரிபார்ப்பு: மொத்தச் செலவு + மீதிப் பணம் = ₹{tot:,} + ₹{ch:,} = ₹{pay:,}, கொடுத்த தொகைக்குச் சமம்."],
 why="இந்த முறை ஏன் சரியானது: முதலில் சூத்திரம் எழுதுவது, பின் எண்களை வைப்பது, இறுதியில் கணக்கிடுவது புரிதலையும் எண்கணிதத்தையும் பிரிக்கிறது. ஒரு இலக்கம் தவறினால் தவறு நடந்த வரியைச் சரியாகக் கண்டுபிடிக்கலாம், முழுக் கணக்கையும் மீண்டும் செய்ய வேண்டியதில்லை. சரிபார்ப்புப் படி அலங்காரம் அல்ல; தலைகீழாகக் கணக்கிட்டு அல்லது பகுதிகளைக் கூட்டி விடை அசல் கேள்விக்குப் பொருந்துகிறது என்பதை நிரூபிக்கிறீர்கள். அன்றாடக் கொள்முதல், பில்கள், பட்ஜெட்டில் இதே வரிசை மிகப் பாதுகாப்பானது, ஏனெனில் ஒவ்வொரு படியின் பொருளும் தெளிவாக இருக்கும், ரூபாயும் பைசாவும் கலக்காது.",
 table="| நிலை | செய்ய வேண்டியது |\n|---|---|\n| சூத்திரம் | தொடர்பைக் குறியீடுகளில் எழுதுங்கள் |\n| பிரதியீடு | குறியீடுகளுக்குப் பதில் கொடுக்கப்பட்ட எண்களை வையுங்கள் |\n| கணக்கு | ஒரு வரியில் ஒரு செயல் |\n| சரிபார்ப்பு | தலைகீழாகக் கணக்கிட்டுச் சரிபாருங்கள் |",
 mistakes="பொதுவான தவறுகள்: சதவீதத்தைத் தவறான அடிப்படையில் போடுவது, நடுப் படிகளில் முன்கூட்டியே வட்டமிடுவது, அலகுகளைக் கலப்பது, விடை சரியாகத் தெரிகிறது என்று சரிபார்ப்பை விடுவது. இறுதி வரி வரை முழுத் துல்லியத்தை வைத்து, பின் பணத்தை அருகிலுள்ள ரூபாய்க்கு வட்டமிடுங்கள். பயிற்சிக்காக இதே கேள்வியைப் புதிய எண்களுடன் நீங்களே தீர்த்து ஒவ்வொரு படியையும் சத்தமாக விளக்குங்கள்; அப்போது விடை மட்டுமல்ல, முறையும் நினைவில் இருக்கும்.",
 final="இறுதி விடை: மொத்தச் செலவு ₹{tot:,}, மீதிப் பணம் ₹{ch:,}.")
LOCAL["bn"] = dict(q="{city}তে {name} প্রতিটি ₹{p1} দরে {q1}টি বই ও প্রতিটি ₹{p2} দরে {q2}টি কলম কিনে ₹{pay:,} দিলেন। প্রতিটি ধাপ ব্যাখ্যা করে মোট খরচ ও ফেরত টাকা বলুন।",
 intro="প্রতিটি সংখ্যা স্পষ্টভাবে বোঝা যায় এমনভাবে ধাপে ধাপে সমাধান করি।",
 steps=["সূত্র: মোট খরচ = প্রতিটি জিনিসের জন্য (পরিমাণ × দাম), তারপর দুটি যোগ করুন।","বই: {q1} × ₹{p1} = ₹{t1:,}.","কলম: {q2} × ₹{p2} = ₹{t2:,}.","যোগ করুন: ₹{t1:,} + ₹{t2:,} = ₹{tot:,}.","ফেরত টাকার সূত্র: দেওয়া টাকা − মোট খরচ = ₹{pay:,} − ₹{tot:,} = ₹{ch:,}.","যাচাই: মোট খরচ + ফেরত টাকা = ₹{tot:,} + ₹{ch:,} = ₹{pay:,}, দেওয়া টাকার সমান।"],
 why="এই পদ্ধতি কেন সঠিক: প্রথমে সূত্র লেখা, তারপর সংখ্যা বসানো, শেষে হিসাব করা বোঝাপড়া ও পাটিগণিতকে আলাদা রাখে। কোনো অঙ্ক ভুল হলে ভুলের লাইনটি ঠিক খুঁজে পাওয়া যায়, পুরো হিসাব আবার করতে হয় না। যাচাইয়ের ধাপ সাজসজ্জা নয়; উল্টো হিসাব করে বা অংশগুলো যোগ করে প্রমাণ করেন উত্তরটি মূল প্রশ্নের সঙ্গে মেলে। দৈনন্দিন কেনাকাটা, বিল ও বাজেটে এই ক্রমই সবচেয়ে নিরাপদ, কারণ প্রতিটি ধাপের অর্থ স্পষ্ট থাকে এবং টাকা ও পয়সা মিশে যায় না।",
 table="| ধাপ | কী করবেন |\n|---|---|\n| সূত্র | সম্পর্কটি প্রতীকে লিখুন |\n| প্রতিস্থাপন | প্রতীকের জায়গায় দেওয়া সংখ্যা বসান |\n| হিসাব | এক লাইনে একটি ক্রিয়া |\n| যাচাই | উল্টো হিসাব করে যাচাই করুন |",
 mistakes="সাধারণ ভুল: শতকরা ভুল ভিত্তির ওপর প্রয়োগ করা, মাঝের ধাপে আগেই রাউন্ড করা, একক মেশানো এবং উত্তর ঠিক মনে হওয়ায় যাচাই বাদ দেওয়া। শেষ লাইন পর্যন্ত পূর্ণ নির্ভুলতা রাখুন, তারপর টাকাকে কাছের টাকায় রাউন্ড করুন। অনুশীলনের জন্য একই প্রশ্ন নতুন সংখ্যা দিয়ে নিজে সমাধান করে প্রতিটি ধাপ জোরে ব্যাখ্যা করুন; তাতে শুধু উত্তর নয়, পদ্ধতিও মনে থাকে।",
 final="চূড়ান্ত উত্তর: মোট খরচ ₹{tot:,}, ফেরত টাকা ₹{ch:,}.")
LOCAL["mr"] = dict(q="{city}मध्ये {name} प्रत्येकी ₹{p1} दराने {q1} पुस्तके व प्रत्येकी ₹{p2} दराने {q2} पेन घेऊन ₹{pay:,} दिले. प्रत्येक पायरी स्पष्ट करून एकूण खर्च व उरलेले पैसे सांगा.",
 intro="प्रत्येक संख्या स्पष्ट समजेल अशा प्रकारे पायरी-पायरीने सोडवूया.",
 steps=["सूत्र: एकूण खर्च = प्रत्येक वस्तूसाठी (प्रमाण × किंमत), मग दोन्ही मिळवा.","पुस्तके: {q1} × ₹{p1} = ₹{t1:,}.","पेन: {q2} × ₹{p2} = ₹{t2:,}.","मिळवा: ₹{t1:,} + ₹{t2:,} = ₹{tot:,}.","उरलेल्या पैशांचे सूत्र: दिलेले पैसे − एकूण खर्च = ₹{pay:,} − ₹{tot:,} = ₹{ch:,}.","तपासणी: एकूण खर्च + उरलेले पैसे = ₹{tot:,} + ₹{ch:,} = ₹{pay:,}, दिलेल्या रकमेइतके."],
 why="ही पद्धत का बरोबर आहे: आधी सूत्र लिहिणे, मग संख्या घालणे आणि शेवटी गणना करणे यामुळे समज व अंकगणित वेगळे राहतात. एखादा अंक चुकला तर चूक झालेली ओळ नेमकी सापडते, संपूर्ण गणना पुन्हा करावी लागत नाही. तपासणीची पायरी सजावट नाही; उलटी गणना करून किंवा भाग मिळवून उत्तर मूळ प्रश्नाशी जुळते हे सिद्ध करता. रोजची खरेदी, बिले व बजेटमध्ये हाच क्रम सर्वात सुरक्षित आहे, कारण प्रत्येक पायरीचा अर्थ स्पष्ट राहतो आणि रुपये व पैसे मिसळत नाहीत.",
 table="| टप्पा | काय करावे |\n|---|---|\n| सूत्र | संबंध चिन्हांत लिहा |\n| प्रतिस्थापन | चिन्हांच्या जागी दिलेल्या संख्या घाला |\n| गणना | एका ओळीत एकच क्रिया |\n| तपासणी | उलटी गणना करून तपासा |",
 mistakes="सामान्य चुका: टक्केवारी चुकीच्या आधारावर लावणे, मधल्या पायऱ्यांत लवकर पूर्णांकन करणे, एकके मिसळणे आणि उत्तर बरोबर वाटल्याने तपासणी सोडणे. शेवटच्या ओळीपर्यंत पूर्ण अचूकता ठेवा, मग पैसे जवळच्या रुपयाला पूर्णांकित करा. सरावासाठी हाच प्रश्न नवीन संख्यांसह स्वतः सोडवून प्रत्येक पायरी मोठ्याने स्पष्ट करा; त्यामुळे फक्त उत्तर नव्हे, पद्धतही लक्षात राहते.",
 final="अंतिम उत्तर: एकूण खर्च ₹{tot:,}, उरलेले पैसे ₹{ch:,}.")
LOCAL["kn"] = dict(q="{city}ಯಲ್ಲಿ {name} ಒಂದಕ್ಕೆ ₹{p1} ದರದಲ್ಲಿ {q1} ಪುಸ್ತಕಗಳು, ಒಂದಕ್ಕೆ ₹{p2} ದರದಲ್ಲಿ {q2} ಪೆನ್ನುಗಳನ್ನು ಕೊಂಡು ₹{pay:,} ಕೊಟ್ಟರು. ಪ್ರತಿ ಹಂತವನ್ನು ವಿವರಿಸಿ ಒಟ್ಟು ಖರ್ಚು, ಉಳಿದ ಹಣ ಹೇಳಿ.",
 intro="ಪ್ರತಿ ಸಂಖ್ಯೆ ಸ್ಪಷ್ಟವಾಗಿ ಅರ್ಥವಾಗುವಂತೆ ಹಂತಹಂತವಾಗಿ ಪರಿಹರಿಸೋಣ.",
 steps=["ಸೂತ್ರ: ಒಟ್ಟು ಖರ್ಚು = ಪ್ರತಿ ವಸ್ತುವಿಗೆ (ಪ್ರಮಾಣ × ಬೆಲೆ), ನಂತರ ಎರಡನ್ನೂ ಕೂಡಿಸಿ.","ಪುಸ್ತಕಗಳು: {q1} × ₹{p1} = ₹{t1:,}.","ಪೆನ್ನುಗಳು: {q2} × ₹{p2} = ₹{t2:,}.","ಕೂಡಿಸಿ: ₹{t1:,} + ₹{t2:,} = ₹{tot:,}.","ಉಳಿದ ಹಣದ ಸೂತ್ರ: ಕೊಟ್ಟ ಹಣ − ಒಟ್ಟು ಖರ್ಚು = ₹{pay:,} − ₹{tot:,} = ₹{ch:,}.","ಪರಿಶೀಲನೆ: ಒಟ್ಟು ಖರ್ಚು + ಉಳಿದ ಹಣ = ₹{tot:,} + ₹{ch:,} = ₹{pay:,}, ಕೊಟ್ಟ ಮೊತ್ತಕ್ಕೆ ಸಮ."],
 why="ಈ ವಿಧಾನ ಏಕೆ ಸರಿ: ಮೊದಲು ಸೂತ್ರ ಬರೆಯುವುದು, ನಂತರ ಸಂಖ್ಯೆಗಳನ್ನು ಹಾಕುವುದು, ಕೊನೆಯಲ್ಲಿ ಲೆಕ್ಕಿಸುವುದು ಅರಿವು ಮತ್ತು ಅಂಕಗಣಿತವನ್ನು ಬೇರ್ಪಡಿಸುತ್ತದೆ. ಯಾವುದೇ ಅಂಕೆ ತಪ್ಪಿದರೆ ತಪ್ಪಾದ ಸಾಲನ್ನು ನಿಖರವಾಗಿ ಕಂಡುಹಿಡಿಯಬಹುದು, ಇಡೀ ಲೆಕ್ಕವನ್ನು ಮತ್ತೆ ಮಾಡಬೇಕಾಗಿಲ್ಲ. ಪರಿಶೀಲನೆಯ ಹಂತ ಅಲಂಕಾರವಲ್ಲ; ಹಿಂದಕ್ಕೆ ಲೆಕ್ಕಿಸಿ ಅಥವಾ ಭಾಗಗಳನ್ನು ಕೂಡಿಸಿ ಉತ್ತರ ಮೂಲ ಪ್ರಶ್ನೆಗೆ ಹೊಂದುತ್ತದೆ ಎಂದು ಸಾಬೀತುಪಡಿಸುತ್ತೀರಿ. ದಿನನಿತ್ಯದ ಖರೀದಿ, ಬಿಲ್‌ಗಳು, ಬಜೆಟ್‌ನಲ್ಲಿ ಇದೇ ಕ್ರಮ ಅತ್ಯಂತ ಸುರಕ್ಷಿತ, ಏಕೆಂದರೆ ಪ್ರತಿ ಹಂತದ ಅರ್ಥ ಸ್ಪಷ್ಟವಾಗಿರುತ್ತದೆ, ರೂಪಾಯಿ ಪೈಸೆ ಬೆರೆಯುವುದಿಲ್ಲ.",
 table="| ಹಂತ | ಏನು ಮಾಡಬೇಕು |\n|---|---|\n| ಸೂತ್ರ | ಸಂಬಂಧವನ್ನು ಚಿಹ್ನೆಗಳಲ್ಲಿ ಬರೆಯಿರಿ |\n| ಬದಲಾವಣೆ | ಚಿಹ್ನೆಗಳ ಬದಲು ಕೊಟ್ಟ ಸಂಖ್ಯೆಗಳನ್ನು ಹಾಕಿ |\n| ಲೆಕ್ಕ | ಒಂದು ಸಾಲಿನಲ್ಲಿ ಒಂದು ಕ್ರಿಯೆ |\n| ಪರಿಶೀಲನೆ | ಹಿಂದಕ್ಕೆ ಲೆಕ್ಕಿಸಿ ಪರಿಶೀಲಿಸಿ |",
 mistakes="ಸಾಮಾನ್ಯ ತಪ್ಪುಗಳು: ಶೇಕಡಾವನ್ನು ತಪ್ಪು ಆಧಾರದ ಮೇಲೆ ಹಾಕುವುದು, ಮಧ್ಯದ ಹಂತಗಳಲ್ಲಿ ಬೇಗ ರೌಂಡ್ ಮಾಡುವುದು, ಘಟಕಗಳನ್ನು ಬೆರೆಸುವುದು ಮತ್ತು ಉತ್ತರ ಸರಿ ಎನಿಸಿದ ಕಾರಣ ಪರಿಶೀಲನೆ ಬಿಡುವುದು. ಕೊನೆಯ ಸಾಲಿನವರೆಗೆ ಪೂರ್ಣ ನಿಖರತೆ ಇಟ್ಟು, ನಂತರ ಹಣವನ್ನು ಹತ್ತಿರದ ರೂಪಾಯಿಗೆ ರೌಂಡ್ ಮಾಡಿ. ಅಭ್ಯಾಸಕ್ಕಾಗಿ ಇದೇ ಪ್ರಶ್ನೆಯನ್ನು ಹೊಸ ಸಂಖ್ಯೆಗಳೊಂದಿಗೆ ನೀವೇ ಪರಿಹರಿಸಿ ಪ್ರತಿ ಹಂತವನ್ನು ಜೋರಾಗಿ ವಿವರಿಸಿ; ಆಗ ಉತ್ತರ ಮಾತ್ರವಲ್ಲ, ವಿಧಾನವೂ ನೆನಪಿನಲ್ಲಿರುತ್ತದೆ.",
 final="ಅಂತಿಮ ಉತ್ತರ: ಒಟ್ಟು ಖರ್ಚು ₹{tot:,}, ಉಳಿದ ಹಣ ₹{ch:,}.")
LOCAL["ml"] = dict(q="{city}യിൽ {name} ഒന്നിന് ₹{p1} നിരക്കിൽ {q1} പുസ്തകങ്ങളും ഒന്നിന് ₹{p2} നിരക്കിൽ {q2} പേനകളും വാങ്ങി ₹{pay:,} കൊടുത്തു. ഓരോ ഘട്ടവും വിശദീകരിച്ച് ആകെ ചെലവും ബാക്കി പണവും പറയുക.",
 intro="ഓരോ സംഖ്യയും വ്യക്തമായി മനസ്സിലാകുന്ന രീതിയിൽ ഘട്ടം ഘട്ടമായി പരിഹരിക്കാം.",
 steps=["സൂത്രവാക്യം: ആകെ ചെലവ് = ഓരോ വസ്തുവിനും (അളവ് × വില), പിന്നെ രണ്ടും കൂട്ടുക.","പുസ്തകങ്ങൾ: {q1} × ₹{p1} = ₹{t1:,}.","പേനകൾ: {q2} × ₹{p2} = ₹{t2:,}.","കൂട്ടുക: ₹{t1:,} + ₹{t2:,} = ₹{tot:,}.","ബാക്കി പണത്തിന്റെ സൂത്രവാക്യം: കൊടുത്ത പണം − ആകെ ചെലവ് = ₹{pay:,} − ₹{tot:,} = ₹{ch:,}.","പരിശോധന: ആകെ ചെലവ് + ബാക്കി പണം = ₹{tot:,} + ₹{ch:,} = ₹{pay:,}, കൊടുത്ത തുകയ്ക്ക് തുല്യം."],
 why="ഈ രീതി എന്തുകൊണ്ട് ശരിയാണ്: ആദ്യം സൂത്രവാക്യം എഴുതുന്നതും പിന്നെ സംഖ്യകൾ വയ്ക്കുന്നതും അവസാനം കണക്കാക്കുന്നതും ധാരണയെയും അങ്കഗണിതത്തെയും വേർതിരിക്കുന്നു. ഒരു അക്കം തെറ്റിയാൽ തെറ്റ് സംഭവിച്ച വരി കൃത്യമായി കണ്ടെത്താം, മുഴുവൻ കണക്കും വീണ്ടും ചെയ്യേണ്ടതില്ല. പരിശോധനാ ഘട്ടം അലങ്കാരമല്ല; തിരികെ കണക്കാക്കിയോ ഭാഗങ്ങൾ കൂട്ടിയോ ഉത്തരം യഥാർത്ഥ ചോദ്യത്തോട് ചേരുന്നുവെന്ന് തെളിയിക്കുന്നു. ദൈനംദിന വാങ്ങലുകൾ, ബില്ലുകൾ, ബജറ്റ് എന്നിവയിൽ ഇതേ ക്രമമാണ് ഏറ്റവും സുരക്ഷിതം, കാരണം ഓരോ ഘട്ടത്തിന്റെയും അർത്ഥം വ്യക്തമായിരിക്കും, രൂപയും പൈസയും കലരില്ല.",
 table="| ഘട്ടം | ചെയ്യേണ്ടത് |\n|---|---|\n| സൂത്രവാക്യം | ബന്ധം ചിഹ്നങ്ങളിൽ എഴുതുക |\n| പ്രതിസ്ഥാപനം | ചിഹ്നങ്ങൾക്ക് പകരം നൽകിയ സംഖ്യകൾ വയ്ക്കുക |\n| കണക്കുകൂട്ടൽ | ഒരു വരിയിൽ ഒരു പ്രവർത്തനം |\n| പരിശോധന | തിരികെ കണക്കാക്കി പരിശോധിക്കുക |",
 mistakes="സാധാരണ തെറ്റുകൾ: ശതമാനം തെറ്റായ അടിസ്ഥാനത്തിൽ പ്രയോഗിക്കുന്നത്, ഇടയിലുള്ള ഘട്ടങ്ങളിൽ നേരത്തെ റൗണ്ട് ചെയ്യുന്നത്, യൂണിറ്റുകൾ കലർത്തുന്നത്, ഉത്തരം ശരിയാണെന്ന് തോന്നിയതിനാൽ പരിശോധന ഒഴിവാക്കുന്നത്. അവസാന വരി വരെ പൂർണ്ണ കൃത്യത സൂക്ഷിച്ച് പിന്നെ പണം അടുത്ത രൂപയിലേക്ക് റൗണ്ട് ചെയ്യുക. പരിശീലനത്തിനായി ഇതേ ചോദ്യം പുതിയ സംഖ്യകളോടെ സ്വയം പരിഹരിച്ച് ഓരോ ഘട്ടവും ഉച്ചത്തിൽ വിശദീകരിക്കുക; അപ്പോൾ ഉത്തരം മാത്രമല്ല, രീതിയും ഓർമ്മയിൽ നിൽക്കും.",
 final="അന്തിമ ഉത്തരം: ആകെ ചെലവ് ₹{tot:,}, ബാക്കി പണം ₹{ch:,}.")

def local_row(rng, lang, name, city):
    L = LOCAL[lang]
    q1,q2 = rng.randint(2,18), rng.randint(2,15)
    p1,p2 = rng.randint(25,450), rng.randint(20,350)
    t1,t2 = q1*p1, q2*p2; tot=t1+t2
    pay = ((tot//500)+1)*500; ch=pay-tot
    v = dict(name=name,city=city,q1=q1,q2=q2,p1=p1,p2=p2,t1=t1,t2=t2,tot=tot,pay=pay,ch=ch)
    user = L["q"].format(**v)
    body = (L["intro"]+"\n\n"+"\n".join(f"{j+1}. {s.format(**v)}" for j,s in enumerate(L["steps"]))
            +"\n\n"+L["why"]+"\n\n"+L["table"]+"\n\n"+L["mistakes"]+"\n\n**"+L["final"].format(**v)+"**")
    return row("math_practice",lang,user,body,["detailed","step_by_step","math","native_script"])

LANG_PLAN = [("en",30000),("hi",3500),("te",3000),("de",3000),("ta",1100),
             ("bn",1100),("mr",1100),("kn",800),("ml",844)]
assert sum(n for _,n in LANG_PLAN)==DETAILED_TOTAL

def generate():
    rng = random.Random(6006)
    rows=[]; seen=set()
    # English: alternate topic explanations and step-by-step math/finance
    made=0; i=0
    while made < 30000:
        name, city = rng.choice(NAMES), rng.choice(CITIES)
        if made % 2 == 0:
            topic = TOPICS[(made//2) % len(TOPICS)]
            a = rng.randint(20,400); b = rng.randint(1,a-1)
            user, ans = english_answer(rng, topic, name, city, a, b)
            r = row(topic[0],"en",user,ans,["detailed","steps","example","table"])
        else:
            r = math_row(rng, made, name, city)
            user, ans = r["messages"][1]["content"], r["messages"][2]["content"]
        if user in seen or not (150 <= wc(ans) <= 350):
            i+=1; continue
        seen.add(user); rows.append(r); made+=1
    for lang,count in LANG_PLAN[1:]:
        made=0
        while made < count:
            r = local_row(rng, lang, rng.choice(NAMES), rng.choice(CITIES))
            user, ans = r["messages"][1]["content"], r["messages"][2]["content"]
            if user in seen or not (150 <= wc(ans) <= 350):
                continue
            seen.add(user); rows.append(r); made+=1
    rng.shuffle(rows)
    # every 10th row -> held-out (4,444), rest train (40,000)
    held = rows[9::10]; train = [r for j,r in enumerate(rows) if j%10!=9]
    assert len(train)==40000 and len(held)==4444, (len(train),len(held))
    return train, held

def load(p): return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
def dump(p, rows):
    p.write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(rows):
    lens=[wc(m["content"]) for r in rows for m in r["messages"] if m["role"]=="assistant"]
    return {"assistant_messages":len(lens),"median_words":statistics.median(lens),
            "mean_words":round(statistics.mean(lens),1),
            "p90_words":sorted(lens)[int(.9*len(lens))],
            "min_words":min(lens),"max_words":max(lens)}

def main():
    orig_train, orig_held = load(SRC/"train.jsonl"), load(SRC/"eval_heldout.jsonl")
    det_train, det_held = generate()
    # leakage checks vs original + within detailed
    orig_prompts={r["messages"][1]["content"] for r in orig_train+orig_held}
    det_prompts=[r["messages"][1]["content"] for r in det_train+det_held]
    assert len(det_prompts)==len(set(det_prompts)), "duplicate detailed prompts"
    assert not (set(det_prompts)&orig_prompts), "detailed prompts overlap original"
    assert not ({r["messages"][1]["content"] for r in det_train}
                & {r["messages"][1]["content"] for r in det_held}), "train/eval leakage"
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT/"detailed_train.jsonl", det_train)
    dump(OUT/"detailed_eval_heldout.jsonl", det_held)
    dump(OUT/"train.jsonl", orig_train+det_train)
    dump(OUT/"eval_heldout.jsonl", orig_held+det_held)
    manifest={
      "name":"knov-scratch-sft-detailed","version":"0.6.0","seed":6006,
      "provenance":"v0.5 templated_authored_seed rows preserved unchanged + v0.6 templated_authored_detailed_seed rows; authored/computed only, no teacher model, no user data, no scraped text",
      "original_train_rows":len(orig_train),"original_eval_rows":len(orig_held),
      "detailed_train_rows":len(det_train),"detailed_eval_rows":len(det_held),
      "train_rows":len(orig_train)+len(det_train),
      "eval_heldout_rows":len(orig_held)+len(det_held),
      "detailed_answer_words":stats(det_train+det_held),
      "combined_train_answer_words":stats(orig_train+det_train),
      "detailed_train_by_category":dict(Counter(r["category"] for r in det_train)),
      "detailed_eval_by_category":dict(Counter(r["category"] for r in det_held)),
      "detailed_train_by_language":dict(Counter(r["language"] for r in det_train)),
      "detailed_eval_by_language":dict(Counter(r["language"] for r in det_held)),
      "train_by_category":dict(Counter(r["category"] for r in orig_train+det_train)),
      "train_by_language":dict(Counter(r["language"] for r in orig_train+det_train)),
      "math_step_by_step":"all new math/reasoning/finance rows: numbered formula, substitution, calculation, check, final answer",
      "sha256_detailed_train":sha(OUT/"detailed_train.jsonl"),
      "sha256_detailed_eval":sha(OUT/"detailed_eval_heldout.jsonl"),
      "sha256_train":sha(OUT/"train.jsonl"),"sha256_eval":sha(OUT/"eval_heldout.jsonl"),
    }
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:manifest[k] for k in
      ["train_rows","eval_heldout_rows","detailed_train_rows","detailed_eval_rows",
       "detailed_answer_words","combined_train_answer_words",
       "detailed_train_by_language","detailed_train_by_category"]},
      indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
