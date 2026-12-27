"""v15.8 research relevance: 20-prompt eval + user UPI example."""
import unittest
from unittest.mock import patch

from rag.ingest import Chunk
from rag.research_relevance import (filter_sources, score_source,
                                    synthesize, understand_query)
from rag.retrieval import HybridRetriever
from rag.web import RagWebApp, research_plan

# (prompt, [(relevant title, snippet)], [irrelevant titles])
EVAL = [
    ("research compare UPI alternatives in India",
     [("Unified Payments Interface",
       "Unified Payments Interface (UPI) is an Indian instant "
       "payment system developed by NPCI."),
      ("Immediate Payment Service",
       "Immediate Payment Service (IMPS) is an instant payment "
       "transfer system in India, an alternative to UPI."),
      ("RuPay",
       "RuPay is an Indian payment card system, an alternative "
       "payment option in India.")],
     ["Tripura", "Pride parade", "FGM-148 Javelin"]),
    ("compare WhatsApp alternatives for privacy",
     [("Signal (software)", "Signal is a private messaging app, "
       "an alternative to WhatsApp with encryption."),
      ("Telegram (software)", "Telegram is a messaging app "
       "compared with WhatsApp for privacy features."),
      ("WhatsApp", "WhatsApp is a messaging app with end to end "
       "encryption and privacy settings.")],
     ["History of India", "List of films"]),
    ("research ChatGPT vs Gemini for coding",
     [("ChatGPT", "ChatGPT is an AI chatbot used for coding help."),
      ("Gemini (chatbot)", "Gemini is a Google AI chatbot compared "
       "with ChatGPT for coding."),
      ("Claude (AI)", "Claude is an AI chatbot for coding tasks.")],
     ["Tripura", "Women in India"]),
    ("compare solar panels in India for home",
     [("Solar panel", "A solar panel converts sunlight to "
       "electricity for a home in India."),
      ("Photovoltaics", "Photovoltaics solar panels generate "
       "electricity for homes."),
      ("Solar power in India", "Solar power in India uses solar "
       "panels on home rooftops.")],
     ["History of India", "Pride parade"]),
    ("research electric vehicle charging in Berlin",
     [("Electric vehicle", "An electric vehicle uses battery "
       "charging stations in Berlin."),
      ("Charging station", "A charging station charges an "
       "electric vehicle battery."),
      ("Tesla, Inc.", "Tesla electric vehicle charging network "
       "includes Berlin stations.")],
     ["List of films", "Tripura"]),
    ("compare Python vs JavaScript for beginners",
     [("Python (programming language)", "Python is a programming "
       "language popular with beginners."),
      ("JavaScript", "JavaScript is a programming language for "
       "web beginners, compared with Python."),
      ("Programming language", "A programming language such as "
       "Python or JavaScript is used by beginners.")],
     ["Women in India", "FGM-148 Javelin"]),
    ("research rent prices in Berlin Germany",
     [("Berlin", "Berlin rent prices in Germany rose for "
       "apartments."),
      ("Housing in Germany", "Rent prices in Berlin Germany "
       "affect housing costs."),
      ("Rent control", "Rent control limits rent prices in "
       "Berlin.")],
     ["Tripura", "List of films"]),
    ("research German student visa requirements",
     [("Visa policy of Germany", "German student visa "
       "requirements include a residence permit."),
      ("Residence permit", "A residence permit is required "
       "after a German student visa."),
      ("Student visa", "A student visa for Germany has "
       "requirements for study.")],
     ["History of India", "Pride parade"]),
    ("compare cricket IPL teams in India",
     [("Indian Premier League", "The cricket IPL in India has "
       "teams competing each season."),
      ("Cricket in India", "Cricket in India includes the IPL "
       "teams tournament."),
      ("Mumbai Indians", "Mumbai Indians is a cricket IPL team "
       "in India.")],
     ["Women in India", "List of films"]),
    ("research AI jobs in Berlin for students",
     [("Artificial intelligence", "Artificial intelligence AI "
       "jobs in Berlin hire students."),
      ("Employment in Germany", "Jobs in Berlin for students "
       "include AI roles."),
      ("Machine learning", "Machine learning AI jobs in Berlin "
       "for students are growing.")],
     ["Tripura", "FGM-148 Javelin"]),
    ("compare startup funding options in India",
     [("Startup company", "A startup in India seeks funding "
       "options from investors."),
      ("Venture capital in India", "Venture capital funding "
       "for a startup in India."),
      ("Angel investor", "An angel investor provides startup "
       "funding in India.")],
     ["History of India", "Pride parade"]),
    ("research monsoon rainfall in India",
     [("Monsoon", "Monsoon rainfall in India arrives in summer."),
      ("Climate of India", "Monsoon rainfall shapes the climate "
       "of India."),
      ("Indian monsoon", "The Indian monsoon brings rainfall "
       "to India.")],
     ["List of films", "Women in India"]),
    ("compare diabetes diet foods",
     [("Diabetic diet", "A diabetes diet includes foods low in "
       "sugar."),
      ("Diabetes management", "Diabetes diet foods help manage "
       "blood sugar."),
      ("Glycemic index", "Glycemic index ranks diabetes diet "
       "foods.")],
     ["Tripura", "Pride parade"]),
    ("research best laptop for coding students",
     [("Laptop", "A laptop for coding students needs memory "
       "and a good keyboard."),
      ("MacBook Air", "MacBook Air is a laptop for coding "
       "students."),
      ("ThinkPad", "ThinkPad laptop models suit coding "
       "students.")],
     ["History of India", "List of films"]),
    ("compare 5G networks in India",
     [("5G", "5G networks in India provide fast mobile data."),
      ("Jio", "Jio 5G network coverage in India."),
      ("Airtel", "Airtel 5G networks operate in India.")],
     ["Women in India", "Tripura"]),
    ("research Delhi metro routes",
     [("Delhi Metro", "Delhi Metro routes connect stations "
       "across Delhi."),
      ("List of Delhi Metro stations", "Delhi Metro routes "
       "and stations list."),
      ("Rapid transit in India", "Delhi Metro is rapid transit "
       "with routes in Delhi.")],
     ["Pride parade", "FGM-148 Javelin"]),
    ("compare SIP mutual funds in India",
     [("Systematic investment plan", "A systematic investment "
       "plan SIP invests in mutual funds in India."),
      ("Mutual fund", "Mutual funds in India accept SIP "
       "investments."),
      ("Index fund", "An index mutual fund in India via SIP.")],
     ["History of India", "List of films"]),
    ("research water purifier types for home",
     [("Water purification", "Water purifier types for home "
       "include RO and UV."),
      ("Reverse osmosis", "Reverse osmosis water purifier for "
       "home use."),
      ("Water filter", "A water filter purifier type for home "
       "drinking water.")],
     ["Tripura", "Women in India"]),
    ("compare online education platforms in India",
     [("Online education", "Online education platforms in India "
       "offer courses."),
      ("E-learning", "E-learning online education platforms in "
       "India."),
      ("MOOC", "MOOC online education platforms used in India.")],
     ["Pride parade", "List of films"]),
    ("research Berlin public transport tickets",
     [("Public transport in Berlin", "Berlin public transport "
       "tickets cover U-Bahn and bus."),
      ("Berlin U-Bahn", "Berlin U-Bahn public transport "
       "tickets and routes."),
      ("Verkehrsverbund Berlin-Brandenburg",
       "Berlin public transport tickets are sold by VBB.")],
     ["History of India", "Tripura"]),
]

IRRELEVANT_SNIPPET = ("This page is about India, its history, "
                      "people and culture in general.")


def candidates(case):
    prompt, relevant, irrelevant = case
    out = [{"title": t, "url": f"https://en.wikipedia.org/wiki/{i}",
            "snippet": s, "source": "en.wikipedia.org"}
           for i, (t, s) in enumerate(relevant)]
    out += [{"title": t, "url": f"https://en.wikipedia.org/wiki/x{i}",
             "snippet": IRRELEVANT_SNIPPET,
             "source": "en.wikipedia.org"}
            for i, t in enumerate(irrelevant)]
    return out


class ResearchRelevanceEval(unittest.TestCase):
    def test_20_prompt_eval_precision(self):
        total_kept = total_relevant_kept = 0
        for case in EVAL:
            prompt, relevant, irrelevant = case
            info = understand_query(prompt)
            kept = filter_sources(info, candidates(case))
            titles = [k["title"] for k in kept]
            with self.subTest(prompt=prompt):
                for bad in irrelevant:
                    self.assertNotIn(bad, titles)
                self.assertGreaterEqual(
                    len([t for t in titles
                         if t in [r[0] for r in relevant]]), 2)
                answer = synthesize(info, kept)
                self.assertIn("[1]", answer)
                for bad in irrelevant:
                    self.assertNotIn(bad, answer)
            total_kept += len(kept)
            total_relevant_kept += len(
                [t for t in titles if t in [r[0] for r in relevant]])
        precision = total_relevant_kept / total_kept
        self.assertGreaterEqual(precision, 0.9)

    def test_user_upi_example_no_dump(self):
        info = understand_query(
            "research compare UPI alternatives in India")
        self.assertEqual(info.intent, "alternatives")
        self.assertIn("IMPS instant payment India", info.subqueries)
        kept = filter_sources(info, candidates(EVAL[0]))
        answer = synthesize(info, kept)
        self.assertIn("| Rank |", answer)
        self.assertIn("Immediate Payment Service", answer)
        self.assertNotIn("Tripura", answer)
        self.assertNotIn("Based on 12 websites", answer)

    def test_plan_no_duplicated_command(self):
        plan = research_plan(
            "research compare UPI alternatives in India")
        self.assertNotIn("research research", plan)
        self.assertNotIn("compare compare", plan)
        self.assertIn("UPI alternatives in India", plan)

    def test_insufficient_evidence_honest(self):
        info = understand_query("research compare UPI alternatives "
                                "in India")
        kept = filter_sources(info, candidates(EVAL[0])[3:])
        self.assertEqual(kept, [])
        answer = synthesize(info, kept)
        self.assertIn("don't have enough relevant evidence", answer)

    def test_dedupe_and_domain_cap(self):
        info = understand_query("research UPI India")
        src = {"title": "UPI India payments",
               "url": "https://a.example.com/upi",
               "snippet": "UPI payment system in India.",
               "source": "a.example.com"}
        kept = filter_sources(info, [src, dict(src), dict(src)])
        self.assertEqual(len(kept), 1)

    def test_web_pipeline_filters_irrelevant(self):
        chunks = [Chunk("c1", "india.md", "India", "UPI",
                        "UPI is an instant payment system in India.",
                        0, {})]
        app = RagWebApp(HybridRetriever(chunks))
        with patch("rag.web.search_sources",
                   side_effect=lambda q, **kw: candidates(EVAL[0])), \
                patch("rag.web.perplexity_config", return_value=None), \
                patch("rag.web.env_llm_config", return_value=None):
            events = list(app.ask_stream({
                "question": "research compare UPI alternatives "
                            "in India",
                "model": "researchmind-1b", "images": False}))
        done = [e["data"] for e in events if e["event"] == "done"][0]
        self.assertNotIn("Tripura", done["answer"])
        self.assertNotIn("Javelin", done["answer"])
        self.assertIn("| Rank |", done["answer"])
        titles = [s["title"] for s in done["research_sources"]]
        self.assertNotIn("Tripura", titles)
        self.assertEqual(done["research_source_count"], len(titles))


if __name__ == "__main__":
    unittest.main()
