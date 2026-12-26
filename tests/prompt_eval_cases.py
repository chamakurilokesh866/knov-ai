"""100-prompt understanding eval set (v15.6).

Each case: prompt, expected intent(s), optional history/uploads,
optional instruction checks (rag.instructions fields), optional
backend-tool / task-flow expectation.  Used by
tests/test_v156_prompt_understanding.py and the eval report runner.
"""

H = [
    {"role": "user", "content": "Explain photosynthesis"},
    {"role": "assistant", "content": "Plants make food from sunlight, water and CO2."},
]
H_CODE = [
    {"role": "user", "content": "Write a Python function to add two numbers"},
    {"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
]

# category, prompt, intents, extra
CASES = [
    # --- greeting / smalltalk (10) ---
    ("greeting", "hi", {"greeting"}, {}),
    ("greeting", "hello, how are you?", {"greeting", "conversation"}, {}),
    ("greeting", "hi, explain photosynthesis in simple words", {"document", "general"}, {}),
    ("greeting", "hello! write a python function to reverse a string", {"coding"}, {}),
    ("greeting", "thanks", {"thanks"}, {}),
    ("greeting", "thanks, now explain gravity", {"document", "general"}, {}),
    ("greeting", "good morning, what is the capital of France?", {"document", "general"}, {}),
    ("greeting", "who are you?", {"help"}, {}),
    ("greeting", "help me write a leave application for tomorrow", {"creative", "writing"}, {}),
    ("greeting", "help", {"help"}, {}),
    # --- format / length / language instructions (20) ---
    ("format", "Explain UPI in a table", {"document", "general"}, {"ins": {"format": "table"}}),
    ("format", "Give 5 tips to save money as bullet points", {"document", "general", "conversation"}, {"ins": {"format": "bullets", "count": 5}}),
    ("format", "Explain gravity in one sentence", {"document", "general"}, {"ins": {"length": "short", "sentences": 1}}),
    ("format", "Explain gravity in detail with examples", {"document", "general"}, {"ins": {"length": "detailed"}}),
    ("format", "Answer only in JSON: capital of India and its population", {"document", "general"}, {"ins": {"format": "json", "only": True}}),
    ("format", "Explain photosynthesis, no headings please", {"document", "general"}, {"ins": {"no_headings": True}}),
    ("format", "Compare petrol and electric cars, pros and cons", {"document", "general", "research"}, {"ins": {"format": "pros_cons"}}),
    ("format", "How to make tea, step by step", {"document", "general"}, {"ins": {"format": "steps"}}),
    ("format", "Explain AI in 50 words", {"document", "general"}, {"ins": {"words": 50}}),
    ("format", "Explain AI in Telugu", {"document", "general", "language"}, {"lang": "te"}),
    ("format", "Explain AI in Hindi, in simple words", {"document", "general", "language"}, {"lang": "hi", "ins": {"tone": "simple"}}),
    ("format", "Answer in German: what is photosynthesis?", {"document", "general", "language"}, {"lang": "de"}),
    ("format", "Give a short answer: what is gravity?", {"document", "general"}, {"ins": {"length": "short"}}),
    ("format", "Explain black holes like I am 10 years old", {"document", "general"}, {"ins": {"audience": "child"}}),
    ("format", "Write a formal email to my professor asking for leave", {"creative", "writing"}, {"ins": {"tone": "formal"}}),
    ("format", "Explain GST without examples", {"document", "general"}, {"ins": {"no_examples": True}}),
    ("format", "List 3 benefits of exercise, numbered list only", {"document", "general"}, {"ins": {"format": "numbered", "count": 3}}),
    ("format", "Explain monsoon in 3 lines", {"document", "general"}, {"ins": {"lines": 3}}),
    ("format", "Don't use a table, explain UPI in paragraphs", {"document", "general"}, {"ins": {"no_table": True}}),
    ("format", "Explain inflation with a real-life example and a table", {"document", "general"}, {"ins": {"format": "table"}}),
    # --- task requests (10) ---
    ("task", "I need a PDF with my images", {"document", "general", "image"}, {"task": True}),
    ("task", "merge pdf", {"document", "general"}, {"task": True}),
    ("task", "convert this image to jpg", {"document", "general", "image"}, {"task": True}),
    ("task", "rotate pdf 90 degrees pages 1-3", {"document", "general"}, {"task": True}),
    ("task", "calculate 15% of 200", {"math", "document", "general"}, {"tool": "calc_"}),
    ("task", "calculate EMI for 500000 at 9% for 5 years", {"math", "document", "general"}, {"tool": "calc_"}),
    ("task", "extract text from this image OCR", {"document", "general", "image"}, {"task": True}),
    ("task", "compress this pdf", {"document", "general"}, {"task": True}),
    ("task", "make a QR code for https://example.com", {"document", "general"}, {"tool": "qr"}),
    ("task", "convert csv to json", {"document", "general", "coding"}, {"task": True}),
    # --- coding (12) ---
    ("coding", "Write a Python function to check prime numbers", {"coding"}, {}),
    ("coding", "how to reverse a string in python", {"coding"}, {}),
    ("coding", "python program to print fibonacci series", {"coding"}, {}),
    ("coding", "SQL query to count users per city", {"coding"}, {}),
    ("coding", "fix this code: def add(a,b) return a+b", {"coding"}, {}),
    ("coding", "why does my code give IndexError: list index out of range", {"coding"}, {}),
    ("coding", "convert this javascript to python: const x = [1,2].map(n => n*2)", {"coding"}, {}),
    ("coding", "explain this code: print([x*x for x in range(5)])", {"coding"}, {}),
    ("coding", "What is Python?", {"document", "general"}, {}),
    ("coding", "write code only, no explanation: sort a list in python", {"coding"}, {"ins": {"format": "code_only"}}),
    ("coding", "regex for Indian mobile number", {"coding"}, {}),
    ("coding", "debug my java program, NullPointerException at line 10", {"coding"}, {}),
    # --- math (10) ---
    ("math", "What is 25 * 16?", {"math"}, {}),
    ("math", "A shopkeeper buys 12 pens at 15 rupees each and sells them at 20 each. Profit?", {"math"}, {}),
    ("math", "Solve x + 5 = 12, step by step", {"math"}, {"ins": {"format": "steps"}}),
    ("math", "15% of 200 is how much", {"math"}, {}),
    ("math", "If a train travels 240 km in 4 hours, what is its speed?", {"math"}, {}),
    ("math", "What is the square root of 144?", {"math"}, {}),
    ("math", "Compare 3/4 and 5/8, which is bigger?", {"math"}, {}),
    ("math", "EMI for 10 lakh loan at 8.5% for 20 years, explain each step", {"math"}, {}),
    ("math", "What is pi?", {"document", "general", "math"}, {}),
    ("math", "Add 456 and 789 and show the calculation", {"math"}, {}),
    # --- documents (8) ---
    ("document", "Summarise my CV", {"cv"}, {"needs_upload": True}),
    ("document", "How do I write a good CV?", {"cv", "document", "general"}, {"needs_upload": False}),
    ("document", "Summarise this document", {"cv", "document"}, {"uploads": True}),
    ("document", "What skills are in my uploaded resume?", {"cv", "document"}, {"uploads": True}),
    ("document", "According to the document, what is the deadline?", {"document", "cv"}, {"doc_only": True}),
    ("document", "Summarise this text: The monsoon brings rain to India every year and helps farmers grow crops.", {"document", "general", "creative", "writing"}, {"needs_upload": False}),
    ("document", "Improve my CV tips for a data science job", {"cv", "document", "general"}, {"needs_upload": False}),
    ("document", "What does my document say about salary?", {"cv", "document"}, {"uploads": True, "doc_only": True}),
    # --- ambiguous (8) ---
    ("ambiguous", "make it better", {"clarify"}, {}),
    ("ambiguous", "do that", {"clarify"}, {}),
    ("ambiguous", "fix it", {"clarify"}, {}),
    ("ambiguous", "what about that one?", {"clarify"}, {}),
    ("ambiguous", "change it", {"clarify"}, {}),
    ("ambiguous", "explain", {"clarify"}, {}),
    ("ambiguous", "more", {"clarify"}, {}),
    ("ambiguous", "and then?", {"clarify", "conversation"}, {}),
    # --- corrections / multi-turn (12) ---
    ("multiturn", "make it shorter", {"follow_up", "conversation"}, {"history": H, "ins": {"length": "short"}}),
    ("multiturn", "now in Hindi", {"follow_up", "language", "conversation"}, {"history": H, "lang": "hi"}),
    ("multiturn", "give an example", {"follow_up", "conversation"}, {"history": H}),
    ("multiturn", "explain in a table", {"follow_up", "conversation"}, {"history": H, "ins": {"format": "table"}}),
    ("multiturn", "now make it faster", {"coding", "follow_up"}, {"history": H_CODE}),
    ("multiturn", "add error handling to it", {"coding", "follow_up"}, {"history": H_CODE}),
    ("multiturn", "no, I meant in Telugu", {"correction", "follow_up", "language"}, {"history": H, "lang": "te"}),
    ("multiturn", "that's wrong, the answer should be in German", {"correction", "follow_up", "language"}, {"history": H, "lang": "de"}),
    ("multiturn", "tell me more about it", {"follow_up", "conversation"}, {"history": H}),
    ("multiturn", "what about for kids?", {"follow_up", "conversation"}, {"history": H, "ins": {"audience": "child"}}),
    ("multiturn", "in 2 lines only", {"follow_up", "conversation"}, {"history": H, "ins": {"lines": 2}}),
    ("multiturn", "why?", {"follow_up", "conversation"}, {"history": H}),
    # --- general / conversation / creative / research / image (10) ---
    ("general", "What is electric current?", {"document", "general"}, {}),
    ("general", "What are the latest news about ISRO today?", {"research"}, {}),
    ("general", "Tell me a joke", {"conversation"}, {}),
    ("general", "I feel stressed about my exams", {"conversation"}, {}),
    ("general", "Write a short story about a robot in Hyderabad", {"creative"}, {}),
    ("general", "Generate an image of the Taj Mahal at sunrise", {"image_generate"}, {}),
    ("general", "Show me pictures of the Taj Mahal", {"image"}, {}),
    ("general", "Draw a cat wearing sunglasses", {"image_generate"}, {}),
    ("general", "What do you think about online learning?", {"conversation"}, {}),
    ("general", "Translate 'thank you' to Telugu", {"language"}, {}),
]

assert len(CASES) == 100, len(CASES)
