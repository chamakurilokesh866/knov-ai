import 'dart:convert';

class ChatImage {
  ChatImage({
    required this.url,
    this.title = '',
    this.generated = false,
    this.credit = '',
  });
  final String url; // https URL or data:<mime>;base64,... URI
  final String title;
  final bool generated;
  final String credit;

  bool get isDataUri => url.startsWith('data:');
  List<int>? get bytes {
    if (!isDataUri) return null;
    final comma = url.indexOf(',');
    if (comma < 0) return null;
    try {
      return base64Decode(url.substring(comma + 1));
    } catch (_) {
      return null;
    }
  }

  Map<String, dynamic> toJson() => {
    'url': url,
    'title': title,
    'generated': generated,
    'credit': credit,
  };
  factory ChatImage.fromJson(Map<String, dynamic> j) => ChatImage(
    url: (j['url'] ?? j['image'] ?? '').toString(),
    title: (j['title'] ?? j['prompt'] ?? '').toString(),
    generated: j['generated'] == true,
    credit: (j['credit'] ?? j['attribution'] ?? j['source'] ?? '').toString(),
  );
}

class Message {
  Message({
    required this.role,
    required this.text,
    this.agent = '',
    this.suggestions = const [],
    this.images = const [],
    this.citations = const [],
    this.streaming = false,
  });
  final String role; // user | assistant
  String text;
  String agent;
  List<String> suggestions;
  List<ChatImage> images;
  List<String> citations;
  bool streaming;

  Map<String, dynamic> toJson() => {
    'role': role,
    'text': text,
    'agent': agent,
    'suggestions': suggestions,
    'images': images.map((i) => i.toJson()).toList(),
    'citations': citations,
  };
  factory Message.fromJson(Map<String, dynamic> j) => Message(
    role: (j['role'] ?? 'assistant').toString(),
    text: (j['text'] ?? '').toString(),
    agent: (j['agent'] ?? '').toString(),
    suggestions: ((j['suggestions'] as List?) ?? [])
        .map((e) => e.toString())
        .toList(),
    images: ((j['images'] as List?) ?? [])
        .whereType<Map>()
        .map((e) => ChatImage.fromJson(Map<String, dynamic>.from(e)))
        .toList(),
    citations: ((j['citations'] as List?) ?? [])
        .map((e) => e.toString())
        .toList(),
  );
}

class Chat {
  Chat({
    required this.id,
    required this.title,
    required this.messages,
    required this.updatedAt,
  });
  final String id;
  String title;
  final List<Message> messages;
  DateTime updatedAt;

  Map<String, dynamic> toJson() => {
    'id': id,
    'title': title,
    'updatedAt': updatedAt.toIso8601String(),
    'messages': messages.map((m) => m.toJson()).toList(),
  };
  factory Chat.fromJson(Map<String, dynamic> j) => Chat(
    id: (j['id'] ?? '').toString(),
    title: (j['title'] ?? 'Chat').toString(),
    updatedAt:
        DateTime.tryParse((j['updatedAt'] ?? '').toString()) ?? DateTime.now(),
    messages: ((j['messages'] as List?) ?? [])
        .whereType<Map>()
        .map((e) => Message.fromJson(Map<String, dynamic>.from(e)))
        .toList(),
  );
}

/// Model modes accepted by the server (rag/model.py AGENT_MODES).
class ModelMode {
  const ModelMode(this.id, this.label, this.hint);
  final String id;
  final String label;
  final String hint;
}

const modelModes = <ModelMode>[
  ModelMode('auto', 'Auto', 'Picks the right agent for each message'),
  ModelMode(
    'knov-1b',
    'WiseNtry-1B',
    'Documents, chat and world knowledge',
  ),
  ModelMode('codemind-1b', 'CodeMind-1B', 'Coding agent'),
  ModelMode('visionmind-1b', 'VisionMind-1B', 'Image generation'),
  ModelMode(
    'researchmind-1b',
    'ResearchMind-1B',
    'Research reports with sources',
  ),
  ModelMode(
    'deepseek',
    'Deep (third-party)',
    'External provider, deep reasoning',
  ),
];

/// Reply languages accepted by the server (rag/languages.py).
class Lang {
  const Lang(this.code, this.name, this.native);
  final String code;
  final String name;
  final String native;
}

const languages = <Lang>[
  Lang('auto', 'Auto (detect)', 'Auto'),
  Lang('en', 'English', 'English'),
  Lang('hi', 'Hindi', 'हिन्दी'),
  Lang('te', 'Telugu', 'తెలుగు'),
  Lang('ta', 'Tamil', 'தமிழ்'),
  Lang('kn', 'Kannada', 'ಕನ್ನಡ'),
  Lang('ml', 'Malayalam', 'മലയാളം'),
  Lang('mr', 'Marathi', 'मराठी'),
  Lang('bn', 'Bengali', 'বাংলা'),
  Lang('gu', 'Gujarati', 'ગુજરાતી'),
  Lang('pa', 'Punjabi', 'ਪੰਜਾਬੀ'),
  Lang('or', 'Odia', 'ଓଡ଼ିଆ'),
  Lang('as', 'Assamese', 'অসমীয়া'),
  Lang('ur', 'Urdu', 'اردو'),
  Lang('mai', 'Maithili', 'मैथिली'),
  Lang('ks', 'Kashmiri', 'کٲشُر'),
  Lang('sat', 'Santali', 'ᱥᱟᱱᱛᱟᱲᱤ'),
  Lang('ne', 'Nepali', 'नेपाली'),
  Lang('doi', 'Dogri', 'डोगरी'),
  Lang('kok', 'Konkani', 'कोंकणी'),
  Lang('mni', 'Manipuri', 'ꯃꯩꯇꯩꯂꯣꯟ'),
  Lang('sd', 'Sindhi', 'سنڌي'),
  Lang('brx', 'Bodo', "बर'"),
  Lang('sa', 'Sanskrit', 'संस्कृतम्'),
  Lang('de', 'German', 'Deutsch'),
];
