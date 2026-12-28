// flutter_markdown_plus still uses the framework ThemeData, so the
// framework material/cupertino imports are kept for compatibility.
// ignore_for_file: deprecated_member_use
import 'dart:async';
import 'dart:convert';
import 'dart:math';
import 'dart:ui' as ui;

import 'package:file_picker/file_picker.dart';
import 'package:flutter/cupertino.dart' show CupertinoPageTransitionsBuilder;
import 'package:flutter/material.dart';
import 'package:flutter/foundation.dart' show defaultTargetPlatform;
import 'package:flutter/services.dart';
import 'package:flutter_markdown_plus/flutter_markdown_plus.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:share_plus/share_plus.dart';
import 'package:url_launcher/url_launcher.dart';

import 'api.dart';
import 'models.dart';

// Backend host is unchanged until the external Render rename:
// the live service still answers on the documind-ai-h4cm subdomain.
// WISENTRY_BACKEND wins; legacy KNOV_BACKEND is still accepted.
const _wisentryBackend = String.fromEnvironment('WISENTRY_BACKEND');
const _legacyBackend = String.fromEnvironment('KNOV_BACKEND');
const defaultBackend = _wisentryBackend != ''
    ? _wisentryBackend
    : _legacyBackend != ''
    ? _legacyBackend
    : 'https://documind-ai-h4cm.onrender.com';

/// Text wordmark: Wise (blue) + Ntry (teal) + AI. The supplied logo
/// image is used only for the app icon / favicon, not in product UI.
class WiseNtryLogo extends StatelessWidget {
  const WiseNtryLogo({super.key, this.size = 32});
  final double size;
  @override
  Widget build(BuildContext context) => WiseNtryWordmark(width: size * 4.2);
}

/// Text wordmark: Wise (blue) + Ntry (teal) + AI.
class WiseNtryWordmark extends StatelessWidget {
  const WiseNtryWordmark({super.key, this.width = 260});
  final double width;
  @override
  Widget build(BuildContext context) {
    final fs = width / 6.2;
    final base = TextStyle(fontSize: fs, fontWeight: FontWeight.w800, height: 1.05);
    return Semantics(
      label: 'WiseNtry AI',
      child: RichText(
        text: TextSpan(style: base, children: const [
          TextSpan(text: 'Wise', style: TextStyle(color: Color(0xFF0759F5))),
          TextSpan(text: 'Ntry', style: TextStyle(color: Color(0xFF0D9488))),
          TextSpan(text: ' AI'),
        ]),
      ),
    );
  }
}

void main() => runApp(const WiseNtryApp());

ThemeData _theme(Brightness b) {
  final scheme = ColorScheme.fromSeed(
    seedColor: const Color(0xFF0E7C86),
    brightness: b,
  );
  return ThemeData(
    useMaterial3: true,
    colorScheme: scheme,
    scaffoldBackgroundColor: b == Brightness.dark
        ? const Color(0xFF0B1114)
        : const Color(0xFFF6F8F8),
    appBarTheme: const AppBarTheme(centerTitle: false, elevation: 0),
    cardTheme: CardThemeData(
      elevation: 0,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: scheme.outlineVariant),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      border: OutlineInputBorder(borderRadius: BorderRadius.circular(14)),
      filled: true,
    ),
    pageTransitionsTheme: const PageTransitionsTheme(
      builders: {
        TargetPlatform.android: FadeUpwardsPageTransitionsBuilder(),
        TargetPlatform.iOS: CupertinoPageTransitionsBuilder(),
        TargetPlatform.macOS: CupertinoPageTransitionsBuilder(),
        TargetPlatform.windows: FadeUpwardsPageTransitionsBuilder(),
        TargetPlatform.linux: FadeUpwardsPageTransitionsBuilder(),
      },
    ),
  );
}

class WiseNtryApp extends StatefulWidget {
  const WiseNtryApp({super.key});
  @override
  State<WiseNtryApp> createState() => _WiseNtryAppState();
}

class _WiseNtryAppState extends State<WiseNtryApp> {
  ThemeMode _mode = ThemeMode.system;
  @override
  void initState() {
    super.initState();
    SharedPreferences.getInstance().then((p) {
      final v = p.getString('theme') ?? 'system';
      if (mounted) {
        setState(
          () => _mode = ThemeMode.values.firstWhere(
            (e) => e.name == v,
            orElse: () => ThemeMode.system,
          ),
        );
      }
    });
  }

  void _setTheme(ThemeMode m) {
    setState(() => _mode = m);
    SharedPreferences.getInstance().then((p) => p.setString('theme', m.name));
  }

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'WiseNtry AI',
    debugShowCheckedModeBanner: false,
    theme: _theme(Brightness.light),
    darkTheme: _theme(Brightness.dark),
    themeMode: _mode,
    home: HomePage(themeMode: _mode, onTheme: _setTheme),
  );
}

enum Section { chat, studentHub, settings }

class HomePage extends StatefulWidget {
  const HomePage({super.key, required this.themeMode, required this.onTheme});
  final ThemeMode themeMode;
  final ValueChanged<ThemeMode> onTheme;
  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final _api = WiseNtryApi(defaultBackend);
  final _input = TextEditingController();
  final _scroll = ScrollController();
  List<Chat> _chats = [];
  Chat? _chat;
  Section _section = Section.chat;
  String _model = 'auto';
  String _language = 'auto';
  String _sessionId = '';
  bool _busy = false;
  bool _waking = true;
  String? _healthError;
  String _healthInfo = '';
  double? _progress; // 0..1 while generating (image/research)
  String _progressLabel = '';
  final List<String> _uploads = [];
  bool _glass =
      defaultTargetPlatform == TargetPlatform.iOS ||
      defaultTargetPlatform == TargetPlatform.macOS;

  @override
  void initState() {
    super.initState();
    _load();
    _checkHealth();
  }

  Future<void> _load() async {
    final p = await SharedPreferences.getInstance();
    _api.baseUrl = p.getString('backend') ?? defaultBackend;
    // Migrate the dead pre-rename default host if it was saved.
    if (_api.baseUrl == 'https://knov-ai-h4cm.onrender.com') {
      _api.baseUrl = defaultBackend;
    }
    _model = p.getString('model') ?? 'auto';
    _language = p.getString('language') ?? 'auto';
    _glass = p.getBool('liquid_glass') ?? _glass;
    _sessionId =
        p.getString('session_id') ??
        'flutter-${DateTime.now().millisecondsSinceEpoch}-${Random().nextInt(99999)}';
    await p.setString('session_id', _sessionId);
    final raw = p.getString('chats');
    if (raw != null) {
      try {
        _chats = (jsonDecode(raw) as List)
            .whereType<Map>()
            .map((e) => Chat.fromJson(Map<String, dynamic>.from(e)))
            .toList();
      } catch (_) {}
    }
    if (_chats.isEmpty) _newChat(save: false);
    _chat = _chats.first;
    if (mounted) setState(() {});
  }

  Future<void> _save() async {
    final p = await SharedPreferences.getInstance();
    await p.setString(
      'chats',
      jsonEncode(_chats.take(50).map((c) => c.toJson()).toList()),
    );
    await p.setString('model', _model);
    await p.setString('language', _language);
    await p.setString('backend', _api.baseUrl);
    await p.setBool('liquid_glass', _glass);
  }

  Future<void> _checkHealth() async {
    setState(() {
      _waking = true;
      _healthError = null;
    });
    try {
      final h = await _api.health();
      _healthInfo = '${h['model'] ?? 'WiseNtry'} · ${h['version'] ?? ''}';
      _waking = false;
    } catch (e) {
      _waking = false;
      _healthError = 'Could not reach the server. Free hosting can take ~50s to wake — tap retry.';
    }
    if (mounted) setState(() {});
  }

  void _newChat({bool save = true}) {
    final c = Chat(
      id: '${DateTime.now().millisecondsSinceEpoch}',
      title: 'New chat',
      messages: [],
      updatedAt: DateTime.now(),
    );
    _chats.insert(0, c);
    _chat = c;
    _section = Section.chat;
    if (save) _save();
    setState(() {});
  }

  void _scrollDown() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 280),
          curve: Curves.easeOut,
        );
      }
    });
  }

  Map<String, dynamic> _payload(String question, {String? model}) => {
    'question': question,
    'model': model ?? _model,
    'session_id': _sessionId,
    'reply_language': _language,
    'images': true,
    'history': (_chat?.messages ?? [])
        .where((m) => !m.streaming)
        .toList()
        .reversed
        .take(12)
        .toList()
        .reversed
        .map(
          (m) => {
            'role': m.role,
            'content': m.text.length > 2000
                ? m.text.substring(0, 2000)
                : m.text,
          },
        )
        .toList(),
  };

  Future<void> _send(String raw, {String? model, String? display}) async {
    final question = raw.trim();
    if (question.isEmpty || _busy || _chat == null) return;
    final chat = _chat!;
    final payload = _payload(question, model: model);
    chat.messages.add(Message(role: 'user', text: display ?? question));
    if (chat.title == 'New chat') {
      chat.title = (display ?? question).split('\n').first;
      if (chat.title.length > 42) {
        chat.title = '${chat.title.substring(0, 42)}…';
      }
    }
    final reply = Message(role: 'assistant', text: '', streaming: true);
    chat.messages.add(reply);
    chat.updatedAt = DateTime.now();
    setState(() {
      _busy = true;
      _progress = null;
      _section = Section.chat;
    });
    _scrollDown();
    try {
      await for (final ev in _api.askStream(payload)) {
        if (!mounted) return;
        switch (ev.event) {
          case 'meta':
            reply.agent = (ev.data['active_agent'] ?? '').toString();
            break;
          case 'progress':
            final pct = (ev.data['percent'] as num?)?.toDouble();
            setState(() {
              _progress = pct == null ? null : (pct / 100).clamp(0.0, 1.0);
              _progressLabel = (ev.data['label'] ?? 'Working…').toString();
            });
            break;
          case 'delta':
            reply.text += (ev.data['text'] ?? '').toString();
            setState(() {});
            _scrollDown();
            break;
          case 'done':
            _applyDone(reply, ev.data);
            break;
          case 'error':
            reply.text = (ev.data['error'] ?? 'Something went wrong.')
                .toString();
            break;
        }
      }
    } catch (e) {
      // Stream failed (cold start / network): one honest retry via /api/ask.
      try {
        final body = await _api.ask(payload);
        _applyDone(reply, body);
      } catch (e2) {
        reply.text =
            'I could not reach the WiseNtry server. It may be waking up '
            '(free hosting sleeps). Please try again in a moment.\n\n$e2';
      }
    }
    reply.streaming = false;
    if (mounted) {
      setState(() {
        _busy = false;
        _progress = null;
      });
    }
    _save();
    _scrollDown();
  }

  void _applyDone(Message reply, Map<String, dynamic> body) {
    final answer = (body['answer'] ?? '').toString();
    if (answer.isNotEmpty) reply.text = answer;
    reply.agent = (body['active_agent'] ?? body['model'] ?? reply.agent)
        .toString();
    reply.suggestions = ((body['suggestions'] as List?) ?? [])
        .map((e) => e.toString())
        .where((s) => s.trim().isNotEmpty)
        .take(4)
        .toList();
    final images = <ChatImage>[];
    for (final g in (body['generated_images'] as List?) ?? []) {
      if (g is Map) {
        images.add(
          ChatImage.fromJson({
            ...Map<String, dynamic>.from(g),
            'generated': true,
          }),
        );
      }
    }
    for (final g in (body['images'] as List?) ?? []) {
      if (g is Map) {
        images.add(ChatImage.fromJson(Map<String, dynamic>.from(g)));
      }
    }
    reply.images = images.where((i) => i.url.isNotEmpty).toList();
    reply.citations = ((body['citations'] as List?) ?? [])
        .whereType<Map>()
        .map((c) => '[${c['number']}] ${c['title'] ?? c['source'] ?? 'Source'}')
        .toList();
    setState(() => _progress = 1.0);
  }

  Future<void> _pickFile() async {
    final file = await FilePicker.pickFile(
      type: FileType.custom,
      allowedExtensions: ['pdf', 'txt', 'md', 'csv', 'json', 'docx'],
    );
    if (file == null) return;
    final bytes = await file.readAsBytes();
    setState(() => _busy = true);
    try {
      final body = await _api.upload(
        sessionId: _sessionId,
        filename: file.name,
        bytes: bytes,
      );
      final msg = (body['message'] ?? 'Uploaded ${file.name}').toString();
      if (body['ok'] == true) _uploads.add(file.name);
      _snack(msg);
      if (body['ok'] == true) {
        _input.text = 'Summarise my uploaded document ${file.name}';
      }
    } catch (e) {
      _snack('Upload failed: $e');
    }
    if (mounted) setState(() => _busy = false);
  }

  void _snack(String s) {
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(s)));
    }
  }

  @override
  Widget build(BuildContext context) {
    final wide = MediaQuery.sizeOf(context).width >= 900;
    final body = switch (_section) {
      Section.chat => _chatView(),
      Section.studentHub => _studentHub(),
      Section.settings => _settings(),
    };
    final scheme = Theme.of(context).colorScheme;
    return Scaffold(
      backgroundColor: _glass ? Colors.transparent : null,
      appBar: AppBar(
        backgroundColor: _glass ? scheme.surface.withValues(alpha: 0.55) : null,
        flexibleSpace: _glass
            ? ClipRect(
                child: BackdropFilter(
                  filter: ui.ImageFilter.blur(sigmaX: 18, sigmaY: 18),
                  child: const SizedBox.expand(),
                ),
              )
            : null,
        title: Row(
          children: [
            const WiseNtryLogo(size: 32),
            const SizedBox(width: 10),
            const Flexible(
              child: Text(
                'WiseNtry AI',
                overflow: TextOverflow.ellipsis,
                style: TextStyle(fontWeight: FontWeight.w700),
              ),
            ),
            if (_healthInfo.isNotEmpty &&
                MediaQuery.sizeOf(context).width >= 1100)
              Flexible(
                child: Padding(
                  padding: const EdgeInsets.only(left: 8),
                  child: Text(
                    _healthInfo,
                    overflow: TextOverflow.ellipsis,
                    style: Theme.of(context).textTheme.bodySmall,
                  ),
                ),
              ),
          ],
        ),
        actions: [
          IconButton(
            tooltip: 'New chat',
            onPressed: _newChat,
            icon: const Icon(Icons.add_comment_outlined),
          ),
          IconButton(
            tooltip: 'Theme',
            onPressed: () => widget.onTheme(
              widget.themeMode == ThemeMode.dark
                  ? ThemeMode.light
                  : ThemeMode.dark,
            ),
            icon: Icon(
              widget.themeMode == ThemeMode.dark
                  ? Icons.light_mode_outlined
                  : Icons.dark_mode_outlined,
            ),
          ),
        ],
      ),
      drawer: wide ? null : Drawer(child: SafeArea(child: _sidebar())),
      body: SafeArea(
        child: Row(
          children: [
            if (wide)
              SizedBox(
                width: 300,
                child: Material(
                  color: Theme.of(context).colorScheme.surfaceContainerLow
                      .withValues(alpha: _glass ? 0.55 : 1),
                  child: _sidebar(),
                ),
              ),
            if (wide) const VerticalDivider(width: 1),
            Expanded(
              child: AnimatedSwitcher(
                duration: const Duration(milliseconds: 220),
                child: KeyedSubtree(key: ValueKey(_section), child: body),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _sidebar() {
    Widget tile(IconData icon, String label, Section s) => ListTile(
      leading: Icon(icon),
      title: Text(label),
      selected: _section == s,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      onTap: () {
        setState(() => _section = s);
        if (MediaQuery.sizeOf(context).width < 900) {
          Navigator.of(context).maybePop();
        }
      },
    );
    return ListView(
      padding: const EdgeInsets.all(12),
      children: [
        const Padding(
          padding: EdgeInsets.symmetric(vertical: 8),
          child: Row(
            children: [
              WiseNtryLogo(size: 40),
              SizedBox(width: 10),
              Text(
                'WiseNtry AI',
                style: TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
              ),
            ],
          ),
        ),
        FilledButton.icon(
          onPressed: _newChat,
          icon: const Icon(Icons.add),
          label: const Text('New chat'),
        ),
        const SizedBox(height: 12),
        tile(Icons.chat_bubble_outline, 'Chat', Section.chat),
        tile(Icons.school_outlined, 'Student Hub', Section.studentHub),
        tile(Icons.settings_outlined, 'Settings', Section.settings),
        const Divider(height: 28),
        Text(
          'History (saved on this device)',
          style: Theme.of(context).textTheme.labelLarge,
        ),
        const SizedBox(height: 6),
        for (final c in _chats)
          ListTile(
            dense: true,
            leading: const Icon(Icons.history, size: 18),
            title: Text(c.title, maxLines: 1, overflow: TextOverflow.ellipsis),
            selected: identical(c, _chat),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(12),
            ),
            onTap: () {
              setState(() {
                _chat = c;
                _section = Section.chat;
              });
              if (MediaQuery.sizeOf(context).width < 900) {
                Navigator.of(context).maybePop();
              }
            },
            trailing: IconButton(
              icon: const Icon(Icons.delete_outline, size: 18),
              onPressed: () {
                setState(() {
                  _chats.remove(c);
                  if (_chats.isEmpty) _newChat(save: false);
                  if (identical(_chat, c)) _chat = _chats.first;
                });
                _save();
              },
            ),
          ),
        if (_uploads.isNotEmpty) ...[
          const Divider(height: 28),
          Text(
            'Uploaded this session',
            style: Theme.of(context).textTheme.labelLarge,
          ),
          for (final u in _uploads)
            ListTile(
              dense: true,
              leading: const Icon(Icons.description_outlined, size: 18),
              title: Text(u, maxLines: 1, overflow: TextOverflow.ellipsis),
            ),
        ],
      ],
    );
  }

  Widget _statusBanner() {
    if (_waking) {
      return const Card(
        child: ListTile(
          leading: SizedBox(
            width: 22,
            height: 22,
            child: CircularProgressIndicator(),
          ),
          title: Text('Waking the server…'),
          subtitle: Text(
            'Free hosting sleeps when idle; first load can take ~50 seconds.',
          ),
        ),
      );
    }
    if (_healthError != null) {
      return Card(
        child: ListTile(
          leading: const Icon(Icons.cloud_off_outlined),
          title: const Text('Server unreachable'),
          subtitle: Text(_healthError!),
          trailing: FilledButton(
            onPressed: _checkHealth,
            child: const Text('Retry'),
          ),
        ),
      );
    }
    return const SizedBox.shrink();
  }

  Widget _chatView() {
    final messages = _chat?.messages ?? [];
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 10, 16, 0),
          child: _statusBanner(),
        ),
        Expanded(
          child: messages.isEmpty
              ? _emptyState()
              : ListView.builder(
                  controller: _scroll,
                  padding: const EdgeInsets.fromLTRB(16, 12, 16, 12),
                  itemCount: messages.length,
                  itemBuilder: (_, i) => _messageBubble(messages[i]),
                ),
        ),
        if (_busy && _progress != null)
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Icon(Icons.image_outlined, size: 16),
                    const SizedBox(width: 6),
                    Expanded(
                      child: Text(
                        '$_progressLabel — ${(_progress! * 100).round()}%',
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                ClipRRect(
                  borderRadius: BorderRadius.circular(8),
                  child: TweenAnimationBuilder<double>(
                    tween: Tween(end: _progress),
                    duration: const Duration(milliseconds: 450),
                    builder: (_, v, _) =>
                        LinearProgressIndicator(value: v, minHeight: 8),
                  ),
                ),
              ],
            ),
          ),
        _composer(),
      ],
    );
  }

  Widget _emptyState() {
    final ideas = [
      ('Explain UPI simply', Icons.payments_outlined),
      ('Generate an image of the Taj Mahal at sunrise', Icons.image_outlined),
      ('Write a Python function to check prime numbers', Icons.code),
      ('Naaku Telugu lo monsoon gurinchi cheppu', Icons.translate),
      ('Research: why do ocean tides happen?', Icons.travel_explore),
    ];
    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const WiseNtryWordmark(width: 260),
            const SizedBox(height: 12),
            Text(
              'Namaste! Ask WiseNtry anything.',
              style: Theme.of(context).textTheme.headlineSmall,
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 6),
            const Text(
              'Documents, coding, images, research — in Indian languages, '
              'English or German. Romanized input works too '
              '(e.g. “telugulo cheppu”).',
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 20),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              alignment: WrapAlignment.center,
              children: [
                for (final (label, icon) in ideas)
                  ActionChip(
                    avatar: Icon(icon, size: 16),
                    label: Text(label),
                    onPressed: () => _send(label),
                  ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _messageBubble(Message m) {
    final isUser = m.role == 'user';
    final scheme = Theme.of(context).colorScheme;
    return Align(
      alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
      child: ConstrainedBox(
        constraints: BoxConstraints(
          maxWidth: min(MediaQuery.sizeOf(context).width * 0.88, 760),
        ),
        child: TweenAnimationBuilder<double>(
          tween: Tween(begin: 0, end: 1),
          duration: const Duration(milliseconds: 240),
          builder: (_, v, child) => Opacity(
            opacity: v,
            child: Transform.translate(
              offset: Offset(0, 8 * (1 - v)),
              child: child,
            ),
          ),
          child: Card(
            color: _glass
                ? (isUser
                          ? scheme.primaryContainer
                          : scheme.surfaceContainerLow)
                      .withValues(alpha: 0.62)
                : (isUser ? scheme.primaryContainer : null),
            shape: _glass
                ? RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(20),
                    side: BorderSide(
                      color: Colors.white.withValues(alpha: 0.35),
                    ),
                  )
                : null,
            margin: const EdgeInsets.symmetric(vertical: 5),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(14, 10, 14, 8),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  if (!isUser && m.agent.isNotEmpty)
                    Padding(
                      padding: const EdgeInsets.only(bottom: 6),
                      child: Chip(
                        visualDensity: VisualDensity.compact,
                        avatar: const Icon(Icons.smart_toy_outlined, size: 14),
                        label: Text(
                          m.agent,
                          style: const TextStyle(fontSize: 11),
                        ),
                      ),
                    ),
                  if (m.text.isEmpty && m.streaming)
                    const _TypingDots()
                  else
                    MarkdownBody(
                      data: m.text,
                      selectable: true,
                      onTapLink: (_, href, _) {
                        if (href != null) {
                          launchUrl(
                            Uri.parse(href),
                            mode: LaunchMode.externalApplication,
                          );
                        }
                      },
                      styleSheet:
                          MarkdownStyleSheet.fromTheme(Theme.of(context))
                              .copyWith(
                                codeblockDecoration: BoxDecoration(
                                  color: scheme.surfaceContainerHighest,
                                  borderRadius: BorderRadius.circular(12),
                                ),
                                code: const TextStyle(
                                  fontFamily: 'monospace',
                                  fontSize: 13,
                                ),
                              ),
                    ),
                  if (m.images.isNotEmpty) ...[
                    const SizedBox(height: 10),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: [for (final img in m.images) _thumb(img)],
                    ),
                  ],
                  if (m.citations.isNotEmpty) ...[
                    const SizedBox(height: 8),
                    Text(
                      m.citations.join('\n'),
                      style: Theme.of(context).textTheme.bodySmall,
                    ),
                  ],
                  if (!isUser && m.text.isNotEmpty)
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        IconButton(
                          tooltip: 'Copy',
                          iconSize: 18,
                          icon: const Icon(Icons.copy_outlined),
                          onPressed: () {
                            Clipboard.setData(ClipboardData(text: m.text));
                            _snack('Copied');
                          },
                        ),
                        IconButton(
                          tooltip: 'Share',
                          iconSize: 18,
                          icon: const Icon(Icons.share_outlined),
                          onPressed: () => SharePlus.instance.share(
                            ShareParams(text: m.text, subject: 'WiseNtry AI'),
                          ),
                        ),
                      ],
                    ),
                  if (!isUser && m.suggestions.isNotEmpty) ...[
                    const SizedBox(height: 4),
                    Wrap(
                      spacing: 6,
                      runSpacing: 6,
                      children: [
                        for (final s in m.suggestions)
                          ActionChip(
                            label: Text(
                              s,
                              style: const TextStyle(fontSize: 12),
                            ),
                            onPressed: _busy ? null : () => _send(s),
                          ),
                      ],
                    ),
                  ],
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _thumb(ChatImage img) {
    final bytes = img.bytes;
    final image = bytes != null
        ? Image.memory(
            Uint8List.fromList(bytes),
            width: 220,
            height: 160,
            fit: BoxFit.cover,
          )
        : Image.network(
            img.url,
            width: 220,
            height: 160,
            fit: BoxFit.cover,
            errorBuilder: (_, _, _) => const SizedBox(
              width: 220,
              height: 160,
              child: Icon(Icons.broken_image_outlined),
            ),
          );
    return InkWell(
      borderRadius: BorderRadius.circular(14),
      onTap: () => Navigator.of(context)
          .push(MaterialPageRoute(builder: (_) => ImageViewerPage(image: img))),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(14),
        child: Stack(
          children: [
            image,
            Positioned(
              left: 8,
              top: 8,
              child: Chip(
                visualDensity: VisualDensity.compact,
                label: Text(
                  img.generated ? 'Generated' : 'Retrieved',
                  style: const TextStyle(fontSize: 10),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _composer() {
    return SafeArea(
      top: false,
      child: Padding(
        padding: const EdgeInsets.fromLTRB(12, 6, 12, 12),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                Expanded(
                  child: DropdownButtonFormField<String>(
                    initialValue: _model,
                    isDense: true,
                    isExpanded: true,
                    decoration: const InputDecoration(
                      labelText: 'Model',
                      isDense: true,
                    ),
                    items: [
                      for (final m in modelModes)
                        DropdownMenuItem(
                          value: m.id,
                          child: Text(m.label, overflow: TextOverflow.ellipsis),
                        ),
                    ],
                    onChanged: (v) {
                      if (v != null) {
                        setState(() => _model = v);
                        _save();
                      }
                    },
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: DropdownButtonFormField<String>(
                    initialValue: _language,
                    isDense: true,
                    isExpanded: true,
                    decoration: const InputDecoration(
                      labelText: 'Reply language',
                      isDense: true,
                    ),
                    items: [
                      for (final l in languages)
                        DropdownMenuItem(
                          value: l.code,
                          child: Text(
                            '${l.name} · ${l.native}',
                            overflow: TextOverflow.ellipsis,
                          ),
                        ),
                    ],
                    onChanged: (v) {
                      if (v != null) {
                        setState(() => _language = v);
                        _save();
                      }
                    },
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Row(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                IconButton.filledTonal(
                  tooltip: 'Upload PDF / document',
                  onPressed: _busy ? null : _pickFile,
                  icon: const Icon(Icons.attach_file),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: TextField(
                    controller: _input,
                    minLines: 1,
                    maxLines: 5,
                    textInputAction: TextInputAction.send,
                    onSubmitted: (_) => _submit(),
                    decoration: const InputDecoration(
                      hintText:
                          'Ask anything… (romanized Indian languages work)',
                      isDense: true,
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                IconButton.filled(
                  tooltip: 'Send',
                  onPressed: _busy ? null : _submit,
                  icon: _busy
                      ? const SizedBox(
                          width: 18,
                          height: 18,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        )
                      : const Icon(Icons.send),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  void _submit() {
    final text = _input.text;
    _input.clear();
    _send(text);
  }

  // ---- Student Hub: AI guidance via the existing /api/ask endpoint.
  // There is no student-hub API on the server, so these screens send
  // structured prompts and are labelled as guidance, not official data.
  final _exam = TextEditingController(text: 'JEE Main');
  final _rank = TextEditingController();
  final _category = TextEditingController(text: 'General');
  final _state = TextEditingController();
  final _course = TextEditingController(text: 'B.Tech Computer Science');
  final _scholarState = TextEditingController();
  final _scholarLevel = TextEditingController(text: 'Undergraduate');

  Widget _studentHub() {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Text('Student Hub', style: Theme.of(context).textTheme.headlineSmall),
        const SizedBox(height: 6),
        const Card(
          child: ListTile(
            leading: Icon(Icons.info_outline),
            title: Text('AI guidance, not official data'),
            subtitle: Text(
              'Predictions and scholarship lists are generated by WiseNtry '
              'AI from general knowledge. Always verify cut-offs, dates and '
              'eligibility on the official counselling / scholarship '
              'websites before applying.',
            ),
          ),
        ),
        const SizedBox(height: 16),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'College predictor',
                  style: Theme.of(context).textTheme.titleMedium,
                ),
                const SizedBox(height: 12),
                _field(_exam, 'Exam (JEE Main, NEET, EAMCET…)'),
                _field(
                  _rank,
                  'Your rank / percentile / marks',
                  keyboard: TextInputType.number,
                ),
                _field(_category, 'Category (General, OBC, SC, ST, EWS…)'),
                _field(_state, 'Home state / preferred state'),
                _field(_course, 'Preferred course / branch'),
                const SizedBox(height: 8),
                FilledButton.icon(
                  onPressed: _busy
                      ? null
                      : () => _send(
                          'You are a college admission counsellor for '
                          'Indian students. Based on: exam=${_exam.text}, '
                          'rank/marks=${_rank.text}, '
                          'category=${_category.text}, '
                          'state=${_state.text}, course=${_course.text}. '
                          'List likely colleges in three groups — safe, '
                          'moderate and ambitious — with a one-line reason '
                          'for each, typical previous cut-off ranges if '
                          'known, and the official counselling website to '
                          'verify. Clearly state these are estimates, not '
                          'guarantees.',
                          display:
                              'College predictor: ${_exam.text}, rank '
                              '${_rank.text}, ${_category.text}, '
                              '${_state.text}, ${_course.text}',
                        ),
                  icon: const Icon(Icons.school_outlined),
                  label: const Text('Predict colleges'),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Scholarships',
                  style: Theme.of(context).textTheme.titleMedium,
                ),
                const SizedBox(height: 12),
                _field(_scholarLevel, 'Level (school / UG / PG / PhD)'),
                _field(_scholarState, 'State / category / community'),
                const SizedBox(height: 8),
                FilledButton.icon(
                  onPressed: _busy
                      ? null
                      : () => _send(
                          'List major scholarships in India for '
                          'level=${_scholarLevel.text}, '
                          'state/category=${_scholarState.text}. For each: '
                          'name, who can apply, approximate amount, usual '
                          'application window, and the official website '
                          '(e.g. scholarships.gov.in / NSP). Warn me to '
                          'verify current dates and eligibility officially.',
                          display:
                              'Scholarships: ${_scholarLevel.text}, '
                              '${_scholarState.text}',
                        ),
                  icon: const Icon(Icons.workspace_premium_outlined),
                  label: const Text('Find scholarships'),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _field(
    TextEditingController c,
    String label, {
    TextInputType? keyboard,
  }) => Padding(
    padding: const EdgeInsets.only(bottom: 10),
    child: TextField(
      controller: c,
      keyboardType: keyboard,
      decoration: InputDecoration(labelText: label, isDense: true),
    ),
  );

  Widget _settings() {
    final backend = TextEditingController(text: _api.baseUrl);
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Text('Settings', style: Theme.of(context).textTheme.headlineSmall),
        const SizedBox(height: 16),
        const Card(
          child: Padding(
            padding: EdgeInsets.all(16),
            child: Column(
              children: [
                WiseNtryWordmark(width: 240),
                SizedBox(height: 8),
                Text(
                  'WiseNtry AI — documents, coding, images and research '
                  'in Indian languages, English and German.',
                  textAlign: TextAlign.center,
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Backend server',
                  style: Theme.of(context).textTheme.titleMedium,
                ),
                const SizedBox(height: 8),
                TextField(
                  controller: backend,
                  decoration: const InputDecoration(
                    labelText: 'Backend URL',
                    hintText: defaultBackend,
                    isDense: true,
                  ),
                ),
                const SizedBox(height: 10),
                Row(
                  children: [
                    FilledButton(
                      onPressed: () {
                        _api.baseUrl = backend.text.trim().isEmpty
                            ? defaultBackend
                            : backend.text.trim();
                        _save();
                        _checkHealth();
                        _snack('Backend saved: ${_api.baseUrl}');
                      },
                      child: const Text('Save & test'),
                    ),
                    const SizedBox(width: 10),
                    OutlinedButton(
                      onPressed: () {
                        backend.text = defaultBackend;
                        _api.baseUrl = defaultBackend;
                        _save();
                        _checkHealth();
                      },
                      child: const Text('Reset to Render'),
                    ),
                  ],
                ),
                if (_healthInfo.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.only(top: 10),
                    child: Text('Connected: $_healthInfo'),
                  ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),
        Card(
          child: Column(
            children: [
              ListTile(
                title: const Text('Theme'),
                subtitle: Text(widget.themeMode.name),
                trailing: SegmentedButton<ThemeMode>(
                  segments: const [
                    ButtonSegment(
                      value: ThemeMode.system,
                      icon: Icon(Icons.brightness_auto),
                    ),
                    ButtonSegment(
                      value: ThemeMode.light,
                      icon: Icon(Icons.light_mode),
                    ),
                    ButtonSegment(
                      value: ThemeMode.dark,
                      icon: Icon(Icons.dark_mode),
                    ),
                  ],
                  selected: {widget.themeMode},
                  onSelectionChanged: (s) => widget.onTheme(s.first),
                ),
              ),
              ListTile(
                title: const Text('Default model'),
                subtitle: Text(
                  modelModes
                      .firstWhere(
                        (m) => m.id == _model,
                        orElse: () => modelModes.first,
                      )
                      .hint,
                ),
                trailing: DropdownButton<String>(
                  value: _model,
                  items: [
                    for (final m in modelModes)
                      DropdownMenuItem(value: m.id, child: Text(m.label)),
                  ],
                  onChanged: (v) {
                    if (v != null) {
                      setState(() => _model = v);
                      _save();
                    }
                  },
                ),
              ),
              ListTile(
                title: const Text('Reply language (sticks)'),
                subtitle: const Text(
                  'Sent as reply_language on every request. Auto detects '
                  'script and romanized input.',
                ),
                trailing: DropdownButton<String>(
                  value: _language,
                  items: [
                    for (final l in languages)
                      DropdownMenuItem(
                        value: l.code,
                        child: Text('${l.name} · ${l.native}'),
                      ),
                  ],
                  onChanged: (v) {
                    if (v != null) {
                      setState(() => _language = v);
                      _save();
                    }
                  },
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 16),
        const Card(
          child: ListTile(
            leading: Icon(Icons.lock_outline),
            title: Text('No API keys in this app'),
            subtitle: Text(
              'All AI keys stay on the WiseNtry server. Chat history is '
              'stored only on this device.',
            ),
          ),
        ),
      ],
    );
  }
}

class _TypingDots extends StatefulWidget {
  const _TypingDots();
  @override
  State<_TypingDots> createState() => _TypingDotsState();
}

class _TypingDotsState extends State<_TypingDots>
    with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 900),
  )..repeat();
  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: _c,
    builder: (_, _) => Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        for (var i = 0; i < 3; i++)
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 2),
            child: Opacity(
              opacity:
                  0.25 +
                  0.75 * (0.5 + 0.5 * sin((_c.value * 2 * pi) - i * 1.1)),
              child: const CircleAvatar(radius: 4),
            ),
          ),
        const SizedBox(width: 8),
        const Text('Thinking…'),
      ],
    ),
  );
}

class ImageViewerPage extends StatelessWidget {
  const ImageViewerPage({super.key, required this.image});
  final ChatImage image;
  @override
  Widget build(BuildContext context) {
    final bytes = image.bytes;
    return Scaffold(
      appBar: AppBar(
        title: Text(image.generated ? 'Generated image' : 'Retrieved image'),
        actions: [
          IconButton(
            tooltip: 'Share',
            icon: const Icon(Icons.share_outlined),
            onPressed: () async {
              if (bytes != null) {
                await SharePlus.instance.share(
                  ShareParams(
                    files: [
                      XFile.fromData(
                        Uint8List.fromList(bytes),
                        name: 'wisentry-image.png',
                        mimeType: 'image/png',
                      ),
                    ],
                    text: image.title,
                  ),
                );
              } else {
                await SharePlus.instance.share(
                  ShareParams(text: '${image.title}\n${image.url}'),
                );
              }
            },
          ),
        ],
      ),
      body: SafeArea(
        child: Column(
          children: [
            Expanded(
              child: InteractiveViewer(
                minScale: 0.5,
                maxScale: 5,
                child: Center(
                  child: bytes != null
                      ? Image.memory(Uint8List.fromList(bytes))
                      : Image.network(image.url),
                ),
              ),
            ),
            if (image.title.isNotEmpty || image.credit.isNotEmpty)
              Padding(
                padding: const EdgeInsets.all(16),
                child: Text(
                  [
                    image.title,
                    image.credit,
                  ].where((s) => s.isNotEmpty).join('\n'),
                  textAlign: TextAlign.center,
                ),
              ),
          ],
        ),
      ),
    );
  }
}
