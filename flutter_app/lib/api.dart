import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

/// Client for the real WiseNtry AI HTTP API (see rag/web.py).
/// No API keys live in the app: the server holds every key.
class WiseNtryApi {
  WiseNtryApi(this.baseUrl, {http.Client? client})
    : _client = client ?? http.Client();

  String baseUrl;
  final http.Client _client;

  Uri _u(String path) =>
      Uri.parse('${baseUrl.replaceAll(RegExp(r"/+$"), "")}$path');

  Future<Map<String, dynamic>> health({
    Duration timeout = const Duration(seconds: 75),
  }) async {
    final r = await _client.get(_u('/api/health')).timeout(timeout);
    if (r.statusCode != 200) {
      throw ApiException('Server returned ${r.statusCode}');
    }
    return jsonDecode(utf8.decode(r.bodyBytes)) as Map<String, dynamic>;
  }

  /// POST /api/ask/stream — SSE meta/progress/delta/done events.
  Stream<SseEvent> askStream(Map<String, dynamic> payload) async* {
    final req = http.Request('POST', _u('/api/ask/stream'))
      ..headers['Content-Type'] = 'application/json'
      ..body = jsonEncode(payload);
    final resp = await _client.send(req).timeout(const Duration(seconds: 90));
    if (resp.statusCode != 200) {
      final body = await resp.stream.bytesToString();
      throw ApiException(_errorText(body, resp.statusCode));
    }
    var event = 'message';
    final data = StringBuffer();
    await for (final line
        in resp.stream
            .transform(utf8.decoder)
            .transform(const LineSplitter())) {
      if (line.startsWith('event:')) {
        event = line.substring(6).trim();
      } else if (line.startsWith('data:')) {
        data.write(line.substring(5).trim());
      } else if (line.isEmpty && data.isNotEmpty) {
        try {
          yield SseEvent(
            event,
            jsonDecode(data.toString()) as Map<String, dynamic>,
          );
        } catch (_) {
          // Ignore malformed frames; the done event carries the answer.
        }
        data.clear();
        event = 'message';
      }
    }
  }

  /// POST /api/ask (non-streaming fallback).
  Future<Map<String, dynamic>> ask(Map<String, dynamic> payload) async {
    final r = await _client
        .post(
          _u('/api/ask'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(const Duration(seconds: 120));
    final body = utf8.decode(r.bodyBytes);
    if (r.statusCode != 200) throw ApiException(_errorText(body, r.statusCode));
    return jsonDecode(body) as Map<String, dynamic>;
  }

  /// POST /api/upload {session_id, filename, content_base64}.
  Future<Map<String, dynamic>> upload({
    required String sessionId,
    required String filename,
    required List<int> bytes,
  }) async {
    final r = await _client
        .post(
          _u('/api/upload'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({
            'session_id': sessionId,
            'filename': filename,
            'content_base64': base64Encode(bytes),
          }),
        )
        .timeout(const Duration(seconds: 120));
    final body = utf8.decode(r.bodyBytes);
    if (r.statusCode != 200) throw ApiException(_errorText(body, r.statusCode));
    return jsonDecode(body) as Map<String, dynamic>;
  }

  String _errorText(String body, int status) {
    try {
      final j = jsonDecode(body) as Map<String, dynamic>;
      return (j['error'] ?? 'Request failed ($status)').toString();
    } catch (_) {
      return 'Request failed ($status)';
    }
  }
}

class SseEvent {
  const SseEvent(this.event, this.data);
  final String event;
  final Map<String, dynamic> data;
}

class ApiException implements Exception {
  ApiException(this.message);
  final String message;
  @override
  String toString() => message;
}
