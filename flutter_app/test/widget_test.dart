// flutter_markdown_plus still uses the framework ThemeData, so the
// framework material/cupertino imports are kept for compatibility.
// ignore_for_file: deprecated_member_use
import 'package:knov_ai/main.dart';
import 'package:knov_ai/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('model modes match server AGENT_MODES', () {
    expect(modelModes.map((m) => m.id), [
      'auto',
      'knov-1b',
      'codemind-1b',
      'visionmind-1b',
      'researchmind-1b',
      'deepseek',
    ]);
    expect(modelModes.last.label, contains('third-party'));
  });

  test('languages include Indian languages + en/de + auto', () {
    final codes = languages.map((l) => l.code).toList();
    expect(codes.first, 'auto');
    for (final c in [
      'en',
      'hi',
      'te',
      'ta',
      'kn',
      'ml',
      'mr',
      'bn',
      'gu',
      'pa',
      'or',
      'as',
      'ur',
      'sa',
      'de',
    ]) {
      expect(codes, contains(c));
    }
  });

  test('chat json round-trip keeps images and suggestions', () {
    final chat = Chat(
      id: '1',
      title: 'T',
      updatedAt: DateTime(2026),
      messages: [
        Message(role: 'user', text: 'hi'),
        Message(
          role: 'assistant',
          text: '**hello**',
          suggestions: ['more'],
          images: [
            ChatImage(url: 'data:image/png;base64,iVBORw==', generated: true),
          ],
        ),
      ],
    );
    final back = Chat.fromJson(chat.toJson());
    expect(back.messages.length, 2);
    expect(back.messages[1].suggestions, ['more']);
    expect(back.messages[1].images.single.generated, isTrue);
    expect(back.messages[1].images.single.bytes, isNotNull);
  });

  testWidgets('app shows composer, model and language pickers', (tester) async {
    SharedPreferences.setMockInitialValues({});
    tester.view.physicalSize = const Size(400, 800);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(const WiseNtryApp());
    await tester.pump(const Duration(milliseconds: 300));
    expect(find.text('WiseNtry AI'), findsWidgets);
    expect(find.text('Model'), findsOneWidget);
    expect(find.text('Reply language'), findsOneWidget);
    expect(find.byIcon(Icons.send), findsOneWidget);
    expect(find.byIcon(Icons.attach_file), findsOneWidget);
  });

  testWidgets('desktop layout shows sidebar with Student Hub', (tester) async {
    SharedPreferences.setMockInitialValues({});
    tester.view.physicalSize = const Size(1280, 800);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(const WiseNtryApp());
    await tester.pump(const Duration(milliseconds: 300));
    expect(find.text('Student Hub'), findsOneWidget);
    expect(find.text('New chat'), findsWidgets);
    await tester.tap(find.text('Student Hub'));
    await tester.pump(const Duration(milliseconds: 400));
    expect(find.text('College predictor'), findsOneWidget);
    expect(find.text('AI guidance, not official data'), findsOneWidget);
  });
}
