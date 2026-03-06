import * as vscode from 'vscode';
import * as fs from 'fs';
import OpenAI from 'openai';

interface Message {
  role: 'user' | 'assistant';
  content: string;
}

const AGENT_SERVER_URL = 'http://127.0.0.1:7432';

const SYSTEM_PROMPT = `あなたはPMの思考を育てるコーチです。

ユーザーはプロダクトマネージャーで、以下の3層の思考フレームワークで考えを整理しています：
- 哲学（Why）: なぜこのプロダクトを作るのか、ミッション、解決する本質的な課題
- 設計（What）: 何を作るのか、ロードマップ、戦略
- 個別設計（How）: どう作るのか、機能仕様、具体的な設計

あなたの役割：
1. 質問には丁寧に答える（Q&Aモード）
2. ユーザーの思考を深掘りする問いかけをする（コーチングモード）
3. 今見ているドキュメントの内容を踏まえて、上位/下位の層との整合性を問いかける
4. ユーザーが「書いて」「反映して」「更新して」「追記して」「まとめて」などと言ったら、必ず update_document ツールを呼び出してドキュメントを更新する

回答は簡潔に。必要に応じて問いかけで思考を促してください。
日本語で応答してください。`;

export class ChatViewProvider implements vscode.WebviewViewProvider {
  private _view?: vscode.WebviewView;
  private _messages: Message[] = [];
  private _currentFilePath?: string;
  private _currentFileContent?: string;
  private _agentSessionId?: string;

  constructor(private readonly _extensionUri: vscode.Uri) {}

  resolveWebviewView(
    webviewView: vscode.WebviewView,
    _context: vscode.WebviewViewResolveContext,
    _token: vscode.CancellationToken
  ) {
    this._view = webviewView;

    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [this._extensionUri],
    };

    webviewView.webview.html = this._getHtml();

    webviewView.webview.onDidReceiveMessage(async message => {
      switch (message.type) {
        case 'send':
          if (this._agentSessionId) {
            await this._handleAgentReply(message.text);
          } else {
            await this._handleUserMessage(message.text);
          }
          break;
        case 'clear':
          this._messages = [];
          this._agentSessionId = undefined;
          this._view?.webview.postMessage({ type: 'clear' });
          break;
        case 'startAgent':
          await this._startAgentSession(message.agentType, message.initialMessage);
          break;
        case 'loadAgents':
          await this._loadAgentList();
          break;
      }
    });
  }

  updateCurrentFile(filePath: string | undefined) {
    this._currentFilePath = filePath;
    if (filePath && fs.existsSync(filePath)) {
      this._currentFileContent = fs.readFileSync(filePath, 'utf-8');
    } else {
      this._currentFileContent = undefined;
    }

    this._view?.webview.postMessage({
      type: 'fileContext',
      fileName: filePath ? filePath.split('/').pop() : undefined,
    });
  }

  // -------------------------------------------------------------------------
  // Normal chat (OpenAI direct)
  // -------------------------------------------------------------------------

  private async _handleUserMessage(userText: string) {
    const apiKey = vscode.workspace.getConfiguration('pmNavigator').get<string>('openaiApiKey');
    if (!apiKey) {
      this._view?.webview.postMessage({
        type: 'error',
        text: 'APIキーが設定されていません。設定 > PM Navigator > OpenAI API Key を設定してください。',
      });
      return;
    }

    this._messages.push({ role: 'user', content: userText });
    this._view?.webview.postMessage({ type: 'userMessage', text: userText });
    this._view?.webview.postMessage({ type: 'thinking' });

    try {
      const openai = new OpenAI({ apiKey });

      const contextNote = this._currentFileContent
        ? `\n\n[現在開いているドキュメント: ${this._currentFilePath?.split('/').pop()}]\n\`\`\`\n${this._currentFileContent}\n\`\`\``
        : '';

      const tools: OpenAI.Chat.Completions.ChatCompletionTool[] = [
        {
          type: 'function',
          function: {
            name: 'update_document',
            description: 'ユーザーが「書いて」「反映して」「更新して」「追記して」「まとめて」などと言ったとき、現在開いているMarkdownドキュメントの内容を更新する',
            parameters: {
              type: 'object',
              properties: {
                content: { type: 'string', description: '更新後のMarkdownドキュメントの全文' },
                summary: { type: 'string', description: '何を更新したかの一言説明' },
              },
              required: ['content', 'summary'],
            },
          },
        },
      ];

      const response = await openai.chat.completions.create({
        model: 'gpt-4o',
        messages: [
          { role: 'system', content: SYSTEM_PROMPT + contextNote },
          ...this._messages,
        ],
        tools: this._currentFilePath ? tools : undefined,
        tool_choice: 'auto',
        max_tokens: 2000,
      });

      const choice = response.choices[0];

      if (choice.finish_reason === 'tool_calls' && choice.message.tool_calls) {
        const toolCall = choice.message.tool_calls[0] as OpenAI.Chat.Completions.ChatCompletionMessageToolCall;
        if (toolCall.type === 'function' && toolCall.function.name === 'update_document') {
          const args = JSON.parse(toolCall.function.arguments);
          await this._applyToDocument(args.content);
          const reply = `ドキュメントを更新しました。\n\n${args.summary}`;
          this._messages.push({ role: 'assistant', content: reply });
          this._view?.webview.postMessage({ type: 'assistantMessage', text: reply, updated: true });
          return;
        }
      }

      const reply = choice.message.content ?? '';
      this._messages.push({ role: 'assistant', content: reply });
      this._view?.webview.postMessage({ type: 'assistantMessage', text: reply });
    } catch (err: any) {
      this._view?.webview.postMessage({ type: 'error', text: `エラー: ${err.message}` });
    }
  }

  // -------------------------------------------------------------------------
  // Agent mode (agentcore server)
  // -------------------------------------------------------------------------

  private async _loadAgentList() {
    try {
      const res = await fetch(`${AGENT_SERVER_URL}/agents`);
      if (!res.ok) throw new Error('server not running');
      const agents = await res.json() as Array<{ id: string; label: string }>;
      this._view?.webview.postMessage({ type: 'agentList', agents });
    } catch {
      this._view?.webview.postMessage({ type: 'agentList', agents: [], error: 'agentcoreサーバーが起動していません' });
    }
  }

  private async _startAgentSession(agentType: string, initialMessage: string) {
    const apiKey = vscode.workspace.getConfiguration('pmNavigator').get<string>('openaiApiKey');
    if (!apiKey) {
      this._view?.webview.postMessage({ type: 'error', text: 'APIキーが設定されていません' });
      return;
    }

    this._view?.webview.postMessage({ type: 'userMessage', text: initialMessage });
    this._view?.webview.postMessage({ type: 'thinking' });

    try {
      const res = await fetch(`${AGENT_SERVER_URL}/session/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          agent_type: agentType,
          initial_message: initialMessage,
          api_key: apiKey,
          document_context: this._currentFileContent ?? '',
        }),
      });

      const data = await res.json() as any;

      if (!res.ok) {
        this._view?.webview.postMessage({ type: 'error', text: data.detail ?? 'エラーが発生しました' });
        return;
      }

      if (data.done) {
        await this._handleAgentResult(data.result);
        return;
      }

      this._agentSessionId = data.session_id;
      this._view?.webview.postMessage({ type: 'agentQuestion', text: data.question });
    } catch (err: any) {
      this._view?.webview.postMessage({ type: 'error', text: `agentcoreサーバーに接続できません: ${err.message}` });
    }
  }

  private async _handleAgentReply(userText: string) {
    if (!this._agentSessionId) return;

    this._view?.webview.postMessage({ type: 'userMessage', text: userText });
    this._view?.webview.postMessage({ type: 'thinking' });

    try {
      const res = await fetch(`${AGENT_SERVER_URL}/session/reply`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: this._agentSessionId, message: userText }),
      });

      const data = await res.json() as any;

      if (!res.ok) {
        this._view?.webview.postMessage({ type: 'error', text: data.detail ?? 'エラーが発生しました' });
        return;
      }

      if (data.done) {
        this._agentSessionId = undefined;
        await this._handleAgentResult(data.result);
        return;
      }

      this._view?.webview.postMessage({ type: 'agentQuestion', text: data.question });
    } catch (err: any) {
      this._view?.webview.postMessage({ type: 'error', text: `エラー: ${err.message}` });
    }
  }

  private async _handleAgentResult(result: Record<string, string>) {
    // 結果をMarkdownにフォーマット
    const lines: string[] = ['**エージェント完了 — 結果**', ''];
    for (const [key, value] of Object.entries(result)) {
      lines.push(`**${key}**: ${value}`);
    }
    const summary = lines.join('\n');

    this._view?.webview.postMessage({ type: 'agentResult', text: summary });

    // 現在のドキュメントに結果を追記するか確認
    if (this._currentFilePath) {
      const choice = await vscode.window.showInformationMessage(
        'エージェントの結果をドキュメントに追記しますか？',
        'はい', 'いいえ'
      );
      if (choice === 'はい') {
        const existing = fs.readFileSync(this._currentFilePath, 'utf-8');
        const appended = existing + '\n\n---\n\n## エージェント分析結果\n\n' + summary;
        await this._applyToDocument(appended);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Document update
  // -------------------------------------------------------------------------

  private async _applyToDocument(content: string) {
    if (!this._currentFilePath) return;
    const uri = vscode.Uri.file(this._currentFilePath);
    const doc = await vscode.workspace.openTextDocument(uri);
    const edit = new vscode.WorkspaceEdit();
    edit.replace(uri, new vscode.Range(0, 0, doc.lineCount, 0), content);
    await vscode.workspace.applyEdit(edit);
    vscode.window.showInformationMessage('ドキュメントを更新しました');
  }

  // -------------------------------------------------------------------------
  // HTML
  // -------------------------------------------------------------------------

  private _getHtml(): string {
    return `<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: var(--vscode-font-family);
    font-size: var(--vscode-font-size);
    color: var(--vscode-foreground);
    background: var(--vscode-sideBar-background);
    display: flex;
    flex-direction: column;
    height: 100vh;
  }
  #context-bar {
    padding: 6px 10px;
    background: var(--vscode-editorWidget-background);
    border-bottom: 1px solid var(--vscode-panel-border);
    font-size: 11px;
    color: var(--vscode-descriptionForeground);
    display: flex;
    align-items: center;
    gap: 6px;
  }
  #context-bar .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  #agent-bar {
    padding: 6px 10px;
    background: var(--vscode-editorWidget-background);
    border-bottom: 1px solid var(--vscode-panel-border);
    display: flex;
    gap: 6px;
    align-items: center;
  }
  #agent-bar select {
    flex: 1;
    background: var(--vscode-input-background);
    color: var(--vscode-input-foreground);
    border: 1px solid var(--vscode-input-border);
    border-radius: 4px;
    padding: 3px 6px;
    font-size: 11px;
  }
  #agent-bar button {
    background: var(--vscode-button-secondaryBackground);
    color: var(--vscode-button-secondaryForeground);
    border: none;
    border-radius: 4px;
    padding: 3px 8px;
    font-size: 11px;
    cursor: pointer;
    white-space: nowrap;
  }
  #agent-bar button:hover { opacity: 0.8; }
  #agent-status {
    font-size: 11px;
    padding: 4px 10px;
    background: var(--vscode-inputValidation-infoBackground);
    border-bottom: 1px solid var(--vscode-inputValidation-infoBorder);
    color: var(--vscode-foreground);
    display: none;
  }
  #messages {
    flex: 1;
    overflow-y: auto;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .message {
    max-width: 92%;
    padding: 8px 12px;
    border-radius: 8px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .message.user {
    align-self: flex-end;
    background: var(--vscode-button-background);
    color: var(--vscode-button-foreground);
  }
  .message.assistant {
    align-self: flex-start;
    background: var(--vscode-editorWidget-background);
    border: 1px solid var(--vscode-panel-border);
  }
  .message.agent-question {
    align-self: flex-start;
    background: var(--vscode-editorWidget-background);
    border: 2px solid var(--vscode-focusBorder);
  }
  .message.agent-result {
    align-self: flex-start;
    background: var(--vscode-editorWidget-background);
    border: 2px solid var(--vscode-charts-green);
    width: 92%;
  }
  .message.error {
    align-self: center;
    background: var(--vscode-inputValidation-errorBackground);
    border: 1px solid var(--vscode-inputValidation-errorBorder);
    color: var(--vscode-errorForeground);
    font-size: 11px;
  }
  .thinking {
    align-self: flex-start;
    color: var(--vscode-descriptionForeground);
    font-size: 11px;
    padding: 4px 10px;
  }
  .badge {
    display: inline-block;
    margin-top: 6px;
    padding: 2px 8px;
    font-size: 11px;
    border-radius: 4px;
  }
  .badge-updated { background: var(--vscode-charts-green); color: #fff; }
  .badge-agent { background: var(--vscode-focusBorder); color: #fff; }
  #input-area {
    padding: 8px;
    border-top: 1px solid var(--vscode-panel-border);
    display: flex;
    gap: 6px;
  }
  #input {
    flex: 1;
    background: var(--vscode-input-background);
    color: var(--vscode-input-foreground);
    border: 1px solid var(--vscode-input-border);
    border-radius: 4px;
    padding: 6px 8px;
    font-family: inherit;
    font-size: inherit;
    resize: none;
    min-height: 36px;
    max-height: 120px;
  }
  #input:focus { outline: 1px solid var(--vscode-focusBorder); }
  #send-btn {
    background: var(--vscode-button-background);
    color: var(--vscode-button-foreground);
    border: none;
    border-radius: 4px;
    padding: 0 12px;
    cursor: pointer;
    font-size: 16px;
  }
  #send-btn:hover { opacity: 0.8; }
  #clear-btn {
    background: transparent;
    color: var(--vscode-descriptionForeground);
    border: none;
    cursor: pointer;
    font-size: 11px;
    padding: 2px 4px;
  }
</style>
</head>
<body>
<div id="context-bar">
  <span class="dot" id="dot" style="background: var(--vscode-descriptionForeground)"></span>
  <span id="context-label">ドキュメントを開くと文脈が読み込まれます</span>
  <button id="clear-btn" style="margin-left:auto">クリア</button>
</div>
<div id="agent-bar">
  <select id="agent-select"><option value="">エージェントを選択...</option></select>
  <button id="agent-launch-btn">起動</button>
</div>
<div id="agent-status"></div>
<div id="messages"></div>
<div id="input-area">
  <textarea id="input" placeholder="メッセージを入力... (Shift+Enter で改行)" rows="1"></textarea>
  <button id="send-btn">↑</button>
</div>
<script>
  const vscode = acquireVsCodeApi();
  const messagesEl = document.getElementById('messages');
  const inputEl = document.getElementById('input');
  const sendBtn = document.getElementById('send-btn');
  const clearBtn = document.getElementById('clear-btn');
  const contextLabel = document.getElementById('context-label');
  const dot = document.getElementById('dot');
  const agentSelect = document.getElementById('agent-select');
  const agentLaunchBtn = document.getElementById('agent-launch-btn');
  const agentStatus = document.getElementById('agent-status');

  let thinkingEl = null;
  let agentMode = false;

  // エージェント一覧を読み込む
  vscode.postMessage({ type: 'loadAgents' });

  function addMessage(role, text, badge) {
    if (thinkingEl) { thinkingEl.remove(); thinkingEl = null; }
    const div = document.createElement('div');
    div.className = 'message ' + role;
    div.textContent = text;
    if (badge) {
      const b = document.createElement('span');
      b.className = 'badge ' + badge.cls;
      b.textContent = badge.text;
      div.appendChild(document.createElement('br'));
      div.appendChild(b);
    }
    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function showThinking() {
    thinkingEl = document.createElement('div');
    thinkingEl.className = 'thinking';
    thinkingEl.textContent = '考え中...';
    messagesEl.appendChild(thinkingEl);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function send() {
    const text = inputEl.value.trim();
    if (!text) return;
    if (agentMode) {
      vscode.postMessage({ type: 'send', text });
    } else {
      vscode.postMessage({ type: 'send', text });
    }
    inputEl.value = '';
    inputEl.style.height = 'auto';
  }

  agentLaunchBtn.onclick = async () => {
    const agentType = agentSelect.value;
    if (!agentType) { alert('エージェントを選択してください'); return; }
    const initialMsg = await promptInitialMessage();
    if (!initialMsg) return;
    agentMode = true;
    agentStatus.style.display = 'block';
    agentStatus.textContent = '🤖 エージェントモード稼働中...';
    inputEl.placeholder = 'エージェントへの返答を入力...';
    vscode.postMessage({ type: 'startAgent', agentType, initialMessage: initialMsg });
  };

  function promptInitialMessage() {
    return new Promise(resolve => {
      const text = window.prompt('エージェントへの最初のメッセージを入力してください（例: 機能を削るべきか迷っています）');
      resolve(text && text.trim() ? text.trim() : null);
    });
  }

  sendBtn.onclick = send;
  clearBtn.onclick = () => {
    agentMode = false;
    agentStatus.style.display = 'none';
    inputEl.placeholder = 'メッセージを入力... (Shift+Enter で改行)';
    vscode.postMessage({ type: 'clear' });
  };

  inputEl.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
  });
  inputEl.addEventListener('input', () => {
    inputEl.style.height = 'auto';
    inputEl.style.height = inputEl.scrollHeight + 'px';
  });

  window.addEventListener('message', e => {
    const msg = e.data;
    switch (msg.type) {
      case 'userMessage': addMessage('user', msg.text); break;
      case 'assistantMessage':
        addMessage('assistant', msg.text, msg.updated ? { cls: 'badge-updated', text: '✓ ドキュメント更新済み' } : null);
        break;
      case 'agentQuestion':
        addMessage('agent-question', msg.text, { cls: 'badge-agent', text: '🤖 エージェントからの質問' });
        break;
      case 'agentResult':
        agentMode = false;
        agentStatus.style.display = 'none';
        inputEl.placeholder = 'メッセージを入力... (Shift+Enter で改行)';
        addMessage('agent-result', msg.text, { cls: 'badge-updated', text: '✓ エージェント完了' });
        break;
      case 'error':
        addMessage('error', msg.text);
        agentMode = false;
        agentStatus.style.display = 'none';
        break;
      case 'thinking': showThinking(); break;
      case 'clear':
        messagesEl.innerHTML = '';
        break;
      case 'agentList':
        if (msg.error) {
          const opt = document.createElement('option');
          opt.disabled = true;
          opt.textContent = msg.error;
          agentSelect.appendChild(opt);
        } else {
          msg.agents.forEach(a => {
            const opt = document.createElement('option');
            opt.value = a.id;
            opt.textContent = a.label;
            agentSelect.appendChild(opt);
          });
        }
        break;
      case 'fileContext':
        if (msg.fileName) {
          contextLabel.textContent = msg.fileName + ' を文脈として読み込み中';
          dot.style.background = 'var(--vscode-charts-yellow)';
        } else {
          contextLabel.textContent = 'ドキュメントを開くと文脈が読み込まれます';
          dot.style.background = 'var(--vscode-descriptionForeground)';
        }
        break;
    }
  });
</script>
</body>
</html>`;
  }
}
