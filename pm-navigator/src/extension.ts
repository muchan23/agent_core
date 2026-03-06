import * as vscode from 'vscode';
import * as path from 'path';
import * as fs from 'fs';
import { PmTreeProvider } from './pmTreeProvider';
import { ChatViewProvider } from './chatViewProvider';

export function activate(context: vscode.ExtensionContext) {
  const workspaceRoot = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;

  const treeProvider = new PmTreeProvider(workspaceRoot);

  const treeView = vscode.window.createTreeView('pmThinkingMap', {
    treeDataProvider: treeProvider,
    showCollapseAll: true,
  });

  // チャットパネル
  const chatProvider = new ChatViewProvider(context.extensionUri);
  const chatView = vscode.window.registerWebviewViewProvider('pmChat', chatProvider);

  // アクティブなエディタが変わったら現在地を更新
  const onEditorChange = vscode.window.onDidChangeActiveTextEditor(editor => {
    const filePath = editor?.document.uri.fsPath;
    treeProvider.setCurrentFile(filePath);
    chatProvider.updateCurrentFile(filePath);
  });

  // 起動時にも現在地をセット
  const initialFile = vscode.window.activeTextEditor?.document.uri.fsPath;
  treeProvider.setCurrentFile(initialFile);
  chatProvider.updateCurrentFile(initialFile);

  // コマンド: リフレッシュ
  const refreshCmd = vscode.commands.registerCommand('pm-navigator.refresh', () => {
    treeProvider.refresh();
  });

  // コマンド: ノード追加
  const addNodeCmd = vscode.commands.registerCommand('pm-navigator.addNode', async () => {
    if (!workspaceRoot) {
      vscode.window.showErrorMessage('ワークスペースを開いてください');
      return;
    }

    const categories = ['哲学', '設計', '個別設計'];
    const category = await vscode.window.showQuickPick(categories, {
      placeHolder: 'どの階層に追加しますか？',
    });
    if (!category) return;

    const fileName = await vscode.window.showInputBox({
      placeHolder: 'ファイル名を入力（例: ミッション.md）',
    });
    if (!fileName) return;

    const dirPath = path.join(workspaceRoot, category);
    if (!fs.existsSync(dirPath)) {
      fs.mkdirSync(dirPath, { recursive: true });
    }

    const filePath = path.join(dirPath, fileName.endsWith('.md') ? fileName : fileName + '.md');
    if (!fs.existsSync(filePath)) {
      fs.writeFileSync(filePath, `# ${path.basename(filePath, '.md')}\n\n`);
    }

    await vscode.window.showTextDocument(vscode.Uri.file(filePath));
    treeProvider.refresh();
  });

  context.subscriptions.push(treeView, chatView, onEditorChange, refreshCmd, addNodeCmd);
}

export function deactivate() {}
