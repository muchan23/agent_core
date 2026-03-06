import * as vscode from 'vscode';
import * as fs from 'fs';
import * as path from 'path';

export type NodeCategory = 'philosophy' | 'design' | 'detail' | 'file' | 'root';

const CATEGORY_CONFIG: Record<string, { label: string; icon: string; order: number }> = {
  '哲学': { label: '哲学 — Why', icon: '$(lightbulb)', order: 0 },
  '設計': { label: '設計 — What', icon: '$(map)', order: 1 },
  '個別設計': { label: '個別設計 — How', icon: '$(tools)', order: 2 },
};

export class PmNode extends vscode.TreeItem {
  constructor(
    public readonly label: string,
    public readonly collapsibleState: vscode.TreeItemCollapsibleState,
    public readonly fsPath?: string,
    public readonly isCategory: boolean = false,
    public readonly isCurrent: boolean = false
  ) {
    super(label, collapsibleState);

    if (fsPath && !isCategory) {
      this.resourceUri = vscode.Uri.file(fsPath);
      this.command = {
        command: 'vscode.open',
        title: 'Open',
        arguments: [vscode.Uri.file(fsPath)],
      };
      this.contextValue = 'pmFile';
    }

    if (isCategory) {
      this.contextValue = 'pmCategory';
    }

    if (isCurrent) {
      this.description = '← 今ここ';
      this.highlight();
    }
  }

  private highlight() {
    this.iconPath = new vscode.ThemeIcon('circle-filled', new vscode.ThemeColor('charts.yellow'));
  }
}

export class PmTreeProvider implements vscode.TreeDataProvider<PmNode> {
  private _onDidChangeTreeData = new vscode.EventEmitter<PmNode | undefined | null | void>();
  readonly onDidChangeTreeData = this._onDidChangeTreeData.event;

  private currentFilePath: string | undefined;

  constructor(private workspaceRoot: string | undefined) {}

  refresh(): void {
    this._onDidChangeTreeData.fire();
  }

  setCurrentFile(filePath: string | undefined): void {
    this.currentFilePath = filePath;
    this._onDidChangeTreeData.fire();
  }

  getTreeItem(element: PmNode): vscode.TreeItem {
    return element;
  }

  getChildren(element?: PmNode): PmNode[] {
    if (!this.workspaceRoot) {
      return [];
    }

    if (!element) {
      return this.getCategoryNodes();
    }

    if (element.isCategory && element.fsPath) {
      return this.getFileNodes(element.fsPath);
    }

    return [];
  }

  private getCategoryNodes(): PmNode[] {
    const root = this.workspaceRoot!;
    const entries = fs.existsSync(root) ? fs.readdirSync(root) : [];

    const categories = entries
      .filter(name => {
        const fullPath = path.join(root, name);
        return fs.statSync(fullPath).isDirectory() && CATEGORY_CONFIG[name];
      })
      .sort((a, b) => (CATEGORY_CONFIG[a]?.order ?? 99) - (CATEGORY_CONFIG[b]?.order ?? 99))
      .map(name => {
        const config = CATEGORY_CONFIG[name];
        const fullPath = path.join(root, name);
        const hasCurrent = this.isCurrentUnder(fullPath);
        const node = new PmNode(
          config.icon + ' ' + config.label,
          vscode.TreeItemCollapsibleState.Expanded,
          fullPath,
          true,
          false
        );
        if (hasCurrent) {
          node.description = '← 思考中';
          node.iconPath = new vscode.ThemeIcon('circle-filled', new vscode.ThemeColor('charts.yellow'));
        }
        return node;
      });

    // 未分類フォルダも表示
    const others = entries
      .filter(name => {
        const fullPath = path.join(root, name);
        return fs.statSync(fullPath).isDirectory() && !CATEGORY_CONFIG[name] && !name.startsWith('.');
      })
      .map(name => {
        const fullPath = path.join(root, name);
        const node = new PmNode(
          '$(folder) ' + name,
          vscode.TreeItemCollapsibleState.Collapsed,
          fullPath,
          true
        );
        return node;
      });

    return [...categories, ...others];
  }

  private getFileNodes(dirPath: string): PmNode[] {
    if (!fs.existsSync(dirPath)) return [];

    const entries = fs.readdirSync(dirPath);
    return entries
      .filter(name => !name.startsWith('.'))
      .map(name => {
        const fullPath = path.join(dirPath, name);
        const stat = fs.statSync(fullPath);
        const isCurrent = this.currentFilePath === fullPath;

        if (stat.isDirectory()) {
          const node = new PmNode(
            '$(folder) ' + name,
            vscode.TreeItemCollapsibleState.Collapsed,
            fullPath,
            true
          );
          if (this.isCurrentUnder(fullPath)) {
            node.description = '← 思考中';
          }
          return node;
        }

        return new PmNode(
          name,
          vscode.TreeItemCollapsibleState.None,
          fullPath,
          false,
          isCurrent
        );
      });
  }

  private isCurrentUnder(dirPath: string): boolean {
    if (!this.currentFilePath) return false;
    return this.currentFilePath.startsWith(dirPath + path.sep) || this.currentFilePath === dirPath;
  }
}
