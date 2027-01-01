import { useLanguage } from '../language';
import type { PrimaryChatState, KnownPrimaryChat } from '../primary-chat';
import { useEffect, useState } from "react";
import {
  Bell,
  LayoutGrid,
  LifeBuoy,
  MessageSquarePlus,
  MoreHorizontal,
  PanelLeft,
  Plus,
  Search,
  Settings,
  Star,
  User,
  X,
} from "lucide-react";

import { SlavikAvatar, slavikAvatarStatusLabel, type SlavikAvatarState } from "./slavik-avatar";
import { useTargetState } from "./target-state";
import { targetStateProblems } from "../target-state";

export interface ChatItem {
  id: string;
  title: string;
  messageCount: number;
  chatMessageCount?: number;
  workspaceMessageCount?: number;
  date: string;
  group: "today" | "yesterday" | "older";
}

export interface FolderItem {
  id: string;
  name: string;
}

interface HistorySidebarProps {
  chats?: ChatItem[];
  folders?: FolderItem[];
  activeChatId?: string | null;
  primaryChat?: PrimaryChatState;
  primaryBusy?: boolean;
  primaryCanDesignate?: boolean;
  onSetPrimaryChat?: (id: string | null, observedPointer: KnownPrimaryChat) => void;
  onRefreshPrimaryChat?: () => void;
  onNewChat?: () => void;
  onSelectChat?: (id: string) => void;
  onDeleteChat?: (id: string) => void;
  onRenameChat?: (id: string) => void;
  onMoveChatToFolder?: (id: string, folderId: string | null) => void;
  onOpenSearch?: () => void;
  onOpenWorkspace?: () => void;
  onOpenSettings?: (section?: 'access') => void;
  onCreateFolder?: () => void;
  onCloseMobile?: () => void;
  className?: string;
  compact?: boolean;
  workspaceActive?: boolean;
  avatarState?: SlavikAvatarState;
}

const defaultChats: ChatItem[] = [];
const COMPACT_STORAGE_KEY = "slavikai.sidebar-compact";

const loadCompactPreference = (): boolean => {
  try {
    return window.localStorage.getItem(COMPACT_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
};

interface ChatGroupProps {
  label: string;
  items: ChatItem[];
  folders: FolderItem[];
  activeChatId?: string | null;
  primaryChat?: PrimaryChatState;
  primaryBusy?: boolean;
  primaryCanDesignate?: boolean;
  onSetPrimaryChat?: (id: string | null, observedPointer: KnownPrimaryChat) => void;
  hoveredChat: string | null;
  menuChatId: string | null;
  folderPickerChatId: string | null;
  formatDate: (dateStr: string) => string;
  onHoverChat: (id: string | null) => void;
  onSelectChat?: (id: string) => void;
  onDeleteChat?: (id: string) => void;
  onRenameChat?: (id: string) => void;
  onMoveChatToFolder?: (id: string, folderId: string | null) => void;
  onCreateFolder?: () => void;
  onToggleMenu: (id: string) => void;
  onOpenFolderPicker: (id: string) => void;
  onCloseMenus: () => void;
}

function ChatGroup({
  label,
  items,
  folders,
  activeChatId,
  primaryChat,
  primaryBusy,
  primaryCanDesignate,
  onSetPrimaryChat,
  hoveredChat,
  menuChatId,
  folderPickerChatId,
  formatDate,
  onHoverChat,
  onSelectChat,
  onDeleteChat,
  onRenameChat,
  onMoveChatToFolder,
  onCreateFolder,
  onToggleMenu,
  onOpenFolderPicker,
  onCloseMenus,
}: ChatGroupProps) {
  const { t } = useLanguage();
  if (items.length === 0) return null;
  const menuItemClass =
    "w-full px-3 py-2 text-left text-[12px] text-zinc-200 hover:bg-zinc-800 transition-colors";
  return (
    <div className="mb-3">
      <div className="px-5 py-1.5 text-[12px] text-zinc-500">{label}</div>
      {items.map((chat) => (
        <div
          key={chat.id}
          className={`group relative flex items-center gap-2 mx-2 px-3 py-2 rounded-lg cursor-pointer transition-colors ${
            activeChatId === chat.id ? "bg-zinc-700" : "hover:bg-zinc-800"
          }`}
          onClick={() => {
            onSelectChat?.(chat.id);
            onCloseMenus();
          }}
          onMouseEnter={() => onHoverChat(chat.id)}
          onMouseLeave={() => onHoverChat(null)}
        >
          <div className="flex-1 min-w-0">
            <div className="truncate py-0.5 text-sm text-zinc-200" title={formatDate(chat.date)}>
              {chat.title}
            </div>
          </div>

          <div
            className={`flex items-center gap-1 flex-shrink-0 transition-opacity group-focus-within:opacity-100 ${
              hoveredChat === chat.id || menuChatId === chat.id || folderPickerChatId === chat.id
                ? "opacity-100 pointer-events-auto"
                : "opacity-100 md:pointer-fine:opacity-0 md:pointer-fine:pointer-events-none md:pointer-fine:group-focus-within:opacity-100 md:pointer-fine:group-focus-within:pointer-events-auto"
            }`}
          >
            <button
              type="button"
              aria-label={t("Chat actions")}
              title={t("Chat actions")}
              onClick={(e) => {
                e.stopPropagation();
                onToggleMenu(chat.id);
              }}
              className="p-1 rounded text-zinc-500 hover:text-zinc-200 hover:bg-zinc-600 transition-colors cursor-pointer"
            >
              <MoreHorizontal className="w-3.5 h-3.5" />
            </button>
          </div>

          {menuChatId === chat.id ? (
            <div
              className="absolute right-2 top-10 z-20 w-44 rounded-lg bg-zinc-900 border border-zinc-800 shadow-xl shadow-black/40 py-1"
              onClick={(e) => e.stopPropagation()}
            >
              {primaryChat?.kind === 'known' && onSetPrimaryChat
                && (primaryChat.sessionId === chat.id || activeChatId === chat.id) ? (
                <button
                  type="button"
                  disabled={primaryBusy || (primaryChat.sessionId !== chat.id && !primaryCanDesignate)}
                  onClick={() => {
                    onSetPrimaryChat(primaryChat.sessionId === chat.id ? null : chat.id, primaryChat);
                    onCloseMenus();
                  }}
                  className={menuItemClass + " disabled:opacity-40"}
                  title={!primaryCanDesignate && primaryChat.sessionId !== chat.id
                    ? t("Reopen the selected chat before choosing it as primary.") : undefined}
                >
                  {t(primaryChat.sessionId === chat.id ? "Clear primary chat" : "Make primary chat")}
                </button>
              ) : null}
              <button
                onClick={() => {
                  onRenameChat?.(chat.id);
                  onCloseMenus();
                }}
                className={menuItemClass}
              >
                {t("Rename")}
              </button>
              <button onClick={() => onOpenFolderPicker(chat.id)} className={menuItemClass}>
                {t("Send to folder")}
              </button>
              <button
                onClick={() => {
                  onDeleteChat?.(chat.id);
                  onCloseMenus();
                }}
                className="w-full px-3 py-2 text-left text-[12px] text-zinc-200 hover:bg-zinc-800 hover:text-red-300 transition-colors"
              >
                {t("Delete chat")}
              </button>
            </div>
          ) : null}

          {folderPickerChatId === chat.id ? (
            <div
              className="absolute right-2 top-10 z-20 w-48 rounded-lg bg-zinc-900 border border-zinc-800 shadow-xl shadow-black/40 py-1"
              onClick={(e) => e.stopPropagation()}
            >
              <button
                onClick={() => {
                  onMoveChatToFolder?.(chat.id, null);
                  onCloseMenus();
                }}
                className={menuItemClass}
              >
                {t("No folder")}
              </button>
              {folders.length > 0 ? (
                folders.map((folder) => (
                  <button
                    key={folder.id}
                    onClick={() => {
                      onMoveChatToFolder?.(chat.id, folder.id);
                      onCloseMenus();
                    }}
                    className={menuItemClass}
                  >
                    {folder.name}
                  </button>
                ))
              ) : (
                <button
                  onClick={() => {
                    onCreateFolder?.();
                    onCloseMenus();
                  }}
                  className="w-full px-3 py-2 text-left text-[12px] text-zinc-400 hover:bg-zinc-800 transition-colors"
                >
                  {t("Create folder")}
                </button>
              )}
            </div>
          ) : null}
        </div>
      ))}
    </div>
  );
}

export function HistorySidebar({
  chats = defaultChats,
  folders = [],
  activeChatId,
  primaryChat,
  primaryBusy = false,
  primaryCanDesignate = false,
  onSetPrimaryChat,
  onRefreshPrimaryChat,
  onNewChat,
  onSelectChat,
  onDeleteChat,
  onRenameChat,
  onMoveChatToFolder,
  onOpenSearch,
  onOpenWorkspace,
  onOpenSettings,
  onCreateFolder,
  onCloseMobile,
  className = "",
  compact = false,
  workspaceActive = false,
  avatarState = "idle",
}: HistorySidebarProps) {
  const { language, t } = useLanguage();
  const [hoveredChat, setHoveredChat] = useState<string | null>(null);
  const [menuChatId, setMenuChatId] = useState<string | null>(null);
  const [folderPickerChatId, setFolderPickerChatId] = useState<string | null>(null);
  const [accountView, setAccountView] = useState<null | 'menu' | 'notifications' | 'feedback' | 'support'>(null);
  // Automatic account notifications: only real computer/browser
  // setup problems, counted in the badge. Fetched on mount/focus.
  const { load: targetLoad, reload: reloadTarget } = useTargetState();
  const problems = targetLoad.kind === 'loaded'
    ? targetStateProblems(targetLoad.fact, new Date())
    : targetLoad.kind === 'failed'
      ? [{ id: 'bridge' as const, text: 'Состояние компьютера неизвестно: ответ не получен.' }]
      : [];
  // Desktop collapse is a local preference; the prop only seeds it.
  const [collapsed, setCollapsed] = useState<boolean>(
    () => compact || loadCompactPreference(),
  );
  const hasChats = chats.length > 0;
  const hasFolders = folders.length > 0;

  const toggleCollapsed = () => {
    setCollapsed((current) => {
      try {
        window.localStorage.setItem(COMPACT_STORAGE_KEY, current ? "0" : "1");
      } catch {
        // Storage may be unavailable; collapse still applies this session.
      }
      return !current;
    });
  };

  useEffect(() => {
    if (!menuChatId && !folderPickerChatId) {
      return;
    }
    const handleClick = () => {
      setMenuChatId(null);
      setFolderPickerChatId(null);
    };
    document.addEventListener("click", handleClick);
    return () => {
      document.removeEventListener("click", handleClick);
    };
  }, [menuChatId, folderPickerChatId]);

  const primaryId = primaryChat?.kind === 'known' ? primaryChat.sessionId : null;
  const primaryItem = chats.find(c=>c.id === primaryId);
  const todayChats = chats.filter((c) => c.group === "today" && c.id !== primaryId);
  const yesterdayChats = chats.filter((c) => c.group === "yesterday" && c.id !== primaryId);
  const olderChats = chats.filter((c) => c.group === "older" && c.id !== primaryId);
  const workspaceButtonLabel = t(workspaceActive ? "Close Computer" : "Computer");
  const badge = problems.length > 0 ? (
    <span
      aria-label={`${problems.length}`}
      className="ml-auto inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-amber-400 px-1 text-[11px] font-semibold text-zinc-900"
    >
      {problems.length}
    </span>
  ) : null;
  const accountPanelClass =
    "fixed bottom-16 left-3 z-40 w-72 max-w-[calc(100vw-24px)] rounded-2xl border border-zinc-800 bg-zinc-900 p-2 shadow-xl shadow-black/40";
  const accountMenuItemClass =
    "flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-[13px] text-zinc-200 hover:bg-zinc-800 transition-colors";
  const accountPanel = accountView === 'menu' ? (
    <div role="menu" aria-label={t("Account")} className={accountPanelClass}>
      <button type="button" role="menuitem" className={accountMenuItemClass}
        onClick={() => setAccountView('feedback')}>
        <MessageSquarePlus className="h-4 w-4 text-zinc-400" />
        {t("Send feedback")}
      </button>
      <button type="button" role="menuitem" className={accountMenuItemClass}
        onClick={() => { reloadTarget(); setAccountView('notifications'); }}>
        <Bell className="h-4 w-4 text-zinc-400" />
        {t("Notifications")}
        {badge}
      </button>
      <button type="button" role="menuitem" className={accountMenuItemClass}
        onClick={() => setAccountView('support')}>
        <LifeBuoy className="h-4 w-4 text-zinc-400" />
        {t("Support")}
      </button>
      <button type="button" role="menuitem" className={accountMenuItemClass}
        onClick={() => { setAccountView(null); onOpenSettings?.(); }}>
        <User className="h-4 w-4 text-zinc-400" />
        {t("Account")}
      </button>
    </div>
  ) : accountView !== null ? (
    <div
      role="dialog"
      aria-label={t(accountView === 'notifications' ? "Notifications" : accountView === 'feedback' ? "Send feedback" : "Support")}
      className={`${accountPanelClass} p-4`}
    >
      <div className="mb-2 flex items-center justify-between">
        <span className="text-sm font-medium text-zinc-100">
          {t(accountView === 'notifications' ? "Notifications" : accountView === 'feedback' ? "Send feedback" : "Support")}
        </span>
        <button
          type="button"
          onClick={() => setAccountView(null)}
          aria-label={t("Close")}
          className="rounded-lg p-1 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
      {accountView === 'notifications' ? (
        targetLoad.kind === 'loading' ? (
          <p className="text-xs text-zinc-500">{t("Checking…")}</p>
        ) : problems.length === 0 ? (
          <p className="text-xs text-zinc-500">{t("No active notifications.")}</p>
        ) : (
          <div className="space-y-3">
            {problems.map((problem) => (
              <div key={problem.id} className="space-y-1.5">
                <p className="text-xs leading-5 text-amber-200/90">{problem.text}</p>
                <button
                  type="button"
                  className="text-xs font-medium text-zinc-100 underline underline-offset-2 hover:text-white"
                  onClick={() => { setAccountView(null); onOpenSettings?.('access'); }}
                >
                  {t("Open Access and environment")}
                </button>
              </div>
            ))}
          </div>
        )
      ) : (
        <p className="text-xs leading-5 text-zinc-400">
          {t(accountView === 'feedback'
            ? "Feedback channel is not set up on this server yet."
            : "Support channel is not set up on this server yet.")}
        </p>
      )}
    </div>
  ) : null;

  if (collapsed) {
    const iconButtonClass =
      "mb-1 flex h-9 w-9 items-center justify-center rounded-lg text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 transition-colors";
    return (
      <div className={`flex h-full w-full flex-col items-center bg-sidebar py-3 md:w-[64px] ${className}`}>
        <div className="mb-3 flex items-center justify-center" title={slavikAvatarStatusLabel(avatarState, language)}>
          <SlavikAvatar state={avatarState} size={46} />
          <span role="status" aria-live="polite" className="sr-only">
            {slavikAvatarStatusLabel(avatarState, language)}
          </span>
        </div>
        <button
          onClick={toggleCollapsed}
          className={iconButtonClass}
          title={t("Expand sidebar")}
          aria-label={t("Expand sidebar")}
          aria-expanded={false}
        >
          <PanelLeft className="h-4 w-4" />
        </button>
        {primaryItem && (
          <button type="button" onClick={()=>onSelectChat?.(primaryItem.id)}
            className={iconButtonClass} title={t("Primary chat")}
            aria-label={t("Primary chat")} aria-pressed={activeChatId === primaryItem.id}>
            <Star className="h-4 w-4" />
          </button>
        )}
        <button
          onClick={onNewChat}
          className={iconButtonClass}
          title={t("New Chat")}
          aria-label={t("New Chat")}
        >
          <Plus className="h-4 w-4" />
        </button>
        <button
          onClick={onOpenSearch}
          className={iconButtonClass}
          title={t("Search")}
          aria-label={t("Search")}
        >
          <Search className="h-4 w-4" />
        </button>
        <button
          onClick={onOpenWorkspace}
          className={`${iconButtonClass} ${workspaceActive ? "bg-zinc-700 text-zinc-200" : ""}`}
          title={workspaceButtonLabel}
          aria-label={workspaceButtonLabel}
          aria-pressed={workspaceActive}
        >
          <LayoutGrid className="h-4 w-4" />
        </button>
        <div className="mt-auto">
          <button
            onClick={() => { reloadTarget(); setAccountView((view) => (view === null ? 'menu' : null)); }}
            className={`${iconButtonClass} relative`}
            title={t("Account")}
            aria-label={t("Account")}
            aria-expanded={accountView !== null}
          >
            <User className="h-4 w-4" />
            {problems.length > 0 ? (
              <span className="absolute -right-0.5 -top-0.5 inline-flex h-4 min-w-4 items-center justify-center rounded-full bg-amber-400 px-0.5 text-[10px] font-semibold text-zinc-900">
                {problems.length}
              </span>
            ) : null}
          </button>
          <button
            onClick={() => onOpenSettings?.()}
            className={iconButtonClass}
            title={t("Settings")}
            aria-label={t("Settings")}
          >
            <Settings className="h-4 w-4" />
          </button>
        </div>
        {accountPanel}
      </div>
    );
  }

  const formatDate = (dateStr: string) => {
    try {
      const d = new Date(dateStr);
      return d.toLocaleString(language === "ru" ? "ru-RU" : "en-US", {
        month: "numeric",
        day: "numeric",
        year: "numeric",
        hour: "numeric",
        minute: "2-digit",
        hour12: language !== "ru",
      });
    } catch {
      return dateStr;
    }
  };

  const closeMenus = () => {
    setMenuChatId(null);
    setFolderPickerChatId(null);
  };

  const groupProps = {
    folders,
    activeChatId,
    primaryChat,
    primaryBusy,
    primaryCanDesignate,
    onSetPrimaryChat,
    hoveredChat,
    menuChatId,
    folderPickerChatId,
    formatDate,
    onHoverChat: setHoveredChat,
    onSelectChat,
    onDeleteChat,
    onRenameChat,
    onMoveChatToFolder,
    onCreateFolder,
    onToggleMenu: (id: string) => {
      setFolderPickerChatId(null);
      setMenuChatId((prev) => (prev === id ? null : id));
    },
    onOpenFolderPicker: (id: string) => {
      setMenuChatId(null);
      setFolderPickerChatId(id);
    },
    onCloseMenus: closeMenus,
  };

  const navRowClass =
    "flex items-center gap-3 w-full px-3 py-2 rounded-lg text-[13px] text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 transition-colors cursor-pointer";

  return (
    <div className={`flex flex-col h-full w-full bg-sidebar md:w-[260px] ${className}`}>
      {/* Slavik himself: one large round avatar + live status text.
          This is the single aria status for the avatar state. */}
      <div className="relative px-5 pb-3 pt-5">
        <div className="flex flex-col items-center text-center">
          <SlavikAvatar state={avatarState} size={92} />
          <span className="mt-2.5 text-[15px] font-medium text-zinc-200">SlavikAI</span>
          <span role="status" aria-live="polite" className="mt-0.5 text-xs text-zinc-500">
            {slavikAvatarStatusLabel(avatarState, language)}
          </span>
        </div>
        <div className="absolute right-3 top-3 flex items-center gap-1">
          <button
            type="button"
            onClick={toggleCollapsed}
            aria-label={t("Collapse sidebar")}
            title={t("Collapse sidebar")}
            aria-expanded={true}
            className="hidden rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 transition-colors md:block"
          >
            <PanelLeft className="h-4 w-4" />
          </button>
          {onCloseMobile ? (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label={t("Close navigation")}
              title={t("Close navigation")}
              className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 md:hidden"
            >
              <X className="h-4 w-4" />
            </button>
          ) : null}
        </div>
      </div>

      {/* Quick actions: New Chat is a quiet row like the rest. */}
      <div className="px-2 mb-2 space-y-0.5">
        <button onClick={onNewChat} className={navRowClass}>
          <Plus className="w-4 h-4" />
          {t("New Chat")}
        </button>
        <button onClick={onOpenSearch} className={navRowClass}>
          <Search className="w-4 h-4" />
          {t("Search")}
        </button>
        <button
          onClick={onOpenWorkspace}
          className={`${navRowClass} ${workspaceActive ? "bg-zinc-700 text-zinc-200" : ""}`}
          aria-pressed={workspaceActive}
        >
          <LayoutGrid className="w-4 h-4" />
          {t("Computer")}
        </button>
      </div>

      {/* Folders section only exists when there are folders. */}
      {hasFolders ? (
        <div className="px-2 mb-2">
          <div className="flex items-center justify-between px-3 py-1.5">
            <span className="text-[12px] text-zinc-500">{t("Folders")}</span>
            <button
              onClick={onCreateFolder}
              className="p-1 rounded text-zinc-500 hover:text-zinc-200 hover:bg-zinc-800 transition-colors cursor-pointer"
              title={t("Create folder")}
              aria-label={t("Create folder")}
            >
              <Plus className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="space-y-0.5">
            {folders.map((folder) => (
              <div
                key={folder.id}
                className="rounded-lg px-3 py-1.5 text-[13px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 transition-colors"
              >
                {folder.name}
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {/* Chats */}
      <div className="flex-1 overflow-y-auto" data-scrollbar="always">
        {(primaryChat?.kind === 'unavailable' || (primaryId && !primaryItem)) && onRefreshPrimaryChat ? (
          <button type="button" disabled={primaryBusy} onClick={onRefreshPrimaryChat}
            className="px-5 py-2 text-xs text-zinc-400 hover:text-zinc-100">
            {t("Primary chat unavailable. Refresh.")}
          </button>
        ) : null}
        {hasChats ? (
          <>
            {primaryItem ? (
              <ChatGroup label={t("Primary chat")} items={[primaryItem]} {...groupProps} />
            ) : null}
            <ChatGroup label={t("Today")} items={todayChats} {...groupProps} />
            <ChatGroup label={t("Yesterday")} items={yesterdayChats} {...groupProps} />
            <ChatGroup label={t("Older")} items={olderChats} {...groupProps} />
          </>
        ) : (
          <div className="px-5 py-6 text-[12px] text-zinc-500">{t("No chats yet")}</div>
        )}
      </div>

      {/* Bottom section */}
      <div className="px-2 py-3">
        <button
          onClick={() => { reloadTarget(); setAccountView((view) => (view === null ? 'menu' : null)); }}
          className={navRowClass}
          aria-expanded={accountView !== null}
        >
          <User className="w-4 h-4" />
          {t("Account")}
          {badge}
        </button>
        <button onClick={() => onOpenSettings?.()} className={navRowClass}>
          <Settings className="w-4 h-4" />
          {t("Settings")}
        </button>
      </div>
      {accountPanel}
    </div>
  );
}
