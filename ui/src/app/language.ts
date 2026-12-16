import { useSyncExternalStore } from 'react';

const key = 'slavikai.ui.language';
const changed = 'slavikai:language';
export type Language = 'en' | 'ru';

function readLanguage(): Language {
  try { return window.localStorage.getItem(key) === 'ru' ? 'ru' : 'en'; }
  catch { return 'en'; }
}

let current = readLanguage();

function publish(language: Language) {
  current = language;
  document.documentElement.lang = current;
  window.dispatchEvent(new Event(changed));
}

export function setLanguage(language: Language) {
  let saved = true;
  try { window.localStorage.setItem(key, language); }
  catch { saved = false; }
  publish(language);
  return saved;
}

function subscribe(update: () => void) {
  window.addEventListener(changed, update);
  return () => window.removeEventListener(changed, update);
}

export function useLanguage() {
  const language = useSyncExternalStore(subscribe, () => current);
  return { language, t: (text: string) => language === 'ru' && Object.prototype.hasOwnProperty.call(russian, text)
    ? russian[text] : text };
}

export function connectLanguage() {
  const sync = (event: StorageEvent) => {
    if (event.key === key || event.key === null) publish(readLanguage());
  };
  publish(readLanguage());
  window.addEventListener('storage', sync);
  return () => window.removeEventListener('storage', sync);
}

const russian: Readonly<Record<string, string>> = {
  "Settings": "Настройки",
  "Refresh": "Обновить",
  "Save changes": "Сохранить",
  "Saving...": "Сохранение…",
  "Close": "Закрыть",
  "Loading settings...": "Загрузка настроек…",
  "Settings saved.": "Настройки сохранены.",
  "No changes to save.": "Нет изменений для сохранения.",
  "Models and connections": "Модели и подключения",
  "Personalization": "Персонализация",
  "Appearance": "Внешний вид",
  "Message input": "Ввод сообщений",
  "Memory": "Память",
  "Chat data": "Данные чатов",
  "Access and environment": "Доступ и среда",
  "Developer": "Разработка",
  "Developer view": "Для разработчиков",
  "Language": "Язык",
  "Applies immediately in this browser.": "Применяется сразу в этом браузере.",
  "Language changed for this tab only.": "Язык изменён только для этой вкладки.",
  "Response style": "Стиль ответов",
  "Applies to your next browser chat request. Existing runs keep their original preferences.": "Действует со следующего сообщения в браузере. Текущие задачи сохранят прежние настройки.",
  "Balanced": "Сбалансированный",
  "Default mix of concise answers and useful context.": "Краткие ответы с полезными пояснениями.",
  "Professional": "Деловой",
  "More formal tone with structured and direct wording.": "Структурированные ответы в деловом тоне.",
  "Technical": "Технический",
  "Prioritizes precision, implementation details, and engineering vocabulary.": "Точные формулировки, технические термины и детали реализации.",
  "Friendly": "Дружелюбный",
  "Warmer wording while keeping the same assistant behavior.": "Более тёплый тон при том же поведении ассистента.",
  "Casual": "Неформальный",
  "More conversational phrasing for low-friction everyday use.": "Разговорный стиль для повседневных задач.",
  "Your instructions": "Ваши инструкции",
  "Custom instructions": "Личные инструкции",
  "Private instructions for your next browser chat request. System policy and approvals still apply.": "Действуют со следующего сообщения в браузере. Правила безопасности сохраняются.",
  "These instructions apply to your browser chats, below system policy. They do not grant tool permissions or replace task approvals.": "Инструкции не дают доступа к инструментам и не заменяют подтверждение действий.",
  "Save your private instructions...": "Как Славику отвечать вам?",
  "Theme": "Тема",
  "Choose the app background style.": "Выберите фон приложения.",
  "Default": "Стандартная",
  "Current dark UI with the existing panel tones.": "Тёмный фон с выделенными панелями.",
  "Pure black app and chat background for OLED screens.": "Чёрный фон приложения и чата для экранов OLED.",
  "Long paste handling": "Вставка длинного текста",
  "Decide when large pasted text should become a file attachment in the message composer.": "Выберите, когда оформлять вставленный текст как вложение.",
  "Convert long paste to file": "Преобразовывать длинный текст в файл",
  "Applies to the message composer before sending.": "Преобразование происходит до отправки сообщения.",
  "Advanced input settings": "Дополнительные настройки ввода",
  "Treat pasted text as a file when longer than": "Преобразовывать в файл, если символов больше",
  "Long paste threshold (characters)": "Порог длины текста в символах",
  "New Chat": "Новый чат",
  "Search": "Поиск",
  "Computer": "Компьютер",
  "Close Computer": "Закрыть компьютер",
  "Folders": "Папки",
  "Create folder": "Создать папку",
  "No folders yet": "Папок пока нет",
  "Chats": "Чаты",
  "Today": "Сегодня",
  "Yesterday": "Вчера",
  "Older": "Ранее",
  "No chats yet": "Чатов пока нет",
  "Rename": "Переименовать",
  "Send to folder": "Переместить в папку",
  "No folder": "Без папки",
  "Start a conversation": "Начните разговор",
  "Ask a question or describe a task. SlavikAI answers here, and the Computer panel shows what a running task is doing.": "Задайте вопрос или опишите задачу. Следить за её выполнением можно в панели «Компьютер».",
  "Actions": "Действия",
  "Add file": "Добавить файл",
  "Remove attachment": "Убрать вложение",
  "Web search": "Поиск в интернете",
  "Canvas": "Холст",
  "Type your message... (Shift+Enter for new line)": "Сообщение… (Shift+Enter для новой строки)",
  "Undo": "Отменить",
  "Memory and privacy": "Память и конфиденциальность",
  "Installation processing settings and your chat data have separate scopes.": "Настройки обработки действуют на весь сервер. История чатов принадлежит вам.",
  "Read only": "Только просмотр",
  "Memory writes require a preview and a separate explicit confirmation in the chat.": "Перед сохранением Славик покажет запись и запросит подтверждение в чате.",
  "Local embeddings": "Локальный поиск по смыслу",
  "Remote embeddings: OpenAI": "Поиск по смыслу через OpenAI",
  "Processes embeddings locally using downloaded model files. Chat remains available without semantic search.": "Поиск выполняется на сервере с помощью загруженной модели. Без неё чат продолжит работать.",
  "Sends text for indexing and search queries to OpenAI.": "Тексты для индексации и поисковые запросы отправляются в OpenAI.",
  "Selections below take effect after saving.": "Изменения вступят в силу после сохранения.",
  "The owner manages installation settings. Use Chat data to export or import your chats.": "Сервером управляет владелец. Экспорт и импорт доступны в разделе «Данные чатов».",
  "Memory processing settings are unavailable.": "Настройки обработки памяти недоступны.",
  "Your Memory": "Сохранённая память",
  "Reload Memory": "Обновить память",
  "Saved Memory for your account, including retired items. No model or active chat is required.": "Здесь собраны ваши записи, включая архивные. Для просмотра не нужны модель и открытый чат.",
  "Delete removes only the selected saved item and its Memory search vector. Chat history, inbox, preferences, traces and backups remain. Existing chat context may still contain a copy. This is not secure disk erasure.": "Удаляются выбранная запись и её поисковый вектор. История, входящие, настройки, журналы и резервные копии сохранятся. Копия может остаться в текущем чате. Полное стирание с диска не гарантируется.",
  "Loading Memory…": "Загрузка памяти…",
  "Preparing deletion preview…": "Подготовка к удалению…",
  "No saved Memory items.": "Сохранённых записей пока нет.",
  "Review deletion": "Проверить перед удалением",
  "Deletion preview": "Проверка перед удалением",
  "Delete this Memory item?": "Удалить эту запись?",
  "This permanently removes this saved item and its Memory search vector. The retained data listed above is unchanged. Confirmation expires after five minutes.": "Запись и её поисковый вектор будут удалены безвозвратно. Остальные перечисленные выше данные сохранятся. Подтверждение действует пять минут.",
  "Deleting…": "Удаление…",
  "Confirm delete": "Подтвердить удаление",
  "Cancel deletion": "Отменить удаление",
  "Load more Memory": "Показать ещё",
  "Memory behavior": "Сохранение в память",
  "Memory writes require a separate preview and explicit confirmation.": "Каждая запись требует предварительного просмотра и подтверждения.",
  "Global": "Для всех",
  "Inbox retention window": "Срок хранения входящих записей",
  "Applies only to inbox entries, not chat history, confirmed Memory, or vectors.": "Срок действует только для входящих записей. История чатов, подтверждённая память и векторы сохраняются.",
  "Installation": "Весь сервер",
  "Semantic search processing": "Поиск по смыслу",
  "Choose local processing or explicitly opt in to remote embeddings.": "Выберите обработку на сервере или разрешите передачу данных внешнему сервису.",
  "Local model availability": "Локальная модель",
  "Advanced memory settings": "Дополнительные настройки памяти",
  "Export chats": "Экспорт чатов",
  "Import chats": "Импорт чатов",
  "Chat access and environment": "Доступ и среда чата",
  "Current chat": "Текущий чат",
  "Permissions belong to the selected chat and its execution environment.": "Разрешения относятся к выбранному чату и его среде выполнения.",
  "Use the existing chat controls to inspect tools, policy and model qualification. Opening this screen does not grant access or approve a task.": "В чате можно проверить инструменты, права и возможности модели. Просмотр настроек не выдаёт разрешений.",
  "Task approvals stay with the action in the chat. Desktop is an explicit host environment with its own policy and approvals.": "Подтверждения привязаны к действиям в чате. Для работы на компьютере действуют отдельные правила.",
  "Open chat controls": "Настроить текущий чат",
  "Choose a chat first to use its controls.": "Сначала выберите чат.",
  "Saved Desktop rules": "Правила работы на компьютере",
  "Inspect your saved Desktop policy without changing access.": "Просмотр сохранённых правил без изменения прав доступа.",
  "Your saved rules": "Ваши правила",
  "Show saved Desktop rules": "Показать правила",
  "Connection checks": "Проверка подключений",
  "Provider connections": "Подключения к провайдерам",
  "Add provider": "Добавить провайдера",
  "Default chat model": "Модель для новых чатов",
  "Speech backend": "Обработка речи",
  "Semantic search availability": "Доступность поиска по смыслу",
  "Semantic search is off. Chat remains available.": "Поиск по смыслу отключён. Чат доступен.",
  "Why?": "Почему?",
  "Dismiss notice": "Скрыть",
  "Recheck semantic search": "Проверить поиск по смыслу",
  "Starting model setup…": "Подготовка модели…",
  "Activate local model": "Включить локальную модель",
  "Retry model setup": "Повторить настройку",
  "Download model to server": "Скачать модель на сервер",
  "Ask the owner to set up the model on the SlavikAI server.": "Попросите владельца настроить модель на сервере SlavikAI.",
  "Semantic search model files are downloading.": "Скачиваются файлы модели поиска.",
  "Model files are available, but local semantic search has not been activated in this server process.": "Файлы модели доступны. На сервере осталось включить поиск по смыслу.",
  "The local semantic search model could not be loaded.": "Не удалось загрузить локальную модель поиска.",
  "Chat remains available.": "Чат доступен.",
  "The server administrator can install the local embeddings dependencies with": "Администратор может установить библиотеку локального поиска командой",
  "in the SlavikAI server checkout, then restart the server and recheck. Automatic installation is unavailable.": "в каталоге SlavikAI на сервере. Затем нужно перезапустить сервер и повторить проверку. Автоустановка недоступна.",
  "Model files": "Файлы модели",
  "Availability checks and explicit download remain separate from model configuration.": "Проверка файлов не запускает загрузку и не меняет выбранную модель.",
  "Local embeddings library is missing. On the SlavikAI server, run make install-beta, restart the server, then recheck. Automatic installation is unavailable.": "Отсутствует библиотека поиска. На сервере выполните make install-beta, перезапустите сервер и повторите проверку. Автоустановка недоступна.",
  "Save the model name first, then download it once.": "Сначала сохраните название модели, затем скачайте её.",
  "Downloading...": "Загрузка…",
  "Check again": "Проверить ещё раз",
  "Download model": "Скачать модель",
  "Advanced": "Дополнительно",
  "Inbox capacity and the indexing model. Changing these values does not rebuild the index automatically.": "Лимит входящих записей и модель поиска. Изменения не запускают переиндексацию.",
  "Inbox size": "Лимит входящих записей",
  "Maximum items kept in the inbox.": "Максимальное число записей во входящих.",
  "Local embedding model": "Локальная модель поиска",
  "OpenAI embedding model": "Модель поиска OpenAI",
  "Processes embeddings locally using downloaded model files. Without the package or files, semantic search is unavailable; chat remains available. Download is explicit.": "Поиск выполняется на сервере. Для него нужны библиотека и файлы модели. Загрузка запускается вручную. Чат доступен и без поиска.",
  "Sends text for indexing and search queries to OpenAI. Select and save this provider to enable remote embeddings using your configured OpenAI key.": "После сохранения тексты для индексации и поисковые запросы будут отправляться в OpenAI с вашим настроенным ключом.",
  "Download your chats and saved session data as JSON.": "Скачать чаты и данные сессий в формате JSON.",
  "Export includes your chats and saved session data, not confirmed Memory or the semantic index. Exported conversations may contain private information.": "В архив входят чаты и данные сессий. Сохранённая память и поисковый индекс исключены. Файл может содержать личные данные.",
  "Import a chats JSON file into your account. Merge updates matching chat IDs; Replace first removes your existing chats.": "Загрузить чаты из JSON. Объединение обновляет чаты с совпадающими идентификаторами. Замена сначала удалит ваши текущие чаты.",
  "Chat import file": "Файл для импорта чатов",
  "Choose file": "Выбрать файл",
  "Mode": "Режим",
  "Merge": "Объединить",
  "Replace": "Заменить",
  "Exporting...": "Экспорт…",
  "Importing...": "Импорт…",
  "I understand that Replace removes my existing chats before importing this file. Export a backup first if needed.": "Я понимаю, что при замене все мои текущие чаты будут удалены до импорта файла. При необходимости сначала сохраните резервную копию."
};
