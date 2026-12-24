# E03-T11 — design: OS-level FS boundary демона Host Bridge (grant matrix)

**Baseline:** `68854d23` (`origin/main`, fetch 2026-12-16)
**Двигатель / worktree:** Interaction / `/home/ki/Project/Slavikai-t11-design`
**Зависимости:** пакет `docs/refinement/E03-T11.md`, `DEC-E03-T11-ARCH-001` Q1,
ADR-0013, roadmap §E03-T11, claim `runtime.host_bridge.daemon` v34 (`partial`).
**Статус:** вариант 2 (split boundary) принят Owner 2026-12-16; дефолты §8
зафиксированы по рекомендациям design-а (broker отдельным user service;
fail-closed при недоступном Landlock и явный opt-out; trash-грант worker-у;
зона CUL не блокер варианта 2, live-измерение только со свежим согласием;
`cgroup.kill` у broker-а с namespace-префиксом). Первый шаг §9.1 реализован:
worker confinement (Landlock-матрица roots/socket-dir/home-trash/proc-read,
seccomp-запрет новых `connect`/`sendto`/`sendmsg` и path-based metadata
syscalls, self-probe, аудит одного потока) как явный
opt-in и закрытый broker-протокол как проверяемый контракт. Второй шаг
§9.2 реализован: broker отдельным user service
(`host_bridge/broker_server.py`, deploy-пример
`deploy/slavikai-host-bridge-broker.service.example`) по закрытому
протоколу §5.2 — CUL spawn verified-fd trampoline + stdio relay, gdbus
только enum, process spawn (broker сам ревалидирует slot values по
профилю и собирает argv/env/grants), systemctl enum, `cgroup.kill` с
namespace-префиксом, generation-bound STOP идемпотентно с подтверждённым
settlement, handle bindings хранит broker, `live_handles` сверка при
рестарте worker до допуска новой desktop/process работы (неизвестные
привязки завершаются подтверждённо, второй CUL рядом со старым не
создаётся). Worker подключается к broker до restrict
(`SLAVIK_HOST_BRIDGE_BROKER=enforced` — явный opt-in рядом с
confinement); confined + profiles/desktop с broker больше не
отказываются на старте, без broker — прежний typed отказ, дефолт без
opt-in не изменён. Смерть broker — typed недоступность desktop/process
при живом fs/diag, reconnect нет (цена seccomp-запрета connect).
Broker без OS FS-границы — честное исключение §5.4. Owner-live §9.3
завершён (прогоны 2026-12-19 и 2026-12-20, детали ниже): confinement
и broker включены по умолчанию, opt-out только явный
(`SLAVIK_HOST_BRIDGE_CONFINEMENT=disabled` /
`SLAVIK_HOST_BRIDGE_BROKER=disabled`), недоступные Landlock/broker —
typed отказ старта (fail-closed §8). Claim остаётся `partial`
(broker без OS FS-границы, verified-flag семантического клика не
получен, GUI separation вне split design), T11 acceptance не
заявляется.

**Owner-live §9.3, первый прогон 2026-12-19 (частично proven).**
Доказано на живом desktop Owner: старт enforced/connected, health,
STOP settlement, restart/`live_handles`, отказ вне матрицы. Не
доказано, четыре пункта, и офлайн fix-pass по ним (тот же день):
(1) targeted screenshot упал — backend отдаёт `window_id=2470903499`,
validator ограничивал `2**31-1`; bound исправлен классом на
`MAX_WINDOW_ID=2**32-1` во всех шести местах валидации
observe/screenshot/activate/click_at/type_text/press_key, bool и
мусор по-прежнему отказ, scope/target checks не ослаблены.
(2) Spill: observe Nautilus truncated 76/334 — confined worker не
получил spill-файл из `$XDG_RUNTIME_DIR/computer-use-linux/trees`
(гранта на каталог в матрице не оказалось, вопреки строке §5.2
«spill trees читает worker по гранту»). Вместо гранта реализован
уже: broker relay `broker.cul_spill_read` — broker записывает
basename-ы spill, которые CUL сам анонсировал в ответах этого
handle, и читает обратно только записанное имя по
handle+generation; чтение привязано к открытому объекту (pinned fd
каталога trees, O_NOFOLLOW, identity st_dev/st_ino с момента анонса,
кап байтов при чтении — DOT P2), подмена symlink/файла даёт отказ;
FS-граница worker не расширяется, недоступность relay сохраняет
честный `truncated`. (3) Indicator:
`indicator_observed=true`, но Owner визуально не подтвердил pill до
эффекта; вид/длительность pill — upstream CUL extension (auto-hide
8 с, эмиссия внутри вызова, DEC-T11-F6-001), в нашей власти только
сэмплинг и evidence: poll 0.5→0.1 с, результат несёт
`indicator_first_observed_ms` и `indicator_observed_before_return`
(порядок indicator → возврат эффекта), pre-effect gate честно
остаётся seam-ом upstream. (4) Password-role: hard deny на живом
password element не завершён; офлайн покрытие отказа классом по
всем input-операциям добавлено, метод повторной проверки — чеклист
§9.3 ниже (одноразовое Gtk.PasswordEntry окно без реального
секрета). Повторная узкая live-проверка — только со свежим
согласием Owner после fix-pass; default-on до неё не делается.

**Повторный live 2026-12-19 вечером (частично proven) + офлайн-разбор
двух блокеров.** Доказано: targeted screenshot по реальному
`window_id`, spill relay (324 узла), password click/set_text hard deny.
Не доказано: (3) indicator — AT-SPI click verified,
`indicator_observed=true` (~6 мс), но
`indicator_observed_before_return=false` стабильно и Owner pill
визуально не видел; причина по коду: pinned CUL эмитит pill внутри
вызова за миллисекунды до dispatch без ожидания, быстрый click
возвращается раньше первого сэмпла сэмплера (0.1 с), announce-only
CUL tool нет. Исправление классом: сервис сам показывает pill до
dispatch через тот же upstream indicator helper (datagram, agent +
tool из закрытого набора, без text/keys/coords; broker — закрытый
`indicator_announce` enum, agent из конфига broker), ждёт наблюдения
pill в extension state с таймаутом и dwell 0.3 с до эффекта
(в свежей сессии helper сначала запускается самим announce —
sibling-бинарник pinned CUL, bounded ожидание сокета, чужой сокет
— отказ без spawn; иначе первый control op упирался бы в
отсутствующий сокет, который CUL создаёт только внутри действия)
(click_at — без dwell, там CUL glide 350 мс) и перечитывает state
после dwell непосредственно перед dispatch (pill заменён/скрыт во
время dwell — отказ); ненаблюдаемый announce — typed отказ до
dispatch. Evidence:
`indicator_announced_before_dispatch=true`, отрицательный
`indicator_first_observed_ms`. (4) click_at password deny — node
bounds дерева все у origin окна, point->node неоднозначен, dispatch
дошёл до CUL и отказал только portal coordinate mapping
(`backend_error`, input not sent; multi-monitor: portal session
shared не весь desktop / нет capture size). Исправление классом:
любой содержащий точку password node — deny; геометрия, не исключающая
точку надёжно (bounds нет/вырождены/на всё окно/content bounds с одним
origin, включая единственный content node — сам password, без
cross-check его bounds/password bounds ровно у origin окна при varied
соседях — неотличимо от degenerate extents-at-origin) —
`password_field` deny до dispatch; allow только при ≥2 content bounds
с varied origins и password bounds не у origin окна; scale/coordinate
несогласованность (допуск — один image pixel: CUL округляет обе
стороны кадра вниз под byte cap и считает scale по ширине, mapping
click_at — per-axis ratios) и окно вне coordinate space кадра — отказ до
dispatch; CUL portal mapping отказ — typed `coordinate_unmapped`.
Офлайн тесты на оба класса; live-повтор двух пунктов и default-on —
только после merge и proven (визуальное подтверждение Owner
отдельно), до этого claim partial и default-on не заявляется.

**Финальный live 2026-12-20 ~02:08 EET на main `8609a085`, откат
полный — §9.3 proven в объёме чеклиста.** Indicator: Owner у экрана
видел окно/pill (подтвердил в чате 02:06–02:09, счётчик и скриншоты
видел); программно `indicator_observed=true`,
`announced_before_dispatch=true`, `observed_before_return=true`,
`first_observed_ms=-320/-306`. Semantic click: эффект по счётчику
3 (Owner сам) → 4 → 5 → 6; verified flag НЕ получен (focused window
changed after action) — verified-click не заявляется, остаток назван.
Password `click_at`: `password_field` hard deny до dispatch
(ambiguous geometry, A19), input не отправлялся. Ранее proven
19.12 вечером: targeted screenshot по реальному `window_id`, spill
relay, password click/set_text deny; первый прогон 19.12: enforced
старт, health, STOP settlement, restart/`live_handles`, отказ вне
матрицы. После этого confinement+broker включены по умолчанию
(default-on PR), opt-out явный `=disabled`, fail-closed при
недоступных Landlock/broker. Остатки честно: broker без OS
FS-границы (§5.4), verified-flag клика, GUI separation вне split,
T11 acceptance не заявляется, claim `partial`.

## 1. Цель и фактическое состояние

Q1 (`docs/refinement/E03-T11.md:243-251`) требует оценить unprivileged
OS-level confinement демона и доказать фактическое FS enforcement: отказ
отдельной тестовой child-пробы не выдаётся за изоляцию всего демона; если
свойство не обеспечивается — ограничение фиксируется явно, claim остаётся
`partial`. Root/system-service без нового решения Owner не вводится.

Факт на baseline:

- Изоляция корней демона программная: `RootsRegistry` + fd-relative операции
  без symlink-traversal (`host_bridge/fs.py:354-564,967-1052`). OS-границы у
  самого демона нет: компрометация процесса демона = доступ к ФС владельца в
  пределах UID, прямым syscall мимо bridge API.
- Landlock/seccomp сегодня применяются только к целевым процессам
  `host.process.*` внутри `spawn_helper` (`host_bridge/spawn_helper.py:604-665`).
  Сам helper-супервизор не ограничен ничем.
- systemd unit демона (`deploy/slavikai-host-bridge.service.example:61-75`) —
  user service владельца, hardening без mount-директив: `ProtectSystem`,
  `ReadWritePaths`, `PrivateTmp` и подобные сознательно отсутствуют, потому
  что на этом хосте для user service не применяются и каждая ломает
  enforcement probe (свежий user namespace → `unshare(CLONE_NEWUSER|NEWNET|NEWIPC)`
  helper-а падает EPERM; комментарий unit-а, строки 34-55). Mount-based view
  как механизм закрыт этим evidence, а не вкусом.
- Хост: kernel 7.0.0-48-generic, Landlock в активном списке LSM, ABI 8
  (проверено кодом helper-а, `host_bridge/spawn_helper.py:74-88`), systemd 259.
  Механизм self-Landlock на хосте доступен; вопрос не в доступности, а в цене
  общей границы для потомков (§3).

Цель документа — матрица фактических прав демона и его потомков, анализ двух
реализуемых вариантов (self-Landlock общей границей; split boundary) и
рекомендация для решения TD/Owner. DOT [RESEARCH] задал критерий: если общая
граница требует выдать FS-части лишние права ради GUI — для проектирования
выбирается split; claim отдельно называет, где OS enforcement доказан, а где
исключение; до доказательства на реальной границе claim `partial`.

## 2. Аудит: фактические FS-доступы

Проверено чтением кода на baseline; runtime-прогонов не было. Обозначения:
**S** — startup до serving, **R** — per-request, **C** — постоянно/held.

### 2.1. Сам демон: fs / process-реестр / diag

Порядок старта жёсткий (`host_bridge/__main__.py:22-90`): квалификация
socket-dir → чтение config → конструкторы сервисов (process: mkdir run-base +
reaper-поток; desktop) → lock → bind → orphan sweep → eager probe → serving.
Config после старта не перечитывается нигде; roots/profiles/desktop-секция
заморожены в памяти.

| Компонент | Путь / класс | Режим | Когда | Evidence |
|---|---|---|---|---|
| Config | `$SLAVIK_HOST_BRIDGE_CONFIG` или `${XDG_CONFIG_HOME:-~/.config}/slavikai/host-bridge.json` | read | S (×2: roots и profiles) | `fs.py:136-137,435-503`, `process.py:736-740` |
| Socket dir | `$XDG_RUNTIME_DIR/slavikai` | mkdir, open RO+NOFOLLOW, fchmod 0700 | S | `daemon.py:94-96,161-197` |
| Lock | `<socket-dir>/host-bridge.lock` | O_CREAT\|O_RDWR, flock held весь lifetime, содержимое не пишется | S+C | `daemon.py:200-232,367-379` |
| Socket | `<socket-dir>/host-bridge.sock` | bind 0600, listen, unlink своего inode при shutdown | S | `daemon.py:130-149,382-427` |
| Roots | подкаталоги `~/Project`, `~/Documents`, `~/Downloads` + builtin `~/.local/share/slavikai/host-workspace`; never: `~/.ssh`, `~/.gnupg`, `~/.config`, `~/.local/state/slavikai`, `/etc`, `/usr`, `/root`, сам HOME | ro/rw по конфигу; открытие root покомпонентно fd-relative на каждый запрос, fd не кэшируется | R | `fs.py:355-432,967-1052` |
| Staging write/patch | `.hb-<uuid>.tmp` в целевом каталоге внутри root, publish link/rename | write внутри root | R | `fs.py:145-152,1968-1978,2186,2217` |
| Trash (delete) | `~/.local/share/Trash/{files,info}` при том же device; иначе `<mount-topdir>/.Trash/<uid>` или `.Trash-<uid>` | mkdir+chmod 0700 по абсолютному пути, `.trashinfo` O_EXCL, rename источника | R | `fs.py:278-296,2607-2812` |
| Mount-топология | `/proc/self/mountinfo` | read на каждый FS-запрос и каждую классификацию | R | `fs.py:961-965`, `shared/sandbox.py:23-25` |
| Checkout-детект мутаций | stat `host_bridge/daemon.py` и `docs/runtime_contract_claims.json` у каждого предка цели | stat | R | `fs.py:692-700,840-880` |
| Process run base | `<socket-dir>/host-bridge-proc/<process_id>/` + `tmp/`, `spec.json` 0600, `status.json`, `stdout`, `stderr` | rw 0700; reaper читает status, sweep finished — rmtree | S+C+R | `process.py:1948-1971,2436-2472,3348-3451` |
| Orphan sweep | exec `systemctl --user list-units/kill`, rmtree чужих run-dir; безусловен, даже без профилей; ошибка = отказ старта | exec+delete | S | `daemon.py:431`, `process.py:1280-1352,3453-3504` |
| Enforcement probe | `mkdtemp` внутри socket-dir, `ok.txt`/`.env`/`spec.json`, bind probe-сокета, spawn реального spawner-а, rmtree | rw+exec | S (если профили есть) | `process.py:1532-1785` |
| Grant-walk spawn-а | полный рекурсивный scandir+lstat+classify cwd-дерева профиля (лимит 20000), lstat system-путей, чтение ELF binary/interp | read | R (каждый spawn) | `process.py:167-178,865-1148` |
| Spawn | exec `systemd-run --user --scope -p Delegate=yes <python> -m host_bridge.spawn_helper <spec>`; env не задаётся — наследование env демона целиком | exec | R | `process.py:1182-1234,1415-1429` |
| Scope cgroup | чтение `<cgroup>/cgroup.procs`, запись `"1"` в `<cgroup>/cgroup.kill` под `/sys/fs/cgroup/<ControlGroup>`; fallback — `systemctl kill` | read+write, путь динамический per-process | R+C (reaper) | `process.py:1354-1402,1386,1397` |
| Diag | exec `systemctl --user show` (service_status); `/proc/meminfo`, `/proc/uptime`; statvfs по roots; process_list — только память. Записей нет | read+exec | R | `diag.py:78,110-196,203-254,403-464` |
| Логи/state | только stderr; log/pid/boot файлов нет; реестры и effect seq — память | write fd 2 | C | `__main__.py:33-84`, `effect.py:1-8` |

`/tmp` демон не использует вообще; `XDG_CACHE_HOME`/`XDG_DATA_HOME`/
`XDG_STATE_HOME` в `host_bridge/` не встречаются. Единственный `tempfile` —
probe-каталог внутри socket-dir (`process.py:1564-1565`).

### 2.2. Process target и spawn_helper (уже изолированы — как есть)

Целевой процесс: `unshare(NEWUSER|NEWNET|NEWIPC)`, id-map пишет helper,
затем `NO_NEW_PRIVS` → Landlock per-entry grants → seccomp (socket ban,
io_uring, mount/ptrace, metadata-семейство) → exec binary по verified fd
(`spawn_helper.py:525-665`). Цель видит только grants: system-пути ro,
`/dev/null|zero|full|urandom`, binary+interp rx, per-entry grants cwd-дерева,
`<run_dir>/tmp` как HOME/TMPDIR. `/proc`, `/sys`, socket-dir, home, config не
грантятся. Эта граница уже доказана probe-ом и в design не пересматривается.

Helper-супервизор при этом не ограничен: читает и удаляет `spec.json`, пишет
status/tails в run_dir, читает `/proc/self/cgroup`, пишет
`/proc/<child>/{setgroups,uid_map,gid_map}` (child сам map писать не может —
AppArmor unprivileged_userns, `spawn_helper.py:18-23`), kill дерева, wait4
(`spawn_helper.py:687-864,1059-1111`). На каждый spawn ему нужны read+exec
интерпретатора и дерева кода (`python -m host_bridge.spawn_helper`).

Критично для §3: helper запускается через `systemd-run --scope`, то есть
остаётся потомком демона (демон → systemd-run → exec helper → fork target).
Landlock-домен демона унаследуют systemd-run, helper и target (у target свой
ruleset станет пересечением). Ограничения unit-а демона на scope не
распространяются как свойства unit-а, но seccomp/Landlock наследуются по
процессному дереву.

### 2.3. Desktop: CUL и gdbus — прямые потомки демона

CUL — прямой потомок: `subprocess.Popen([sys.executable, "-c", trampoline,
binary, "mcp", fd])`, трамплин `fexecve`-ит CUL в том же PID после
`PR_SET_PDEATHSIG` (`cul_mcp.py:262-296,674-686`). Бинарь по умолчанию
`~/.local/bin/computer-use-linux`, перед каждым spawn хэшируется по fd и
сверяется с pinned SHA256, exec — именно verified fd (`cul_mcp.py:545-587`).
Stdio — pipes, MCP NDJSON; скриншоты идут base64 по stdout, не файлом.
`start_new_session=True` — новая process group, namespaces наследуются.
`cwd` не задан ни CUL, ни gdbus — наследуют cwd демона. Один свежий CUL на
run + transient doctor-probe при старте/health (`desktop.py:1997-2005,2776-2785`).

Env потомков — allowlist (`desktop.py:6550-6586`): `PATH`, `HOME`,
`XDG_RUNTIME_DIR`, `XDG_SESSION_TYPE`, `XDG_CURRENT_DESKTOP`,
`WAYLAND_DISPLAY`, `DISPLAY`, `DBUS_SESSION_BUS_ADDRESS` + portal-пины.
`XDG_CONFIG/CACHE/DATA/STATE_HOME`, `TMPDIR`, `XAUTHORITY` не передаются —
если CUL/glib обращаются к XDG-каталогам, резолв идёт по дефолтам от `HOME`.

Helper-вызовы desktop-пути — только три `gdbus` (AT-SPI GetAddress, GetRole,
indicator GetIndicatorState), голое имя по PATH, тот же env, в process group
демона (`cul_mcp.py:2040-2060,2111-2163,2233-2259`). Portal/AT-SPI/окна —
внутри CUL; демон напрямую по D-Bus не ходит.

Собственные FS-доступы desktop-пути демона узкие: чтение бинаря CUL для хэша;
`screenshots_dir` внутри rw-root (mkdir+chmod 0700 при старте, файлы
`desktop-screenshots/<uuid>` 0600 per-request, TTL-удаление по dirfd,
startup GC-скан) — единственная запись демона вне state, по дизайну внутри
разрешённого root (`desktop.py:521-598,3920-4045,4108-4238`); чтение
`/proc/self/mountinfo`; чтение CUL spill
`$XDG_RUNTIME_DIR/computer-use-linux/trees/*.json` (пишет CUL, демон читает
с лимитом 1 MiB; при недоступности spill — fallback на paging, деградация не
отказ, `cul_mcp.py:1591-1615,1678-1716`). Lock/state/temp файлов desktop-путь
не создаёт; состояние — память.

Что потомкам реально нужно по evidence репозитория: exec+read интерпретатора,
бинаря CUL (внутри HOME, вне roots) и `gdbus` с библиотеками; сокеты
`XDG_RUNTIME_DIR` — Wayland, session bus (portal, indicator extension,
org.a11y.Bus), AT-SPI bus; write/read `computer-use-linux/trees/`. Roots
потомкам не нужны ни для одной подтверждённой операции; приложения владельца
потомками не являются (работа с уже запущенными окнами через AT-SPI/portal,
инструмента запуска приложений нет). Не подтверждено кодом репозитория:
внутренности бинаря CUL v0.7.62 и glib — `~/.config`/`~/.cache`/
`~/.local/share|state` по дефолтам от HOME, `/tmp`, `~/.Xauthority`, dconf.
Целиком HOME кодом не обоснован; обоснован минимум выше плюс эта
неизвестная зона.

### 2.4. Browser — не потомок демона

Chromium запускается из процесса сервера (Agent) через Playwright
(`core/browser_service.py:58,121-138`, `tools/desktop_browser_tool.py:1250-1267`);
в `host_bridge/` browser не упоминается, кроме комментария про lease
(`daemon.py:170`). Профиль и lease лежат в
`~/.local/state/slavikai/{browser-profiles,browser-profiles.leases}` и уже
закрыты от демона never-root + write-exclusion (`fs.py:409,712`). Daemon
self-Landlock на браузер не распространится и ничего ему не должен; headed
окно браузера — объект desktop-управления через CUL (Wayland/portal/AT-SPI),
не FS. Browser в матрицу границы не входит.

### 2.5. Сводная матрица прав

| Компонент | Пути / классы | Режим | Когда |
|---|---|---|---|
| Демон: fs | roots (ro/rw по конфигу), staging внутри roots, screenshots внутри rw-root | read/write/create/rename/link/unlink внутри roots | R |
| Демон: fs | trash: `~/.local/share/Trash/{files,info}` и/или `<mount>/.Trash[-<uid>]` | mkdir/chmod/write/rename вне roots | R (delete) |
| Демон: ядро | socket-dir (lock, socket, run-dirs, spec/status/tails, probe) | rw | S+C+R |
| Демон: ядро | config-файл; код+venv (импорты) | read (+exec интерпретатора) | S |
| Демон: ядро | `/proc/self/mountinfo`, `/proc/meminfo`, `/proc/uptime` | read | R |
| Демон: process/diag | exec `systemctl`/`systemd-run`/`python` helper-а, дерево кода ro | exec+read | S+R |
| Демон: process | `<cgroup>/cgroup.procs`, `<cgroup>/cgroup.kill` (динамический путь scope) | read+write | R+C |
| Helper (потомок) | run_dir status/tails, `/proc/self/cgroup`, `/proc/<child>/{setgroups,uid_map,gid_map}`, код+интерпретатор | write/read/exec | per-process |
| Target (потомок helper-а) | собственные Landlock grants (уже) | по grants | per-process |
| CUL (потомок) | бинарь `~/.local/bin/...`, интерпретатор трамплина, библиотеки; сокеты XDG_RUNTIME_DIR (wayland/bus/at-spi); `computer-use-linux/trees/` rw; HOME/tmp — не подтверждено | exec+read, connect, rw spill | per-run |
| gdbus (потомок) | `/usr/bin/gdbus` + библиотеки; session/AT-SPI bus сокеты | exec+connect | R |
| Browser | не потомок; профиль/lease закрыты от демона | — | — |

## 3. Наследование и перевыдача прав общей границей

Landlock наследуется через fork+exec и не снимается, только ужесточается;
ruleset после `restrict_self` неизменяем — гранты нельзя добавить per-spawn.
Поэтому self-Landlock демона = одна общая граница для демона, CUL, gdbus,
systemd-run, helper-а и (пересечением) target-ов. Общая граница обязана
выдать объединённый набор §2.5, и FS-часть демона получит права, которые ей
самой не нужны:

1. **Запись в `/proc/<pid>/` map-файлы helper-а.** Путь динамический
   (pid child-а), грант возможен только на дерево `/proc` с write. Это
   перевыдача высшего порядка: скомпрометированный демон с write по `/proc`
   получает доступ к proc-файлам всех процессов владельца, который DAC ему
   разрешает. Без гранта helper не запишет id-map — user namespace target-а
   не поднимется, `host.process.*` умрёт.
2. **Запись в cgroup-поддерево.** `cgroup.kill` лежит по динамическому пути
   scope внутри user slice; грант — на родительское поддерево с write, то
   есть право убивать чужие cgroup владельца, а не только свои scope.
   Альтернатива внутри варианта 1 — отказаться от прямой записи и убивать
   только через `systemctl` (fallback в коде есть), но это изменение
   семантики kill и отдельная проверка надёжности.
3. **Сокеты сессии Landlock на этом хосте не закрывает вообще.** Ограничение
   pathname AF_UNIX connect через `LANDLOCK_ACCESS_FS_RESOLVE_UNIX` появилось
   только в ABI 9; хост даёт ABI 8. Отсутствие грантов на session-сокеты не
   запрещает процессу подключаться к session bus/Wayland/at-spi: доступ к
   сессии владельца из скомпрометированного демона сохраняется при любой
   Landlock-матрице, и грантами он не выдаётся и не отзывается. Закрыть его
   может только дополнительный механизм (seccomp-запрет новых connect после
   предварительно установленного соединения, §5.1) или ядро с ABI 9+.
   Грант на весь `XDG_RUNTIME_DIR` при этом по-прежнему недопустим как
   FS-грант: там все сокеты и runtime-файлы сессии владельца.
4. **Exec бинаря в HOME и неизвестная зона CUL.** Бинарь CUL по умолчанию в
   `~/.local/bin` — грант exec+read на файл внутри HOME; плюс неподтверждённые
   дефолты CUL/glib (`~/.config`, `~/.cache`, `/tmp`, dconf). Пока зона не
   измерена (аудит исходников CUL или strace живого прогона), общая граница
   либо ломает desktop непредсказуемо, либо грантит HOME-широкие пути.
5. **Trash вне roots.** Нужен и самой FS-части (delete), но грант rw на
   `~/.local/share/Trash` даёт демону чтение всех удалённых файлов владельца,
   а per-mount `.Trash-<uid>` гранты надо вычислять по монтам roots при
   старте. Это цена семантики freedesktop trash в любом варианте; в split она
   остаётся только у worker-а.
6. **Дерево кода + интерпретатор ro/exec** — нужно helper-у и трамплину на
   каждый spawn; для FS-части это лишнее, но риск низкий (read-only).

Итог по критерию DOT: общая граница перевыдаёт FS-части права ради GUI и
process-helper-а, причём пункты 1–3 — не косметика, а поверхности, ради
закрытия которых изоляция и делается. Это аргумент за split как основной
вариант проектирования; вариант 1 ниже разобран честно до конца, включая
условия, при которых он всё же мог бы быть выбран.

## 4. Вариант 1: daemon self-Landlock общей границей

### 4.1. Точка применения и grant matrix

`restrict_self` после загрузки config, но **до запуска любого фонового
потока** и до `serve_forever`. Landlock ограничивает вызывающий поток и его
будущих потомков, но не уже существующие соседние потоки того же процесса:
конструктор `HostProcessService` сегодня безусловно стартует reaper-поток
(`process.py:1998-2001`), и restrict после конструкторов оставил бы reaper
вне границы в том же адресном пространстве, а self-probe главного потока
показал бы отказ, не доказав confinement всего демона, как требует Q1.
Поэтому реализация обязана: restrict в главном потоке до конструкторов,
стартующих потоки (старт reaper-а и прочих фоновых потоков переносится после
restrict; потоки, созданные после, наследуют домен), и аудит в точке
restrict — живых потоков ровно один, иначе отказ старта. Config в гранты не
входит (после старта не нужен — прямой выигрыш: скомпрометированный демон
не перечитает config и не получит новые roots). Сокет/lock/run-base
создаются до restrict; bind — внутри socket-dir гранта.

Гранты (handled_access_fs — полный набор прав ABI, иначе не перечисленные
права не запрещены; урок helper-а `spawn_helper.py:88-172`):

| Грант | Права | Кому нужно |
|---|---|---|
| каждый root | ro: read_file+read_dir; rw: +write_file+remove+make+refer+truncate | fs, screenshots |
| socket-dir | rw полный набор | lock/socket/run-dirs/probe |
| trash home + per-mount `.Trash[-<uid>]` вычисленные при старте | rw | delete |
| `/proc/self/mountinfo`, `/proc/meminfo`, `/proc/uptime` | read_file | fs classify, diag |
| `/proc` | **write_file** (map-файлы helper-а) — см. §3.1 | helper |
| cgroup-поддерево user slice | read+**write** (`cgroup.kill`) — или отказ от прямой записи в пользу systemctl | process kill/reaper |
| сокеты wayland/bus/at-spi | грантом не регулируется: pathname unix connect Landlock ABI 8 не ограничивает (RESOLVE_UNIX — ABI 9); доступ потомков работает без гранта, доступ скомпрометированного демона этим не закрыт | CUL, gdbus, systemctl |
| `$XDG_RUNTIME_DIR/computer-use-linux/trees` | rw | CUL spill |
| бинарь CUL (один файл), `gdbus`, `systemctl`, `systemd-run`, интерпретатор, дерево кода, system-библиотеки (`/usr`, `/lib*`, `/etc/ld.so*`) | read+exec | потомки |
| `/dev/null`, `/dev/zero`, `/dev/full`, `/dev/urandom` | как в system grants target-а | потомки |
| HOME-дефолты CUL / `/tmp` | **неизвестно** — измерение обязательно до включения | CUL/glib |

Открытые технические вопросы варианта, проверяемые только probe-ом на
хосте: работает ли грант read_file на `/proc/self/mountinfo`
(pid-специфичный inode); проходят ли landlock syscall-ы под действующим
`SystemCallFilter=@system-service` unit-а.

Отдельное обязательное изменение кода при любой узкой матрице — адаптация
fd-walk: `_open_root()` на каждом запросе открывает `/` и всех предков root
с `O_RDONLY|O_DIRECTORY` (`fs.py:225,967-975`), а такое открытие требует
`READ_DIR`, которого матрица на предков не выдаёт, — host.fs встанет с
EACCES до разрешённого каталога. Отсутствие search-right этот путь не
спасает. Реализация обязана перевести негрантованных предков на `O_PATH`
(с сохранением покомпонентного `O_NOFOLLOW` и mount-проверок; финальный
root открывается `O_RDONLY` по гранту), а не грантить read_dir на `/` и
предков (листинг HOME владельца — перевыдача). Тот же класс: `mkdir
parents` trash-путей и per-request mkdir builtin workspace требуют
`MAKE_DIR` на негрантованных родителях — каталоги предсоздаются до restrict,
per-request mkdir убирается или заменяется проверкой существования.
Negative/positive тест обязателен: реальный `host.fs` запрос и delete в
trash после restrict в интеграционном демоне.

### 4.2. Недоступный Landlock: fail-closed, не degraded молча

Рекомендация design-а: если confinement включён конфигом — недоступность
Landlock (ABI отсутствует, ruleset не применился, self-probe не дал отказ)
= отказ старта typed ошибкой, как orphan sweep сегодня. Degraded-режим
допустим только явным opt-out в config, и тогда `bridge.capabilities`
обязан называть состояние честно (`confinement: enforced|disabled|unavailable`),
а claim не заявляет enforcement для такой конфигурации. Молчаливый fallback
в «работаем без границы» запрещён тем же принципом, что и в Q1: не
выдумывать PASS.

Self-probe при старте после restrict: попытка открыть заведомо запрещённый
путь (config-файл, `~/.ssh`) обязана дать EACCES и в главном потоке, и в
потоке, созданном после restrict (reaper); успех открытия = отказ старта.
Вместе с аудитом «один поток в точке restrict» это доказательство на самом
демоне целиком, а не на тестовом child-е, как требует Q1.

### 4.3. Судьба desktop child и цена

CUL/gdbus наследуют границу; desktop работает ровно настолько, насколько
полна матрица §4.1 и измерена неизвестная зона. Любое будущее расширение
потребностей CUL (новый сокет, новый каталог) = изменение грантов демона и
перезапуск; per-run грантов нет. Owner-live проверка перед включением по
умолчанию обязательна: doctor ready, observe дерево+скриншот, control click
с indicator, password-role enrichment, spill больших деревьев, STOP CUL —
на реальной сессии владельца, с его согласием, как A14-дисциплина. До неё
confinement — opt-in конфигом.

Offline negative tests варианта: unit на построение ruleset из config
(roots/trash/сокеты вычислены, лишнего нет); интеграционный демон в
изолированных HOME/XDG_RUNTIME_DIR с confinement: host.fs внутри root
работает, delete в trash работает, diag работает, process profile
запускается и убивается, fake-CUL desktop observe работает; прямой open
запрещённого пути из процесса демона (self-probe) отказывает; Landlock
недоступен (mock) при включённом confinement — демон не стартует.

## 5. Вариант 2: split boundary — confined worker + broker

### 5.1. Разделение

- **Worker** (сегодняшний демон минус spawn-поверхности): fs, diag-чтения,
  process-реестр и reaper-логика, desktop-политика (observe/control
  семантика, PD-002, скриншоты, stopped-marks), effect-проекция. Применяет
  self-Landlock после загрузки config и до запуска любого фонового потока
  (та же дисциплина, что §4.1: restrict в главном потоке, аудит одного
  потока, reaper стартует после restrict и наследует домен) с узкой матрицей: roots, socket-dir,
  trash, `/proc/self/mountinfo|meminfo|uptime` read, дерево кода ro (только
  если нужно ленивым импортам; цель — без exec-грантов вообще). Никаких
  сокетов сессии, никакого `/proc` write, никакого cgroup write, никакого
  exec потомков. Session-сокеты worker-у закрывает не Landlock (ABI 8
  pathname unix connect не ограничивает, §3.3), а seccomp: соединение с
  broker-ом устанавливается до restrict, затем seccomp-фильтр запрещает
  новые `connect` (и создание новых AF_UNIX сокетов для исходящих
  соединений); accept клиентских соединений на уже bound listen-сокете
  сохраняется. Цена честно фиксируется: reconnect к broker-у после его
  смерти невозможен без рестарта worker-а (или заранее открытых запасных
  соединений — выбор реализации, не молчаливая деградация). Negative test
  обязателен: connect к session bus из worker-а после restrict отказывает.
  Адаптация fd-walk на `O_PATH` для негрантованных предков (§4.1) нужна
  worker-у в той же мере.
- **Broker** (новый маленький процесс того же UID, user service или
  fork до restrict — см. §5.3): единственная поверхность spawn-а. Запускает
  CUL (тот же verified-fd trampoline), ретранслирует MCP stdio, выполняет
  три allowlist-`gdbus` вызова, запускает `systemd-run`/helper для process
  profiles, выполняет `systemctl` операции (orphan sweep, show, kill) и
  запись `cgroup.kill` только для unit-ов, которые сам создал и чьё имя
  проходит namespace-префикс демона. Roots broker-у не нужны и не выдаются;
  скриншоты пишет worker из байтов, полученных через broker.

### 5.2. Seam: протокол, lifecycle, STOP, ownership

- Транспорт: AF_UNIX сокет в том же socket-dir (0600, SO_PEERCRED того же
  UID), версионированный NDJSON по образцу bridge protocol: request_id,
  capability из закрытого списка (`broker.cul_spawn`, `broker.cul_stdio`
  relay, `broker.gdbus` с enum команды, `broker.process_spawn`,
  `broker.systemctl` с enum операции, `broker.cgroup_kill` по unit-имени),
  typed отказы. Произвольные argv/env/пути в протоколе невыразимы: бинарь
  CUL broker получает как verified fd от worker-а (worker хэширует до
  restrict? нет — worker читает бинарь per-spawn сегодня; в split хэш и
  открытие fd делает broker по пути из своего config, worker передаёт только
  ожидание pinned hash из config и сверяет ответ broker-а; подмена файла
  между проверкой и exec закрыта тем же fexecve по fd внутри broker-а).
  Env потомков собирает broker по тому же allowlist; worker env не передаёт.
- Lifecycle: broker стартует до worker-а или форкается worker-ом до
  restrict; worker при старте проверяет живость broker-а и его версию;
  смерть broker-а = desktop/process capabilities недоступны typed, fs/diag
  продолжают работать (деградация по capability, не молчаливая).
  **Сверка после рестарта worker-а обязательна.** Реестры run-ов живут в
  памяти worker-а, а CUL/process target-ы при рестарте только worker-а
  остаются живы в broker-е: без сверки новый worker не сможет адресовать
  прежний CUL через STOP по `(principal_id, run_id)` и сможет создать
  второй backend рядом с живым старым. Поэтому broker при spawn записывает
  binding handle-а (`principal_id`, `run_id`, generation, время spawn), а
  worker при старте, до допуска новой desktop/process работы, запрашивает
  `broker.live_handles` и по каждой записи либо восстанавливает привязку в
  свой реестр (STOP снова адресуем), либо подтверждённо завершает цель,
  которую восстановить нельзя; неизвестные handle-ы без binding-а
  завершаются. Это аналог сегодняшнего startup orphan sweep
  (`process.py:3453-3504`), перенесённый на старт worker-а, а не только
  broker-а. Симметрично при рестарте broker-а: CUL умирает по PDEATHSIG,
  process scope переживают broker-а, и sweep scope своего namespace при
  старте broker-а (как сегодня у демона) остаётся его обязанностью; worker
  после потери broker-а помечает handle-ы недоступными typed и не считает
  их settlement подтверждённым без сверки.
- STOP (K-12): семантика и ownership binding `(principal_id, run_id)`
  остаются у worker-а/Execution; broker — исполнитель примитивов
  (killpg CUL, systemctl kill scope, cgroup.kill) с generation binding:
  каждая spawn-операция возвращает broker-side handle с поколением, kill
  принимается только для текущего поколения handle-а, повторный STOP
  идемпотентен, settlement подтверждается отдельно от запроса отмены —
  как сегодня в desktop/process коде, только через seam. Binding
  распространяется на все kill-примитивы, а не только на
  `broker.handle_stop`: обычный process STOP (SIGTERM/SIGKILL grace
  worker-а) идёт через `kill_scope`/`broker.cgroup_kill` с
  `handle_id`+`generation` цели, broker отклоняет kill по одному
  имени unit-а, если у unit-а есть живой владелец handle-а
  (`generation_required`), чужое/устаревшее поколение — typed
  `stale_generation`/`unknown_handle`; settlement-probe несёт тот же
  binding. Kill по имени без поколения остаётся только для orphan
  scope без живого владельца — startup sweep после рестарта broker-а,
  когда реестра с поколением уже нет.
- Ownership состояния: реестры run-ов, stopped-marks, doctor cache, a11y
  cache, write-сессии — worker (память, как сегодня). Broker состояния
  кроме живых потомков и их handle-ов не держит; run_dir/status/tails
  по-прежнему в socket-dir, пишет helper, читает worker (грант socket-dir
  у worker-а уже есть). Spill trees пишет CUL через broker-домен; читает обратно broker
  по relay `broker.cul_spill_read` (только basename, записанный из
  ответов CUL этого handle; §9.3 fix-pass 2026-12-19 заменил
  планировавшийся грант worker-у на каталог — граница уже).

### 5.3. Как запускается broker

Два подварианта, выбор — при реализации по probe: (а) отдельный systemd
user service рядом с демоном (чистый lifecycle, свой unit hardening без
mount-директив по тем же причинам, restart policy независимая); (б) fork
worker-а до restrict с последующим закрытием лишних fd (нет нового unit-а,
но lifecycle связан: смерть worker-а должна детерминированно гасить broker
через PDEATHSIG/сокет EOF, restart worker-а = restart broker-а со всеми
потомками). Design рекомендует (а): независимый restart и честная граница
процесса; цена — второй unit в deploy и порядок старта.

### 5.4. Что остаётся недоказанным и как claim это назовёт

Broker не confined Landlock-ом: компрометация broker-а = права UID
владельца, как сегодня компрометация демона. Split не устраняет риск, а
сужает поверхность: broker мал, протокол закрытый, roots/config/файлы
владельца ему не нужны по построению, но OS-границы у него нет — это
исключение, и claim обязан назвать его прямо. Формулировка claim после
реализации и доказательств, по образцу DOT: «FS-операции worker-а
OS-enforced Landlock-матрицей (roots, socket-dir, trash; config и остальной
HOME недоступны процессу после старта, self-probe при старте), исходящие
connect к сокетам сессии запрещены seccomp после предварительно
установленного соединения с broker-ом; desktop и
process spawn выполняет broker без OS FS-границы по закрытому протоколу —
исключение, не доказанная изоляция; целевые процессы изолированы
Landlock+seccomp+namespaces как раньше». До реализации и live-доказательств
claim остаётся `partial` без изменений.

Неизвестная зона CUL (HOME/tmp) в split перестаёт быть блокером границы:
broker не confined, CUL работает как сегодня; измерение зоны остаётся
полезным для будущего сужения broker-а, но не условием включения worker
confinement.

## 6. Варианты 3 и 4 (кратко, без проектирования)

- **Отдельный пользователь / system service:** закрыт Q1 без нового решения
  Owner и ADR. Дополнительно ломает модель: SO_PEERCRED того же UID, доступ
  к сессии владельца (Wayland/bus/portal) из другого UID, roots владельца.
  Не проектируется.
- **Принять partial как финальное состояние:** запасной вариант, если
  TD/Owner сочтут цену split несоразмерной. Тогда claim честно фиксирует:
  программная изоляция корней, OS-границы у демона нет, компрометация
  демона = ФС владельца. Это не PASS по Q1, а зафиксированное ограничение,
  как Q1 и предписывает при недостижимости свойства.

## 7. Рекомендация

**Вариант 2 (split boundary), broker отдельным user service.**

Главный аргумент — §3: общая граница варианта 1 заставляет выдать
FS-части write по `/proc` (helper id-map), write по cgroup-поддереву и
доступ к сокетам сессии владельца. Скомпрометированный демон при варианте 1
сохраняет именно те поверхности, ради закрытия которых делается изоляция;
выигрыш варианта 1 — только закрытие чтения/записи файлов вне roots при
сохранении session/process поверхностей (session-сокеты Landlock ABI 8 не
закрывает ни в одном варианте; в split их закрывает seccomp-запрет connect
у worker-а). Split даёт worker-у узкую матрицу без exec и без сессии, а
недоказанную часть изолирует в маленьком broker-е
с закрытым протоколом и честно названным исключением в claim. Цена split —
новый процесс, протокол и lifecycle; цена варианта 1 — широкая матрица,
зависимость desktop от неизмеренной зоны CUL и перевыдача прав навсегда.

Вариант 1 остаётся разумным, если TD/Owner примут перевыдачу §3.1–3.3 как
осознанный компромисс ради отсутствия нового процесса и если измерение
зоны CUL покажет узкий набор. Design не скрывает этот путь: матрица §4.1
готова к реализации при таком решении.

## 8. Открытые вопросы TD/Owner

Решения Owner 2026-12-16: вариант 2; broker отдельным user service;
fail-closed при недоступном Landlock, opt-out только явный; trash-грант
worker-у принят; измерение зоны CUL не блокер варианта 2 и live только со
свежим согласием; `cgroup.kill` остаётся у broker-а с проверкой
namespace-префикса unit-а. Исходные вопросы сохранены ниже как запись выбора.

1. TD/Owner: вариант 2 (split) или вариант 1 (общая граница с перевыдачей
   §3)? Рекомендация design-а — 2.
2. Owner: второй systemd user service для broker-а приемлем как deploy-цена?
   Если нет — fork-подвариант §5.3(б) с его lifecycle-ценой.
3. TD: fail-closed при недоступном Landlock (отказ старта) vs degraded с
   честным `confinement` в capabilities? Рекомендация — fail-closed при
   включённом confinement, opt-out только явный config.
4. TD: trash-грант worker-у (rw на home trash = чтение удалённых файлов
   владельца скомпрометированным worker-ом) приемлем, или delete-семантику
   сужать (например, trash только per-mount, без home trash)?
5. Owner/TD: измерение неизвестной зоны CUL (аудит исходников v0.7.62 или
   strace owner-live прогона) — нужно для варианта 1 обязательно, для
   варианта 2 — как будущее сужение broker-а. Кто и когда даёт согласие на
   live-измерение?
6. TD: `systemctl`-only kill вместо прямой записи `cgroup.kill` — нужен
   только варианту 1; в split запись остаётся у broker-а с проверкой
   namespace-префикса unit-а.

## 9. Следующие реализационные срезы

### Если вариант 2 (рекомендуемый)

1. **Worker confinement без broker-а** (offline) — **реализован первым
   срезом** (opt-in, broker-протокол как контракт, spawn typed-отказ при
   включённом confinement до п.2): ruleset builder из config
   (roots/socket-dir/trash/proc-read), restrict после загрузки config,
   self-probe, `confinement` в capabilities, fail-closed/opt-out по решению
   п.8.3. Desktop/process spawn временно отключаются typed при включённом
   confinement (честная деградация до broker-а) или срез идёт сразу с п.2 —
   порядок решает TD. Тесты: unit ruleset; интеграционный демон в
   изолированных HOME/XDG: fs/trash/diag работают после restrict (fd-walk
   на `O_PATH` по негрантованным предкам), прямой open вне матрицы
   отказывает в главном потоке и в reaper-потоке, connect к session-сокету
   из worker-а отказывает по seccomp, restrict при живых соседних потоках =
   отказ старта, недоступный Landlock = отказ старта.
2. **Broker** — **реализован вторым срезом** (§9.2): процесс отдельным
   user service, протокол §5.2, CUL spawn+stdio relay, gdbus enum,
   process spawn/systemctl/cgroup примитивы, generation binding STOP,
   live_handles сверка при рестарте worker. Тесты офлайн/изолированно
   (`tests/test_host_bridge_broker.py`): протокол негативные, STOP
   идемпотентность и stale generation, рестарт worker при живом CUL
   broker-а, смерть broker typed при живом fs, e2e confined worker +
   broker на изолированных HOME/XDG с fake CUL. Исходный план тестов:
   Тесты: fake-CUL desktop observe/control offline, process profile
   run/poll/kill, orphan sweep, рестарт worker-а при живых целях broker-а
   (сверка live_handles: привязка восстановлена и STOP адресуем, либо цель
   подтверждённо завершена до допуска новой работы; второй CUL рядом со
   старым не создаётся), смерть broker-а = typed недоступность
   capabilities при живом fs. Гейты штатные; claim/roadmap обновляются
   только по доказанному.
3. **Owner-live проверка** с согласием: doctor, observe+скриншот, control
   click+indicator, password-role, spill, STOP CUL и process target-а,
   restart worker-а и broker-а по отдельности. Только после неё
   confinement включается по умолчанию и claim называет доказанное и
   исключение по §5.4. **Выполнена: прогоны 2026-12-19 (первый +
   вечерний повтор) и финальный 2026-12-20 на `8609a085` — чеклист
   proven в названном объёме (статус, evidence и остатки в шапке);
   confinement+broker default-on, opt-out явный.** Исторический
   чеклист повторной проверки:
   - targeted screenshot/click/activate по реальному `window_id`
     из discovery (> `2**31-1`, если такой выпадет): запрос доходит
     до backend, кадр/эффект подтверждаются, чужой/закрытый id —
     по-прежнему typed отказ;
   - observe большого дерева (Nautilus или аналог): spill читается
     через broker relay, `truncated=false` при полном walk, либо
     честный `truncated=true` с названной причиной недоступности;
   - control click: Owner смотрит на pill заранее (известное место
     и вид из первого прогона), результат несёт
     `indicator_observed_before_return=true` и
     `indicator_first_observed_ms`; визуальное подтверждение Owner
     фиксируется отдельно от программного evidence;
   - password-role: одноразовое тестовое окно с реальным
     `Gtk.PasswordEntry` без секрета (метод A19,
     `test_host_a19_password_field_hard_deny_live`: окно
     атрибутируется allowlist-приложению, уникальный title, окно
     убивается после; реальный пароль нигде не вводится и не
     нужен) в confined+broker режиме: click/set_text/click_at в
     password element — `password_field` hard deny, dispatch нет.

### Если вариант 1

1. Измерение зоны CUL (п.8.5) + probe технических вопросов §4.1 на хосте.
2. Ruleset builder общей матрицы §4.1, restrict+self-probe, capabilities,
   fail-closed/opt-out. Тесты как в §4.3.
3. Owner-live проверка desktop целиком (§4.3) до включения по умолчанию;
   claim называет матрицу и перевыдачу §3 прямо.

## 10. Проверено / не подтверждено

**Проверено по коду на `68854d23`:** матрица §2 (file:line в таблицах);
CUL и gdbus — прямые потомки демона с env-allowlist; helper наследует домен
демона через `systemd-run --scope` и сам не ограничен; target изолирован
Landlock+seccomp+namespaces; browser не потомок демона и закрыт от него;
mount-директивы unit-а сознательно отсутствуют с зафиксированной причиной;
Landlock LSM активен на хосте, ABI 8.

**Не подтверждено:** внутренности бинаря CUL и glib (HOME/tmp/dconf зона);
грант `/proc/self/mountinfo` под Landlock на этом ядре; seccomp-запрет
connect поверх действующего `SystemCallFilter=@system-service` unit-а
(композиция фильтров, accept-путь); landlock syscall-ы под тем же фильтром;
любой runtime-эффект обоих вариантов. Факт ABI 8 / RESOLVE_UNIX только с
ABI 9 — из документации ядра, на хосте probe-ом не перепроверялся. Design
не является доказательством изоляции; claim `runtime.host_bridge.daemon`
остаётся `partial`.
