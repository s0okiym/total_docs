#!/usr/bin/env bash
# Robust one-click deployer for yamabiko (tsubasa client) on macOS & Linux.
# Strictly Bash 3.2+ compatible (works with macOS system /bin/bash).
#
# Usage examples:
#   # Recommended: pass your tsubasa:// link (default local proxy: 127.0.0.1:4080)
#   bash deploy_yamabiko_client.sh --link 'tsubasa://PASSWORD@HOST:15300?ip=10.9.0.0%2F24&obfs=tls#main'
#
#   # With custom port, GitHub mirror, and macOS LaunchAgent / Linux systemd --user autostart
#   bash deploy_yamabiko_client.sh --link 'tsubasa://...' --port 4080 --gh-proxy https://gh-proxy.com/ --autostart
#
#   # Using server + password instead of link
#   bash deploy_yamabiko_client.sh --server example.net:15300 --password 'YOUR_SECRET' --port 4080
#
#   # Uninstall
#   bash deploy_yamabiko_client.sh --uninstall

set -Eeuo pipefail
IFS=$'\n\t'

# ---------------------------------------------------------------------------
# Defaults (can be overridden by env vars or CLI flags)
# ---------------------------------------------------------------------------
YAMABIKO_VERSION="${YAMABIKO_VERSION:-v310.34}"
MODE="${YAMABIKO_MODE:-proxy}"
LISTEN_HOST="127.0.0.1"
LISTEN_PORT="${YAMABIKO_PORT:-4080}"
LISTEN_ADDR=""
EXIT_NAME="${YAMABIKO_NAME:-main}"
SERVER="${TSUBASA_SERVER:-}"
PASSWORD="${TSUBASA_PASSWORD:-}"
LINK="${TSUBASA_LINK:-}"
PATHS="${YAMABIKO_PATHS:-4}"
FEC="${YAMABIKO_FEC:-true}"
OBFS="${YAMABIKO_OBFS:-true}"
OBFS_PREFIX="${YAMABIKO_OBFS_PREFIX:-tls}"
LOOK="${YAMABIKO_LOOK:-}"
LOOK_NAME="${YAMABIKO_LOOK_NAME:-}"
TUN_ADDR="${YAMABIKO_TUN_ADDR:-10.9.0.2/24}"
DOMESTIC="${YAMABIKO_DOMESTIC:-cn}"
INSTALL_DIR="${YAMABIKO_DIR:-$HOME/.local/share/yamabiko}"
GH_PROXY="${YAMABIKO_GH_PROXY:-}"
CURL_PROXY="${YAMABIKO_CURL_PROXY:-}"
AUTOSTART=0
FOREGROUND=0
NO_START=0
SKIP_TEST=0
DO_UNINSTALL=0
LAUNCHD_LABEL="io.tsubasa.yamabiko"
LAUNCHD_PLIST="$HOME/Library/LaunchAgents/${LAUNCHD_LABEL}.plist"
SYSTEMD_USER_UNIT="$HOME/.config/systemd/user/yamabiko.service"
CTL_SYMLINK="$HOME/.local/bin/yamabiko-ctl"

TMP_WORK=""
OS_NAME=""
ARCH_NAME=""
VER_NUM=""

# ---------------------------------------------------------------------------
# Logging & cleanup
# ---------------------------------------------------------------------------
if [[ -t 1 ]]; then
  C_RESET=$'\033[0m'
  C_INFO=$'\033[1;34m'
  C_OK=$'\033[1;32m'
  C_WARN=$'\033[1;33m'
  C_ERR=$'\033[1;31m'
else
  C_RESET=""
  C_INFO=""
  C_OK=""
  C_WARN=""
  C_ERR=""
fi

log_info() { printf '%s[INFO]%s %s\n' "$C_INFO" "$C_RESET" "$*"; }
log_ok()   { printf '%s[OK]%s   %s\n' "$C_OK"   "$C_RESET" "$*"; }
log_warn() { printf '%s[WARN]%s %s\n' "$C_WARN" "$C_RESET" "$*" >&2; }
log_err()  { printf '%s[ERR]%s  %s\n' "$C_ERR"  "$C_RESET" "$*" >&2; }
die()      { log_err "$*"; exit 1; }

cleanup() {
  if [[ -n "$TMP_WORK" && -d "$TMP_WORK" ]]; then
    rm -rf "$TMP_WORK"
  fi
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------
usage() {
  cat <<'EOF'
One-click installer and launcher for yamabiko (tsubasa client).

Options:
  --link URL           tsubasa:// connection link (env: TSUBASA_LINK)
  --server HOST:PORT   Server address, e.g. example.net:15300 (env: TSUBASA_SERVER)
  --password SECRET    Shared password (env: TSUBASA_PASSWORD)
  --name NAME          Exit name in config (default: main)
  --port PORT          Local proxy port on 127.0.0.1 (default: 4080)
  --listen ADDR:PORT   Full local proxy bind address (overrides --port)
  --mode MODE          proxy | tun (default: proxy; tun requires root/sudo)
  --tun-addr CIDR      TUN address in tun mode (default: 10.9.0.2/24)
  --domestic CODE      Domestic country code in tun mode (default: cn; or none)
  --paths N            Concurrent UDP paths, 1..16 (default: 4)
  --version VER        yamabiko release tag (default: v310.34)
  --install-dir DIR    Install directory (default: ~/.local/share/yamabiko)
  --gh-proxy PREFIX    GitHub download mirror prefix, e.g. https://gh-proxy.com/
  --curl-proxy URL     Proxy used only for downloading release files
  --autostart          Register background autostart (launchd on macOS, systemd --user on Linux)
  --foreground         Run yamabiko in foreground instead of background
  --no-start           Install binary and write config without starting
  --skip-test          Skip external exit-IP verification after start
  --uninstall          Stop service/process and remove installed files
  -h, --help           Show this help message

Management after install:
  <install-dir>/yamabiko-ctl.sh {start|stop|restart|status|logs|test|uninstall}
  (also symlinked to ~/.local/bin/yamabiko-ctl when possible)
EOF
}

# ---------------------------------------------------------------------------
# Helpers (Bash 3.2 safe)
# ---------------------------------------------------------------------------
require_arg() {
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    die "Option $1 requires a non-empty value."
  fi
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

is_uint() {
  case "${1:-}" in
    ""|*[!0-9]*) return 1 ;;
    *) return 0 ;;
  esac
}

validate_port() {
  local p="$1"
  is_uint "$p" || die "Invalid port '$p': must be an integer 1..65535."
  if [[ "$p" -lt 1 || "$p" -gt 65535 ]]; then
    die "Invalid port '$p': must be in range 1..65535."
  fi
}

validate_paths() {
  local n="$1"
  is_uint "$n" || die "Invalid --paths '$n': must be an integer 1..16."
  if [[ "$n" -lt 1 || "$n" -gt 16 ]]; then
    die "Invalid --paths '$n': must be in range 1..16."
  fi
}

toml_escape() {
  # Escape backslash and double quote for TOML basic strings.
  printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'
}

xml_escape() {
  printf '%s' "$1" | sed \
    -e 's/&/\&amp;/g' \
    -e 's/</\&lt;/g' \
    -e 's/>/\&gt;/g' \
    -e 's/"/\&quot;/g' \
    -e "s/'/\&apos;/g"
}

url_decode() {
  local input="${1//+/ }"
  local out=""
  local i=0
  local len=${#input}
  local ch hex
  while [[ $i -lt $len ]]; do
    ch="${input:$i:1}"
    if [[ "$ch" == "%" && $((i + 2)) -lt $len ]]; then
      hex="${input:$((i + 1)):2}"
      case "$hex" in
        [0-9a-fA-F][0-9a-fA-F])
          # shellcheck disable=SC2059
          printf -v ch "\\x${hex}"
          out="${out}${ch}"
          i=$((i + 3))
          continue
          ;;
      esac
    fi
    out="${out}${ch}"
    i=$((i + 1))
  done
  printf '%s' "$out"
}

parse_listen_addr() {
  local addr="$1"
  if [[ "$addr" == \[*\]*:* ]]; then
    # IPv6 bracketed form: [::1]:4080
    LISTEN_HOST="${addr%]:*}]"
    LISTEN_PORT="${addr##*]:}"
  elif [[ "$addr" == *:* ]]; then
    LISTEN_HOST="${addr%:*}"
    LISTEN_PORT="${addr##*:}"
  else
    die "Invalid --listen '$addr': expected HOST:PORT (e.g. 127.0.0.1:4080)."
  fi
  [[ -n "$LISTEN_HOST" ]] || LISTEN_HOST="127.0.0.1"
  validate_port "$LISTEN_PORT"
  LISTEN_ADDR="${LISTEN_HOST}:${LISTEN_PORT}"
}

parse_tsubasa_link() {
  local raw="$1"
  case "$raw" in
    tsubasa://*) ;;
    *) die "Invalid --link: must start with tsubasa://" ;;
  esac

  local rest="${raw#tsubasa://}"
  local frag=""
  if [[ "$rest" == *"#"* ]]; then
    frag="${rest#*#}"
    rest="${rest%%#*}"
  fi

  local query=""
  if [[ "$rest" == *"?"* ]]; then
    query="${rest#*\?}"
    rest="${rest%%\?*}"
  fi

  local auth_host="$rest"
  # Strip any trailing slash path
  auth_host="${auth_host%%/*}"

  if [[ "$auth_host" != *"@"* ]]; then
    die "Invalid --link: missing password@host:port section."
  fi

  local enc_pass="${auth_host%@*}"
  local hostport="${auth_host##*@}"
  [[ -n "$enc_pass" ]] || die "Invalid --link: empty password."
  [[ -n "$hostport" ]] || die "Invalid --link: empty host:port."

  PASSWORD="$(url_decode "$enc_pass")"
  SERVER="$hostport"

  if [[ -n "$frag" ]]; then
    local decoded_frag
    decoded_frag="$(url_decode "$frag")"
    # Avoid '=' or newlines in exit alias name
    decoded_frag="$(printf '%s' "$decoded_frag" | tr -d '=\r\n')"
    if [[ -n "$decoded_frag" ]]; then
      EXIT_NAME="$decoded_frag"
    fi
  fi

  if [[ -n "$query" ]]; then
    local old_ifs="$IFS"
    IFS='&'
    set -f
    local kv k v
    for kv in $query; do
      [[ -n "$kv" ]] || continue
      if [[ "$kv" == *"="* ]]; then
        k="${kv%%=*}"
        v="$(url_decode "${kv#*=}")"
      else
        k="$kv"
        v=""
      fi
      case "$k" in
        obfs)
          if [[ "$v" == "none" || "$v" == "false" || "$v" == "0" ]]; then
            OBFS="false"
          else
            OBFS="true"
            if [[ "$v" == "tls" ]]; then
              OBFS_PREFIX="tls"
            fi
          fi
          ;;
        look)
          LOOK="$v"
          ;;
        sni|look-name)
          LOOK_NAME="$v"
          ;;
        ip)
          # Link may carry client subnet (e.g. 10.9.0.0/24) or address; only keep explicit host IP
          if [[ -n "$v" && "$v" != *"*"* ]]; then
            case "$v" in
              *.0/*) ;; # pool CIDR; keep configured TUN_ADDR
              *) TUN_ADDR="$v" ;;
            esac
          fi
          ;;
        fec)
          if [[ "$v" == "false" || "$v" == "0" ]]; then
            FEC="false"
          else
            FEC="true"
          fi
          ;;
        paths)
          if [[ -n "$v" ]]; then
            PATHS="$v"
          fi
          ;;
      esac
    done
    set +f
    IFS="$old_ifs"
  fi

  # Per upstream spec: look = "quic" replaces [obfs]
  if [[ "$LOOK" == "quic" ]]; then
    OBFS="false"
  fi
}

detect_platform() {
  local uname_s uname_m
  uname_s="$(uname -s)"
  uname_m="$(uname -m)"

  case "$uname_s" in
    Darwin) OS_NAME="darwin" ;;
    Linux)  OS_NAME="linux" ;;
    *) die "Unsupported OS '$uname_s'. This script supports macOS and Linux." ;;
  esac

  # On Apple Silicon Macs running inside a Rosetta x86_64 shell, prefer native arm64.
  if [[ "$OS_NAME" == "darwin" && "$uname_m" == "x86_64" ]]; then
    if [[ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" == "1" ]]; then
      log_info "Detected Rosetta shell on Apple Silicon; selecting native arm64 binary."
      uname_m="arm64"
    fi
  fi

  case "$uname_m" in
    arm64|aarch64) ARCH_NAME="arm64" ;;
    x86_64|amd64)  ARCH_NAME="amd64" ;;
    *) die "Unsupported CPU architecture '$uname_m'." ;;
  esac
}

sha256_file() {
  local f="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$f" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$f" | awk '{print $1}'
  else
    die "Neither sha256sum nor shasum is available to verify download checksum."
  fi
}

normalize_gh_prefix() {
  local p="$1"
  if [[ -z "$p" ]]; then
    printf ''
    return
  fi
  case "$p" in
    */) printf '%s' "$p" ;;
    *)  printf '%s/' "$p" ;;
  esac
}

is_pid_running() {
  local pid="$1"
  is_uint "$pid" && kill -0 "$pid" 2>/dev/null
}

is_managed_yamabiko_pid() {
  local pid="$1"
  is_pid_running "$pid" || return 1
  local cmdline=""
  cmdline="$(ps -p "$pid" -o command= 2>/dev/null || true)"
  case "$cmdline" in
    *"yamabiko"*) return 0 ;;
    *) return 1 ;;
  esac
}

stop_managed_process() {
  local pid_file="$INSTALL_DIR/yamabiko.pid"
  local sock_file="$INSTALL_DIR/yamabiko.sock"

  if [[ "$OS_NAME" == "darwin" && -f "$LAUNCHD_PLIST" ]]; then
    launchctl unload "$LAUNCHD_PLIST" >/dev/null 2>&1 || true
  fi
  if [[ "$OS_NAME" == "linux" && -f "$SYSTEMD_USER_UNIT" ]]; then
    if command -v systemctl >/dev/null 2>&1; then
      systemctl --user stop yamabiko.service >/dev/null 2>&1 || true
    fi
  fi

  # Try graceful shutdown via control socket first.
  if [[ -S "$sock_file" ]] && command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 --unix-socket "$sock_file" -X POST http://localhost/quit >/dev/null 2>&1 || true
    sleep 1
  fi

  if [[ -f "$pid_file" ]]; then
    local old_pid=""
    old_pid="$(tr -d '[:space:]' < "$pid_file" 2>/dev/null || true)"
    if is_managed_yamabiko_pid "$old_pid"; then
      kill "$old_pid" 2>/dev/null || true
      local i=0
      while [[ $i -lt 10 ]] && is_pid_running "$old_pid"; do
        sleep 0.5
        i=$((i + 1))
      done
      if is_pid_running "$old_pid"; then
        log_warn "Force-killing lingering yamabiko PID $old_pid"
        kill -9 "$old_pid" 2>/dev/null || true
      fi
    fi
    rm -f "$pid_file"
  fi
}

check_port_available() {
  local port="$1"
  local info=""
  if command -v lsof >/dev/null 2>&1; then
    info="$(lsof -nP -iTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)"
  elif command -v ss >/dev/null 2>&1; then
    info="$(ss -ltnp "sport = :${port}" 2>/dev/null | tail -n +2 || true)"
  fi

  if [[ -n "$info" ]]; then
    log_err "Port ${port} is already in use:"
    printf '%s\n' "$info" >&2
    die "Stop the conflicting process or re-run with --port <other-port>."
  fi
}

do_uninstall() {
  detect_platform
  log_info "Uninstalling yamabiko from $INSTALL_DIR ..."
  stop_managed_process

  if [[ "$OS_NAME" == "darwin" && -f "$LAUNCHD_PLIST" ]]; then
    launchctl unload "$LAUNCHD_PLIST" >/dev/null 2>&1 || true
    rm -f "$LAUNCHD_PLIST"
    log_ok "Removed LaunchAgent $LAUNCHD_PLIST"
  fi

  if [[ "$OS_NAME" == "linux" && -f "$SYSTEMD_USER_UNIT" ]]; then
    if command -v systemctl >/dev/null 2>&1; then
      systemctl --user disable --now yamabiko.service >/dev/null 2>&1 || true
      systemctl --user daemon-reload >/dev/null 2>&1 || true
    fi
    rm -f "$SYSTEMD_USER_UNIT"
    log_ok "Removed systemd user unit $SYSTEMD_USER_UNIT"
  fi

  if [[ -L "$CTL_SYMLINK" ]]; then
    local target=""
    target="$(readlink "$CTL_SYMLINK" 2>/dev/null || true)"
    if [[ "$target" == "$INSTALL_DIR/yamabiko-ctl.sh" ]]; then
      rm -f "$CTL_SYMLINK"
      log_ok "Removed symlink $CTL_SYMLINK"
    fi
  fi

  if [[ -d "$INSTALL_DIR" ]]; then
    rm -rf "$INSTALL_DIR"
    log_ok "Removed $INSTALL_DIR"
  else
    log_info "$INSTALL_DIR does not exist; nothing else to remove."
  fi

  log_ok "Uninstall complete."
}

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --link)       require_arg "$@"; LINK="$2"; shift 2 ;;
    --server)     require_arg "$@"; SERVER="$2"; shift 2 ;;
    --password)   require_arg "$@"; PASSWORD="$2"; shift 2 ;;
    --name)       require_arg "$@"; EXIT_NAME="$2"; shift 2 ;;
    --port)       require_arg "$@"; LISTEN_PORT="$2"; LISTEN_ADDR=""; shift 2 ;;
    --listen)     require_arg "$@"; LISTEN_ADDR="$2"; shift 2 ;;
    --mode)       require_arg "$@"; MODE="$2"; shift 2 ;;
    --tun-addr)   require_arg "$@"; TUN_ADDR="$2"; shift 2 ;;
    --domestic)   require_arg "$@"; DOMESTIC="$2"; shift 2 ;;
    --paths)      require_arg "$@"; PATHS="$2"; shift 2 ;;
    --version)    require_arg "$@"; YAMABIKO_VERSION="$2"; shift 2 ;;
    --install-dir) require_arg "$@"; INSTALL_DIR="$2"; shift 2 ;;
    --gh-proxy)   require_arg "$@"; GH_PROXY="$2"; shift 2 ;;
    --curl-proxy) require_arg "$@"; CURL_PROXY="$2"; shift 2 ;;
    --autostart)  AUTOSTART=1; shift ;;
    --foreground) FOREGROUND=1; shift ;;
    --no-start)   NO_START=1; shift ;;
    --skip-test)  SKIP_TEST=1; shift ;;
    --uninstall)  DO_UNINSTALL=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *) die "Unknown option: $1 (use --help for usage)" ;;
  esac
done

if [[ "$DO_UNINSTALL" -eq 1 ]]; then
  do_uninstall
  exit 0
fi

# ---------------------------------------------------------------------------
# Validate inputs & interactive fallback
# ---------------------------------------------------------------------------
detect_platform
require_cmd curl
require_cmd tar
require_cmd awk
require_cmd mktemp
require_cmd sed

case "$MODE" in
  proxy|tun) ;;
  *) die "Invalid --mode '$MODE': expected 'proxy' or 'tun'." ;;
esac

if [[ -n "$LISTEN_ADDR" ]]; then
  parse_listen_addr "$LISTEN_ADDR"
else
  validate_port "$LISTEN_PORT"
  LISTEN_ADDR="${LISTEN_HOST}:${LISTEN_PORT}"
fi

# Strip leading 'v' for archive filenames while preserving 'v' for GitHub tag
VER_NUM="${YAMABIKO_VERSION#v}"
VER_TAG="v${VER_NUM}"

if [[ -n "$LINK" ]]; then
  parse_tsubasa_link "$LINK"
fi

# If missing credentials and attached to a terminal, prompt interactively
if [[ -z "$SERVER" || -z "$PASSWORD" ]]; then
  if [[ -r /dev/tty && -t 0 ]]; then
    log_info "No complete --link or --server/--password provided; entering interactive setup."
    printf 'Paste tsubasa:// link (or press Enter to input server & password): ' > /dev/tty
    IFS= read -r interactive_link < /dev/tty || true
    if [[ -n "$interactive_link" ]]; then
      parse_tsubasa_link "$interactive_link"
    else
      if [[ -z "$SERVER" ]]; then
        printf 'Server (HOST:PORT): ' > /dev/tty
        IFS= read -r SERVER < /dev/tty || true
      fi
      if [[ -z "$PASSWORD" ]]; then
        printf 'Password (hidden): ' > /dev/tty
        IFS= read -rs PASSWORD < /dev/tty || true
        printf '\n' > /dev/tty
      fi
    fi
  fi
fi

[[ -n "$SERVER" ]] || die "Missing server address. Provide --link 'tsubasa://...' or --server HOST:PORT --password SECRET."
[[ -n "$PASSWORD" ]] || die "Missing password. Provide --link 'tsubasa://...' or --password SECRET (or TSUBASA_PASSWORD env)."
if [[ "$SERVER" != *:* ]]; then
  die "Server '$SERVER' is missing a port (expected HOST:PORT, e.g. example.net:15300)."
fi
validate_paths "$PATHS"

if [[ "$MODE" == "tun" && "$AUTOSTART" -eq 1 ]]; then
  die "--autostart is only supported in proxy mode (tun mode requires root/sudo)."
fi
if [[ "$FOREGROUND" -eq 1 && "$AUTOSTART" -eq 1 ]]; then
  die "--foreground and --autostart cannot be used together."
fi
if [[ "$MODE" == "tun" && "$NO_START" -eq 0 && "$(id -u)" -ne 0 ]]; then
  log_warn "tun mode requires root privileges. Re-run with sudo, or use --no-start to install files first."
  die "Refusing to start tun mode without root."
fi

# ---------------------------------------------------------------------------
# Download, verify checksum, extract & install
# ---------------------------------------------------------------------------
TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/yamabiko-deploy.XXXXXX")"
ARCHIVE_NAME="yamabiko-${VER_NUM}-${OS_NAME}-${ARCH_NAME}.tar.gz"
SUMS_NAME="SHA256SUMS-${VER_NUM}"
BASE_URL="https://github.com/AFK-in-RL/yamabiko/releases/download/${VER_TAG}"
PREFIX="$(normalize_gh_prefix "$GH_PROXY")"
ARCHIVE_URL="${PREFIX}${BASE_URL}/${ARCHIVE_NAME}"
SUMS_URL="${PREFIX}${BASE_URL}/${SUMS_NAME}"

CURL_OPTS=(-fSL --retry 3 --retry-delay 2 --connect-timeout 15 --max-time 180)
if [[ -n "$CURL_PROXY" ]]; then
  CURL_OPTS+=(-x "$CURL_PROXY")
fi

log_info "Target platform: ${OS_NAME}/${ARCH_NAME}, version: ${VER_TAG}, mode: ${MODE}"
log_info "Downloading ${ARCHIVE_NAME} ..."
if ! curl "${CURL_OPTS[@]}" -o "$TMP_WORK/$ARCHIVE_NAME" "$ARCHIVE_URL"; then
  die "Failed to download ${ARCHIVE_URL}. If GitHub is slow/blocked, try --gh-proxy or --curl-proxy."
fi

log_info "Downloading ${SUMS_NAME} ..."
if ! curl "${CURL_OPTS[@]}" -o "$TMP_WORK/$SUMS_NAME" "$SUMS_URL"; then
  die "Failed to download ${SUMS_URL}."
fi

log_info "Verifying SHA-256 checksum ..."
EXPECTED_HASH="$(awk -v f="$ARCHIVE_NAME" '{
  name = $2
  sub(/^\*/, "", name)
  if (name == f) { print $1; exit }
}' "$TMP_WORK/$SUMS_NAME")"
[[ -n "$EXPECTED_HASH" ]] || die "Entry for ${ARCHIVE_NAME} not found in ${SUMS_NAME}."

ACTUAL_HASH="$(sha256_file "$TMP_WORK/$ARCHIVE_NAME")"
if [[ "$ACTUAL_HASH" != "$EXPECTED_HASH" ]]; then
  die "SHA-256 mismatch for ${ARCHIVE_NAME}! expected=${EXPECTED_HASH} actual=${ACTUAL_HASH}"
fi
log_ok "Checksum verified (${ACTUAL_HASH})"

mkdir -p "$TMP_WORK/extract"
tar -xzf "$TMP_WORK/$ARCHIVE_NAME" -C "$TMP_WORK/extract"
BIN_SRC="$(find "$TMP_WORK/extract" -type f -name "yamabiko" | head -n 1 || true)"
[[ -n "$BIN_SRC" && -f "$BIN_SRC" ]] || die "yamabiko binary not found inside ${ARCHIVE_NAME}."
chmod 755 "$BIN_SRC"

if [[ "$OS_NAME" == "darwin" ]] && command -v xattr >/dev/null 2>&1; then
  xattr -dr com.apple.quarantine "$BIN_SRC" 2>/dev/null || true
fi

BIN_VERSION="$("$BIN_SRC" -version 2>&1 || true)"
[[ -n "$BIN_VERSION" ]] || die "Downloaded yamabiko binary failed to execute."
log_ok "Binary verified: ${BIN_VERSION}"

# Stop existing managed instance before replacing binary
mkdir -p "$INSTALL_DIR"
chmod 700 "$INSTALL_DIR"
stop_managed_process

cp -f "$BIN_SRC" "$INSTALL_DIR/yamabiko.new"
chmod 755 "$INSTALL_DIR/yamabiko.new"
if [[ "$OS_NAME" == "darwin" ]] && command -v xattr >/dev/null 2>&1; then
  xattr -d com.apple.quarantine "$INSTALL_DIR/yamabiko.new" 2>/dev/null || true
fi
mv -f "$INSTALL_DIR/yamabiko.new" "$INSTALL_DIR/yamabiko"
log_ok "Installed $INSTALL_DIR/yamabiko"

# ---------------------------------------------------------------------------
# Write yamabiko.toml safely (backup existing, chmod 600)
# ---------------------------------------------------------------------------
CFG_PATH="$INSTALL_DIR/yamabiko.toml"
if [[ -f "$CFG_PATH" ]]; then
  BACKUP_PATH="${CFG_PATH}.bak.$(date +%Y%m%d%H%M%S)"
  cp -p "$CFG_PATH" "$BACKUP_PATH"
  chmod 600 "$BACKUP_PATH"
  log_info "Backed up existing config to $BACKUP_PATH"
fi

ESC_PASS="$(toml_escape "$PASSWORD")"
ESC_EXIT="$(toml_escape "${EXIT_NAME}=${SERVER}")"
ESC_LISTEN="$(toml_escape "$LISTEN_ADDR")"
ESC_TUN_ADDR="$(toml_escape "$TUN_ADDR")"
ESC_DOMESTIC="$(toml_escape "$DOMESTIC")"
ESC_OBFS_PREFIX="$(toml_escape "$OBFS_PREFIX")"
ESC_LOOK="$(toml_escape "$LOOK")"
ESC_LOOK_NAME="$(toml_escape "$LOOK_NAME")"

UMASK_OLD="$(umask)"
umask 077
{
  printf '# Generated by deploy_yamabiko_client.sh on %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'password = "%s"\n' "$ESC_PASS"
  printf 'exits    = ["%s"]\n' "$ESC_EXIT"
  if [[ "$MODE" == "proxy" ]]; then
    printf 'socks-listen = "%s"\n' "$ESC_LISTEN"
  else
    printf 'tun-addr = "%s"\n' "$ESC_TUN_ADDR"
  fi
  printf 'paths    = %s\n' "$PATHS"
  printf 'control  = "unix:yamabiko.sock"\n'

  if [[ "$LOOK" == "quic" ]]; then
    printf 'look      = "%s"\n' "$ESC_LOOK"
    if [[ -n "$LOOK_NAME" ]]; then
      printf 'look-name = "%s"\n' "$ESC_LOOK_NAME"
    fi
  fi

  printf '\n[fec]\n'
  printf 'enabled = %s\n' "$FEC"

  printf '\n[obfs]\n'
  if [[ "$LOOK" == "quic" ]]; then
    printf 'enabled = false\n'
  else
    printf 'enabled = %s\n' "$OBFS"
    if [[ "$OBFS" == "true" ]]; then
      printf 'prefix  = "%s"\n' "$ESC_OBFS_PREFIX"
    fi
  fi

  if [[ "$MODE" == "tun" ]]; then
    printf '\n[route]\n'
    printf 'domestic = "%s"\n' "$ESC_DOMESTIC"
  fi
} > "$CFG_PATH"
umask "$UMASK_OLD"
chmod 600 "$CFG_PATH"
log_ok "Wrote $CFG_PATH (mode 600)"

# ---------------------------------------------------------------------------
# Generate management helper yamabiko-ctl.sh
# ---------------------------------------------------------------------------
CTL_PATH="$INSTALL_DIR/yamabiko-ctl.sh"
cat > "$CTL_PATH" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

INSTALL_DIR="$(printf '%s' "$INSTALL_DIR")"
BIN="\$INSTALL_DIR/yamabiko"
CFG="\$INSTALL_DIR/yamabiko.toml"
PID_FILE="\$INSTALL_DIR/yamabiko.pid"
LOG_FILE="\$INSTALL_DIR/yamabiko.log"
SOCK_FILE="\$INSTALL_DIR/yamabiko.sock"
MODE="$(printf '%s' "$MODE")"
LISTEN_ADDR="$(printf '%s' "$LISTEN_ADDR")"
LAUNCHD_LABEL="$(printf '%s' "$LAUNCHD_LABEL")"
LAUNCHD_PLIST="$(printf '%s' "$LAUNCHD_PLIST")"
SYSTEMD_USER_UNIT="$(printf '%s' "$SYSTEMD_USER_UNIT")"

is_running() {
  local pid=""
  [[ -f "\$PID_FILE" ]] && pid="\$(tr -d '[:space:]' < "\$PID_FILE" 2>/dev/null || true)"
  case "\$pid" in
    ""|*[!0-9]*) return 1 ;;
  esac
  kill -0 "\$pid" 2>/dev/null
}

start_svc() {
  if [[ -f "\$LAUNCHD_PLIST" ]] && command -v launchctl >/dev/null 2>&1; then
    launchctl load -w "\$LAUNCHD_PLIST" 2>/dev/null || launchctl start "\$LAUNCHD_LABEL"
    echo "Started via launchd (\$LAUNCHD_LABEL)"
    return
  fi
  if [[ -f "\$SYSTEMD_USER_UNIT" ]] && command -v systemctl >/dev/null 2>&1; then
    systemctl --user start yamabiko.service
    echo "Started via systemd --user (yamabiko.service)"
    return
  fi
  if is_running; then
    echo "yamabiko is already running (PID \$(cat "\$PID_FILE"))."
    return
  fi
  nohup "\$BIN" -config "\$CFG" >> "\$LOG_FILE" 2>&1 < /dev/null &
  echo "\$!" > "\$PID_FILE"
  echo "Started yamabiko (PID \$(cat "\$PID_FILE")), log: \$LOG_FILE"
}

stop_svc() {
  if [[ -f "\$LAUNCHD_PLIST" ]] && command -v launchctl >/dev/null 2>&1; then
    launchctl unload "\$LAUNCHD_PLIST" 2>/dev/null || true
  fi
  if [[ -f "\$SYSTEMD_USER_UNIT" ]] && command -v systemctl >/dev/null 2>&1; then
    systemctl --user stop yamabiko.service 2>/dev/null || true
  fi
  if [[ -S "\$SOCK_FILE" ]] && command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 --unix-socket "\$SOCK_FILE" -X POST http://localhost/quit >/dev/null 2>&1 || true
    sleep 1
  fi
  if is_running; then
    local pid
    pid="\$(cat "\$PID_FILE")"
    kill "\$pid" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 "\$pid" 2>/dev/null || break
      sleep 0.5
    done
    kill -9 "\$pid" 2>/dev/null || true
  fi
  rm -f "\$PID_FILE"
  echo "Stopped yamabiko."
}

status_svc() {
  if [[ -f "\$LAUNCHD_PLIST" ]] && command -v launchctl >/dev/null 2>&1; then
    launchctl list | grep "\$LAUNCHD_LABEL" || echo "launchd service not loaded"
  elif [[ -f "\$SYSTEMD_USER_UNIT" ]] && command -v systemctl >/dev/null 2>&1; then
    systemctl --user status yamabiko.service --no-pager || true
  elif is_running; then
    echo "running (PID \$(cat "\$PID_FILE"))"
  else
    echo "stopped"
  fi
  if [[ -S "\$SOCK_FILE" ]] && command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 --unix-socket "\$SOCK_FILE" http://localhost/status 2>/dev/null || true
    echo
  fi
}

test_svc() {
  if [[ "\$MODE" == "proxy" ]]; then
    curl -fsS --max-time 15 -x "socks5h://\${LISTEN_ADDR}" https://ifconfig.me || curl -fsS --max-time 15 -x "socks5h://\${LISTEN_ADDR}" https://api.ipify.org
  else
    curl -fsS --max-time 15 https://ifconfig.me || curl -fsS --max-time 15 https://api.ipify.org
  fi
  echo
}

case "\${1:-status}" in
  start)     start_svc ;;
  stop)      stop_svc ;;
  restart)   stop_svc; sleep 1; start_svc ;;
  status)    status_svc ;;
  logs)      tail -n 60 -f "\$LOG_FILE" ;;
  test)      test_svc ;;
  uninstall)
    stop_svc
    [[ -f "\$LAUNCHD_PLIST" ]] && rm -f "\$LAUNCHD_PLIST"
    if [[ -f "\$SYSTEMD_USER_UNIT" ]]; then
      systemctl --user disable yamabiko.service 2>/dev/null || true
      rm -f "\$SYSTEMD_USER_UNIT"
      systemctl --user daemon-reload 2>/dev/null || true
    fi
    rm -rf "\$INSTALL_DIR"
    echo "Removed \$INSTALL_DIR"
    ;;
  *)
    echo "Usage: \$0 {start|stop|restart|status|logs|test|uninstall}"
    exit 1
    ;;
esac
EOF
chmod 755 "$CTL_PATH"

if mkdir -p "$HOME/.local/bin" 2>/dev/null; then
  ln -sf "$CTL_PATH" "$CTL_SYMLINK" 2>/dev/null || true
fi
log_ok "Created helper $CTL_PATH"

# ---------------------------------------------------------------------------
# Start & verify
# ---------------------------------------------------------------------------
if [[ "$NO_START" -eq 1 ]]; then
  log_ok "Installation complete (--no-start). Start later with: $CTL_PATH start"
  exit 0
fi

if [[ "$MODE" == "proxy" ]]; then
  check_port_available "$LISTEN_PORT"
fi

if [[ "$FOREGROUND" -eq 1 ]]; then
  log_info "Starting yamabiko in foreground (Ctrl+C to stop) ..."
  if [[ "$MODE" == "proxy" ]]; then
    log_info "Local SOCKS5/HTTP proxy: ${LISTEN_ADDR}"
  fi
  exec "$INSTALL_DIR/yamabiko" -config "$CFG_PATH"
fi

LOG_FILE="$INSTALL_DIR/yamabiko.log"
PID_FILE="$INSTALL_DIR/yamabiko.pid"
: > "$LOG_FILE"
chmod 600 "$LOG_FILE"

if [[ "$AUTOSTART" -eq 1 ]]; then
  if [[ "$OS_NAME" == "darwin" ]]; then
    mkdir -p "$HOME/Library/LaunchAgents"
    cat > "$LAUNCHD_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$(xml_escape "$LAUNCHD_LABEL")</string>
  <key>ProgramArguments</key>
  <array>
    <string>$(xml_escape "$INSTALL_DIR/yamabiko")</string>
    <string>-config</string>
    <string>$(xml_escape "$CFG_PATH")</string>
  </array>
  <key>WorkingDirectory</key>
  <string>$(xml_escape "$INSTALL_DIR")</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>$(xml_escape "$LOG_FILE")</string>
  <key>StandardErrorPath</key>
  <string>$(xml_escape "$LOG_FILE")</string>
</dict>
</plist>
EOF
    launchctl load -w "$LAUNCHD_PLIST"
    log_ok "Installed and started LaunchAgent: $LAUNCHD_PLIST"
  else
    if command -v systemctl >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
      mkdir -p "$(dirname "$SYSTEMD_USER_UNIT")"
      cat > "$SYSTEMD_USER_UNIT" <<EOF
[Unit]
Description=yamabiko tsubasa client (proxy mode)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${INSTALL_DIR}
ExecStart=${INSTALL_DIR}/yamabiko -config ${CFG_PATH}
Restart=on-failure
RestartSec=5s
StandardOutput=append:${LOG_FILE}
StandardError=append:${LOG_FILE}

[Install]
WantedBy=default.target
EOF
      systemctl --user daemon-reload
      systemctl --user enable --now yamabiko.service
      log_ok "Installed and started systemd user unit: $SYSTEMD_USER_UNIT"
    else
      log_warn "systemd --user is not available; falling back to background nohup launch."
      nohup "$INSTALL_DIR/yamabiko" -config "$CFG_PATH" >> "$LOG_FILE" 2>&1 < /dev/null &
      echo "$!" > "$PID_FILE"
    fi
  fi
else
  nohup "$INSTALL_DIR/yamabiko" -config "$CFG_PATH" >> "$LOG_FILE" 2>&1 < /dev/null &
  echo "$!" > "$PID_FILE"
fi

# Wait for startup, port bind, and stream negotiation (up to 15s)
log_info "Waiting for yamabiko to initialize ..."
READY=0
STREAMS_OK=0
PACKET_MODE=0
ELAPSED=0
while [[ $ELAPSED -lt 15 ]]; do
  if [[ -f "$PID_FILE" ]]; then
    CUR_PID="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
    if ! is_pid_running "$CUR_PID"; then
      log_err "yamabiko exited unexpectedly. Last 40 log lines:"
      tail -n 40 "$LOG_FILE" >&2 || true
      exit 1
    fi
  fi

  if grep -q "the exit takes streams" "$LOG_FILE" 2>/dev/null; then
    STREAMS_OK=1
  fi
  if grep -q "PACKET MODE, NOT STREAMS" "$LOG_FILE" 2>/dev/null; then
    PACKET_MODE=1
  fi

  PORT_OK=1
  if [[ "$MODE" == "proxy" ]]; then
    PORT_OK=0
    if command -v lsof >/dev/null 2>&1; then
      lsof -nP -iTCP:"$LISTEN_PORT" -sTCP:LISTEN >/dev/null 2>&1 && PORT_OK=1
    elif command -v ss >/dev/null 2>&1; then
      ss -ltn "sport = :${LISTEN_PORT}" 2>/dev/null | grep -q ":${LISTEN_PORT}" && PORT_OK=1
    else
      PORT_OK=1
    fi
  fi

  if [[ "$PORT_OK" -eq 1 && ( "$STREAMS_OK" -eq 1 || "$PACKET_MODE" -eq 1 ) ]]; then
    READY=1
    break
  fi

  sleep 1
  ELAPSED=$((ELAPSED + 1))
done

if [[ "$STREAMS_OK" -eq 1 ]]; then
  log_ok "Negotiated stream mode ('the exit takes streams')."
elif [[ "$PACKET_MODE" -eq 1 ]]; then
  log_warn "Server negotiated PACKET MODE, NOT STREAMS. Check server -streams flag."
elif [[ "$READY" -eq 0 ]]; then
  log_warn "Timed out waiting for stream negotiation message; check logs: $LOG_FILE"
fi

if [[ "$MODE" == "proxy" ]]; then
  log_ok "Local SOCKS5/HTTP proxy listening on ${LISTEN_ADDR}"
fi

if [[ "$SKIP_TEST" -eq 0 ]]; then
  log_info "Verifying outbound connectivity through yamabiko ..."
  EXIT_IP=""
  if [[ "$MODE" == "proxy" ]]; then
    EXIT_IP="$(curl -fsS --max-time 15 -x "socks5h://${LISTEN_ADDR}" https://ifconfig.me 2>/dev/null \
      || curl -fsS --max-time 15 -x "socks5h://${LISTEN_ADDR}" https://api.ipify.org 2>/dev/null \
      || true)"
  else
    EXIT_IP="$(curl -fsS --max-time 15 https://ifconfig.me 2>/dev/null \
      || curl -fsS --max-time 15 https://api.ipify.org 2>/dev/null \
      || true)"
  fi

  if [[ -n "$EXIT_IP" ]]; then
    log_ok "Proxy connectivity verified! Exit IP: ${EXIT_IP}"
  else
    log_warn "Could not verify exit IP (network/firewall/UDP QoS?). Inspect logs with: $CTL_PATH logs"
  fi
fi

cat <<EOF

------------------------------------------------------------------------
yamabiko deployed successfully!
  Install dir : ${INSTALL_DIR}
  Config      : ${CFG_PATH}
  Log         : ${LOG_FILE}
  Mode        : ${MODE}
$(if [[ "$MODE" == "proxy" ]]; then printf '  Proxy       : socks5h://%s (also HTTP CONNECT on %s)\n' "$LISTEN_ADDR" "$LISTEN_ADDR"; fi)

Manage:
  ${CTL_PATH} status
  ${CTL_PATH} logs
  ${CTL_PATH} test
  ${CTL_PATH} restart
  ${CTL_PATH} stop
  ${CTL_PATH} uninstall
$(if [[ "$MODE" == "proxy" ]]; then
  printf '\nQuick test:\n  curl -x socks5h://%s https://ifconfig.me\n' "$LISTEN_ADDR"
fi)
------------------------------------------------------------------------
EOF
