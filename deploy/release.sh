#!/bin/bash
set -euo pipefail

root=/opt/vache_id
latest=https://github.com/maxime-henry/vache_id/releases/latest/download

if [[ ${1:-} == install ]]; then
    install -m 0755 "$0" /usr/local/sbin/vache-id-release
    cat >/etc/systemd/system/vache-id-release.service <<'UNIT'
[Unit]
Description=Apply the latest Vache ID GitHub release
Wants=network-online.target
After=network-online.target docker.service
Requires=docker.service

[Service]
Type=oneshot
TimeoutStartSec=15min
ExecStart=/usr/local/sbin/vache-id-release

[Install]
WantedBy=multi-user.target
UNIT
    systemctl daemon-reload
    systemctl enable vache-id-release.service
    systemctl start vache-id-release.service
    exit
fi

cd "$root"
exec 9>/run/vache-id-release.lock
flock 9
mkdir -p releases
staging=$(mktemp -d "$root/releases/.incoming.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT

compose() {
    local release=$1
    shift
    if [[ "$release" == "$root" ]]; then
        docker compose --project-directory "$root" -p vache_id -f "$root/compose.yaml" "$@"
    else
        VACHE_ID_RELEASE_DIR="$release" docker compose --project-directory "$root" -p vache_id \
            --env-file "$root/settings.env" --env-file "$release/release.env" -f "$release/compose.yaml" "$@"
    fi
}

curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' --max-time 60 \
    --output "$staging/release.tgz" "$latest/release.tgz"
version=$(sha256sum "$staging/release.tgz")
release="$root/releases/${version%% *}"
previous=$(readlink -f current || true)
if [[ "$previous" == "$release" ]]; then
    compose "$release" up -d --no-build --pull never
    sh "$release/deploy/duckdns.sh" 3
    exit
fi
if [[ ! -d "$release" ]]; then
    mkdir "$staging/payload"
    tar -xzf "$staging/release.tgz" -C "$staging/payload" compose.yaml release.env \
        deploy/Caddyfile deploy/autostop.sh deploy/duckdns.sh
    grep -Exq 'VACHE_ID_IMAGE=ghcr.io/maxime-henry/vache_id@sha256:[0-9a-f]{64}' "$staging/payload/release.env"
    mv -T "$staging/payload" "$release"
fi

compose "$release" config --quiet
compose "$release" pull app
compose "$release" pull --policy missing caddy
compose "$release" run --rm --no-deps caddy caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
# The old root-level Compose stack is left untouched for rollback during the first migration.
if [[ ! -f "$previous/compose.yaml" && -f "$root/compose.yaml" ]]; then
    previous=$root
fi

healthy() {
    for _ in {1..20}; do
        if compose "$release" exec -T app python -c \
            'from urllib.request import urlopen; urlopen("http://127.0.0.1:8765/login", timeout=3).close()' \
            && compose "$release" exec -T caddy caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile; then
            return 0
        fi
        sleep 3
    done
    return 1
}

if ! compose "$release" up -d --no-build --pull never || ! healthy; then
    echo 'GitHub release did not start; restoring the previous stack.' >&2
    if [[ -f "$previous/compose.yaml" ]]; then
        compose "$previous" up -d --no-build --pull never
    else
        compose "$release" stop
    fi
    exit 1
fi

ln -sfn "$release" .next-release
mv -Tf .next-release current
printf '%s\n' '*/5 * * * * root sh /opt/vache_id/current/deploy/autostop.sh' \
    '@reboot root sh /opt/vache_id/current/deploy/duckdns.sh' >/etc/cron.d/vache-id-autostop
rm -f /etc/cron.d/vache-id-duckdns
if ! docker image prune -f; then
    echo 'Release applied, but unused image layers could not be cleaned up.' >&2
fi
if ! sh current/deploy/duckdns.sh 3; then
    echo 'Release applied, but DuckDNS could not be updated.' >&2
fi
