#!/bin/sh
# Run every 5 minutes by cron (set up by deploy/aws.ps1): switches the server off once it has gone
# IDLE_MINUTES without a signed-in request (Caddy logs only those) and is not busy, e.g. training.
IDLE_MINUTES=30
# Boost mode (more than 2 CPUs, see deploy/aws.ps1 boost) costs about 18 times more: stop it sooner.
[ "$(nproc)" -gt 2 ] && IDLE_MINUTES=15
ACTIVITY=/opt/vache_id/logs/activity.log

[ "$(awk '{ print int($1 / 60) }' /proc/uptime)" -ge "$IDLE_MINUTES" ] || exit 0
[ -f "$ACTIVITY" ] && [ -n "$(find "$ACTIVITY" -mmin -"$IDLE_MINUTES")" ] && exit 0
awk '{ exit !($2 < 0.5) }' /proc/loadavg || exit 0
logger "vache-id: no activity for $IDLE_MINUTES minutes, stopping the server"
shutdown -h now
