#!/bin/sh
# Run at every boot by cron (set up by deploy/aws.ps1): the server gets a new public IP at each start, so this
# points its DuckDNS name to it (without an ip, DuckDNS takes the address the request comes from).
# Optional argument: how many tries, 10 seconds apart (60 by default, while the network comes up).
setting() { sed -n "s/^[[:space:]]*$1[[:space:]]*=//p" /opt/vache_id/settings.env | tail -n 1 | tr -d "\r\"' "; }
DOMAIN=$(setting DUCKDNS_DOMAIN)
TOKEN=$(setting DUCKDNS_TOKEN)
[ -n "$DOMAIN" ] && [ -n "$TOKEN" ] || exit 0

for try in $(seq "${1:-60}"); do
    answer=$(curl -sS --max-time 15 "https://www.duckdns.org/update?domains=$DOMAIN&token=$TOKEN&ip=" 2>/dev/null)
    case "$answer" in
        OK) exit 0 ;;
        KO) logger -s "vache-id: DuckDNS refused to update $DOMAIN.duckdns.org: check DUCKDNS_DOMAIN and DUCKDNS_TOKEN"
            exit 1 ;;
    esac
    sleep 10
done
logger -s "vache-id: DuckDNS does not answer: $DOMAIN.duckdns.org may still give the previous address"
exit 1
