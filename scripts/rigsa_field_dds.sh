#!/usr/bin/env bash
# Source this file (do not execute it) to configure ROS 2 Foxy or Humble for
# Fast DDS unicast-only UDPv4 discovery with ONE explicit peer, over a wired
# LAN or Tailscale. It exports environment variables and writes one profile
# XML file under ${XDG_RUNTIME_DIR:-/tmp}. It does not touch interfaces,
# routes, firewall rules, or any other host setting.
#
# Usage:
#   source scripts/rigsa_field_dds.sh PEER_IPV4 [DOMAIN]
#
#   PEER_IPV4  Reachable IPv4 of the OTHER computer (LAN address or Tailscale
#              100.x.y.z). The local address is chosen by the kernel route to
#              this peer (`ip -4 route get`), so the right interface is used
#              for both LAN and tailscale0.
#   DOMAIN     ROS_DOMAIN_ID, integer 0-232 (default 42).
#
# Run it in EVERY terminal on BOTH computers (each with the other's IPv4)
# AFTER sourcing /opt/ros/<distro>/setup.bash and before any ros2 command.
# To undo: open a new terminal (or unset the exported variables below).
#
# Notes / care points:
#  * Foxy ships Fast DDS 2.0.x, Humble ships 2.6.x. Only elements common to
#    both are used (interfaceWhiteList, initialPeersList, metatraffic and
#    default unicast locators, builtin multicast lists left empty).
#  * An explicit unicast metatraffic list makes Fast DDS skip its default
#    multicast metatraffic locator; user-data multicast is not configured.
#    Check once with `ros2 topic list` / `ros2 topic hz` across the link; if
#    two hosts use mismatched profiles discovery fails silently.
#  * Locators carry no port: Fast DDS derives ports from the domain
#    (7400 + 250*domain + ...), so both sides MUST use the same DOMAIN and
#    any firewall must allow UDP in that range (this script does not change it).
#  * Loopback is listed so processes on the same host still discover each
#    other; the remote side may see a 127.0.0.1 locator and harmlessly ignore it.
#  * The peer must be a different host: a local/loopback peer is rejected.
#  * Reliability is a per-endpoint ROS QoS setting, not a participant one;
#    this profile only pins transport/discovery. Nodes must request
#    RELIABLE themselves where it matters.
#  * ROS_LOCALHOST_ONLY=0 is forced (=1 would restrict to loopback).
#  * Tailscale: UDP works through the tunnel but MTU is ~1280; the UDP-only
#    transport keeps datagrams below 65500 and Fast DDS fragments, so large
#    clouds are fine but latency is higher than wired LAN.

_rigsa_field_dds() {
    local peer="${1:-}" domain="${2:-42}"

    if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
        echo "usage: source scripts/rigsa_field_dds.sh PEER_IPV4 [DOMAIN]" >&2
        return 2
    fi

    # Strict dotted-quad, each octet 0-255, no leading zeros.
    local o_re='(0|[1-9][0-9]{0,2})'
    if ! [[ "$peer" =~ ^${o_re}\.${o_re}\.${o_re}\.${o_re}$ ]]; then
        echo "rigsa_field_dds: PEER_IPV4 '$peer' is not a dotted IPv4 address" >&2
        return 2
    fi
    local oct
    for oct in "${BASH_REMATCH[@]:1:4}"; do
        if [ "$oct" -gt 255 ]; then
            echo "rigsa_field_dds: PEER_IPV4 '$peer' has an octet above 255" >&2
            return 2
        fi
    done
    local first=${BASH_REMATCH[1]}
    if [ "$first" -eq 0 ] || [ "$first" -eq 127 ] || [ "$first" -ge 224 ]; then
        echo "rigsa_field_dds: PEER_IPV4 '$peer' must be a unicast address of another host" >&2
        return 2
    fi

    if ! [[ "$domain" =~ ^[0-9]{1,3}$ ]] || [ "$((10#$domain))" -gt 232 ]; then
        echo "rigsa_field_dds: DOMAIN '$domain' must be an integer 0-232" >&2
        return 2
    fi
    domain=$((10#$domain))

    if ! command -v ip >/dev/null 2>&1; then
        echo "rigsa_field_dds: 'ip' (iproute2) is required to select the local address" >&2
        return 1
    fi

    # Local source address and interface the kernel would use to reach the peer.
    local route local_ip="" dev="" tok prev=""
    if ! route=$(ip -4 route get "$peer" 2>/dev/null | head -n 1) || [ -z "$route" ]; then
        echo "rigsa_field_dds: no IPv4 route to $peer" >&2
        return 1
    fi
    for tok in $route; do
        [ "$prev" = src ] && local_ip=$tok
        [ "$prev" = dev ] && dev=$tok
        prev=$tok
    done
    if ! [[ "$local_ip" =~ ^${o_re}\.${o_re}\.${o_re}\.${o_re}$ ]]; then
        echo "rigsa_field_dds: could not determine local source IPv4 from: $route" >&2
        return 1
    fi
    case "$local_ip" in
        127.*|0.*)
            echo "rigsa_field_dds: route to $peer is local (src $local_ip, dev $dev); use the other host's real LAN/Tailscale IPv4" >&2
            return 1
            ;;
    esac
    if [ "$local_ip" = "$peer" ]; then
        echo "rigsa_field_dds: PEER_IPV4 is this host's own address" >&2
        return 1
    fi

    local dir="${XDG_RUNTIME_DIR:-/tmp}"
    if [ ! -d "$dir" ] || [ ! -w "$dir" ]; then
        dir=/tmp
    fi
    local profile="$dir/rigsa_field_dds_$(id -u)_${domain}.xml"
    local old_umask
    old_umask=$(umask)
    umask 077
    if ! cat > "$profile" <<EOF
<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>rigsa_field_udp</transport_id>
      <type>UDPv4</type>
      <interfaceWhiteList>
        <address>127.0.0.1</address>
        <address>${local_ip}</address>
      </interfaceWhiteList>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="rigsa_field" is_default_profile="true">
    <rtps>
      <userTransports>
        <transport_id>rigsa_field_udp</transport_id>
      </userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
      <builtin>
        <initialPeersList>
          <locator><udpv4><address>${peer}</address></udpv4></locator>
          <locator><udpv4><address>127.0.0.1</address></udpv4></locator>
        </initialPeersList>
        <metatrafficUnicastLocatorList>
          <locator><udpv4><address>${local_ip}</address></udpv4></locator>
          <locator><udpv4><address>127.0.0.1</address></udpv4></locator>
        </metatrafficUnicastLocatorList>
      </builtin>
      <defaultUnicastLocatorList>
        <locator><udpv4><address>${local_ip}</address></udpv4></locator>
        <locator><udpv4><address>127.0.0.1</address></udpv4></locator>
      </defaultUnicastLocatorList>
    </rtps>
  </participant>
</profiles>
EOF
    then
        umask "$old_umask"
        echo "rigsa_field_dds: cannot write $profile" >&2
        return 1
    fi
    umask "$old_umask"

    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export ROS_LOCALHOST_ONLY=0
    export ROS_DOMAIN_ID="$domain"
    export FASTRTPS_DEFAULT_PROFILES_FILE="$profile"
    export FASTDDS_DEFAULT_PROFILES_FILE="$profile"
    unset ROS_DISCOVERY_SERVER ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS
    unset RMW_FASTRTPS_USE_QOS_FROM_XML

    echo "rigsa_field_dds: domain=$domain local=$local_ip ($dev) peer=$peer profile=$profile"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "rigsa_field_dds: source this file: source scripts/rigsa_field_dds.sh PEER_IPV4 [DOMAIN]" >&2
    exit 2
fi
_rigsa_field_dds "$@"
_rigsa_field_dds_rc=$?
unset -f _rigsa_field_dds
return "$_rigsa_field_dds_rc" 2>/dev/null
