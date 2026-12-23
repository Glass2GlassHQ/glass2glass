#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the pcapparse fixtures: tcpdump's captures of the RTP packets gst sends for
# h264_64x48_bframes.h264, on the loopback of a network namespace, which needs no root.
#
#   rtp_h264_ethernet_ns.pcap   Ethernet frames with nanosecond times (tcpdump -i lo)
#   rtp_h264_cooked2.pcap       Linux cooked v2 (tcpdump -i any)
#   rtp_h264.payloads           the payloads gst's pcapparse takes out of the first one
set -euo pipefail

if [ "${1-}" != in-namespace ]; then
    exec unshare --map-root-user --net "$0" in-namespace
fi
cd "$(dirname "$0")/../g2g-plugins/tests/fixtures"
ip link set lo up
capture() {
    local output=$1
    shift
    tcpdump -Z root -U "$@" -w - 'udp port 5004' >"$output" 2>/dev/null &
    sleep 1
    gst-launch-1.0 -q filesrc location=h264_64x48_bframes.h264 ! h264parse config-interval=-1 \
        ! rtph264pay ssrc=7 timestamp-offset=0 seqnum-offset=0 \
        ! udpsink host=127.0.0.1 port=5004 bind-port=5000 sync=false
    sleep 1
    kill %%
    wait || true
}
capture rtp_h264_ethernet_ns.pcap -i lo --time-stamp-precision=nano
capture rtp_h264_cooked2.pcap -i any
gst-launch-1.0 -q filesrc location=rtp_h264_ethernet_ns.pcap ! pcapparse \
    ! filesink location=rtp_h264.payloads
