"""Flow-feature ontology: describes every feature of every site by WHAT it measures,
so that a model can relate features across sites whose schemas differ.

Each feature gets a set of tags from a fixed vocabulary (direction, quantity,
statistic, time window, protocol layer, protocol). Tags were assigned by the
authors from the public documentation of each dataset (CICIoT2023 paper,
Edge-IIoTset paper / Wireshark field reference, NetFlow-v3 field list,
N-BaIoT/Kitsune feature description, Zeek conn.log reference).
"""
import re
import numpy as np

VOCAB = {
    'dir': ['fwd', 'bwd', 'bidir', 'host', 'channel', 'socket'],
    'qty': ['bytes', 'packets', 'duration', 'rate', 'iat', 'jitter', 'ttl', 'window', 'tcpflag', 'syn', 'ack',
            'fin', 'rst', 'psh', 'ece', 'cwr', 'urg', 'header_len', 'pkt_len', 'payload_len', 'protocol', 'retrans',
            'checksum', 'seqnum', 'conn_state', 'missed', 'size_hist', 'app_field', 'anomaly', 'stream_id',
            'throughput'],
    'stat': ['value', 'total', 'mean', 'std', 'var', 'min', 'max', 'magnitude', 'radius', 'covariance',
             'correlation', 'count', 'indicator', 'code', 'weight'],
    'win': ['packet', 'flow', 'w100ms', 'w500ms', 'w1500ms', 'w10s', 'w60s', 'pktwindow'],
    'layer': ['L2', 'L3', 'L4', 'L7'],
    'proto': ['tcp', 'udp', 'icmp', 'arp', 'ip', 'http', 'ssl', 'dns', 'mqtt', 'ssh', 'telnet', 'smtp', 'irc',
              'dhcp', 'igmp', 'ftp', 'llc'],
}
TAGS = [f'{g}:{t}' for g, ts in VOCAB.items() for t in ts]
TAG_INDEX = {t: i for i, t in enumerate(TAGS)}
N_HASH = 64


def _hash_ngrams(name, n_dim=N_HASH):
    """Character 3-gram hashing of the normalised feature name (deterministic)."""
    s = '#' + re.sub(r'[^a-z0-9]+', ' ', name.lower()).strip() + '#'
    v = np.zeros(n_dim, np.float32)
    for i in range(len(s) - 2):
        g = s[i:i + 3]
        h = 0
        for ch in g:
            h = (h * 131 + ord(ch)) % 1000003
        v[h % n_dim] += 1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def descriptor(name, tags):
    """Return (multi-hot ontology vector, hashed-name vector)."""
    m = np.zeros(len(TAGS), np.float32)
    for t in tags:
        if t not in TAG_INDEX:
            raise KeyError(f'unknown tag {t} for feature {name}')
        m[TAG_INDEX[t]] = 1.0
    return m, _hash_ngrams(name)


# ----------------------------------------------------------------- CICIoT2023
# Features are computed over a window of packets of a flow (both directions).
_CIC = {
    'Header_Length': ['qty:header_len', 'stat:value', 'dir:bidir', 'win:pktwindow', 'layer:L4'],
    'Protocol Type': ['qty:protocol', 'stat:code', 'layer:L3', 'win:packet'],
    'Time_To_Live': ['qty:ttl', 'stat:value', 'layer:L3', 'proto:ip', 'win:packet'],
    'Rate': ['qty:rate', 'qty:packets', 'stat:mean', 'dir:bidir', 'win:pktwindow'],
    'ack_count': ['qty:ack', 'qty:tcpflag', 'stat:count', 'proto:tcp', 'layer:L4', 'win:pktwindow'],
    'syn_count': ['qty:syn', 'qty:tcpflag', 'stat:count', 'proto:tcp', 'layer:L4', 'win:pktwindow'],
    'fin_count': ['qty:fin', 'qty:tcpflag', 'stat:count', 'proto:tcp', 'layer:L4', 'win:pktwindow'],
    'rst_count': ['qty:rst', 'qty:tcpflag', 'stat:count', 'proto:tcp', 'layer:L4', 'win:pktwindow'],
    'Tot sum': ['qty:pkt_len', 'stat:total', 'dir:bidir', 'win:pktwindow'],
    'Min': ['qty:pkt_len', 'stat:min', 'dir:bidir', 'win:pktwindow'],
    'Max': ['qty:pkt_len', 'stat:max', 'dir:bidir', 'win:pktwindow'],
    'AVG': ['qty:pkt_len', 'stat:mean', 'dir:bidir', 'win:pktwindow'],
    'Std': ['qty:pkt_len', 'stat:std', 'dir:bidir', 'win:pktwindow'],
    'IAT': ['qty:iat', 'stat:mean', 'dir:bidir', 'win:pktwindow'],
    'Number': ['qty:packets', 'stat:count', 'dir:bidir', 'win:pktwindow'],
    'Variance': ['qty:pkt_len', 'stat:var', 'dir:bidir', 'win:pktwindow'],
}
for f in ['fin', 'syn', 'rst', 'psh', 'ack', 'ece', 'cwr']:
    _CIC[f'{f}_flag_number'] = [f'qty:{f}', 'qty:tcpflag', 'stat:indicator', 'proto:tcp', 'layer:L4', 'win:packet']
for p, lay in [('HTTP', 'L7'), ('HTTPS', 'L7'), ('DNS', 'L7'), ('Telnet', 'L7'), ('SMTP', 'L7'), ('SSH', 'L7'),
               ('IRC', 'L7'), ('TCP', 'L4'), ('UDP', 'L4'), ('DHCP', 'L7'), ('ARP', 'L2'), ('ICMP', 'L3'),
               ('IGMP', 'L3'), ('IPv', 'L3'), ('LLC', 'L2')]:
    pr = {'HTTPS': 'ssl', 'IPv': 'ip'}.get(p, p.lower())
    _CIC[p] = ['qty:protocol', 'stat:indicator', f'layer:{lay}', f'proto:{pr}', 'win:packet']


def tags_ciciot(name):
    return _CIC[name]


# ----------------------------------------------------------------- Edge-IIoTset
# Packet-level Wireshark fields.
_EDGE = {
    'arp.opcode': ['qty:app_field', 'stat:code', 'proto:arp', 'layer:L2', 'win:packet'],
    'arp.hw.size': ['qty:header_len', 'stat:value', 'proto:arp', 'layer:L2', 'win:packet'],
    'icmp.checksum': ['qty:checksum', 'stat:value', 'proto:icmp', 'layer:L3', 'win:packet'],
    'icmp.seq_le': ['qty:seqnum', 'stat:value', 'proto:icmp', 'layer:L3', 'win:packet'],
    'http.content_length': ['qty:payload_len', 'stat:value', 'proto:http', 'layer:L7', 'win:packet'],
    'http.request.method': ['qty:app_field', 'stat:code', 'proto:http', 'layer:L7', 'win:packet'],
    'http.referer': ['qty:app_field', 'stat:code', 'proto:http', 'layer:L7', 'win:packet'],
    'http.request.version': ['qty:app_field', 'stat:code', 'proto:http', 'layer:L7', 'win:packet'],
    'http.response': ['qty:app_field', 'stat:indicator', 'proto:http', 'layer:L7', 'win:packet'],
    'tcp.ack': ['qty:seqnum', 'stat:value', 'proto:tcp', 'layer:L4', 'win:packet'],
    'tcp.ack_raw': ['qty:seqnum', 'stat:value', 'proto:tcp', 'layer:L4', 'win:packet'],
    'tcp.checksum': ['qty:checksum', 'stat:value', 'proto:tcp', 'layer:L4', 'win:packet'],
    'tcp.connection.fin': ['qty:fin', 'qty:tcpflag', 'stat:indicator', 'proto:tcp', 'layer:L4', 'win:packet'],
    'tcp.connection.rst': ['qty:rst', 'qty:tcpflag', 'stat:indicator', 'proto:tcp', 'layer:L4', 'win:packet'],
    'tcp.connection.syn': ['qty:syn', 'qty:tcpflag', 'stat:indicator', 'proto:tcp', 'layer:L4', 'win:packet'],
    'tcp.connection.synack': ['qty:syn', 'qty:ack', 'qty:tcpflag', 'stat:indicator', 'proto:tcp', 'layer:L4',
                              'win:packet'],
    'tcp.flags': ['qty:tcpflag', 'stat:code', 'proto:tcp', 'layer:L4', 'win:packet'],
    'tcp.flags.ack': ['qty:ack', 'qty:tcpflag', 'stat:indicator', 'proto:tcp', 'layer:L4', 'win:packet'],
    'tcp.len': ['qty:payload_len', 'stat:value', 'proto:tcp', 'layer:L4', 'win:packet'],
    'tcp.seq': ['qty:seqnum', 'stat:value', 'proto:tcp', 'layer:L4', 'win:packet'],
    'udp.stream': ['qty:stream_id', 'stat:code', 'proto:udp', 'layer:L4', 'win:packet'],
    'udp.time_delta': ['qty:iat', 'stat:value', 'proto:udp', 'layer:L4', 'win:packet'],
    'dns.qry.name': ['qty:app_field', 'stat:code', 'proto:dns', 'layer:L7', 'win:packet'],
    'dns.qry.name.len': ['qty:app_field', 'qty:payload_len', 'stat:value', 'proto:dns', 'layer:L7', 'win:packet'],
    'dns.qry.qu': ['qty:app_field', 'stat:indicator', 'proto:dns', 'layer:L7', 'win:packet'],
    'dns.retransmission': ['qty:retrans', 'stat:indicator', 'proto:dns', 'layer:L7', 'win:packet'],
    'dns.retransmit_request': ['qty:retrans', 'stat:indicator', 'proto:dns', 'layer:L7', 'win:packet'],
    'mqtt.conack.flags': ['qty:app_field', 'stat:code', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.conflag.cleansess': ['qty:app_field', 'stat:indicator', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.conflags': ['qty:app_field', 'stat:code', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.hdrflags': ['qty:app_field', 'stat:code', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.len': ['qty:payload_len', 'stat:value', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.msgtype': ['qty:app_field', 'stat:code', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.proto_len': ['qty:header_len', 'stat:value', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.protoname': ['qty:app_field', 'stat:code', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.topic': ['qty:app_field', 'stat:code', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.topic_len': ['qty:app_field', 'qty:payload_len', 'stat:value', 'proto:mqtt', 'layer:L7', 'win:packet'],
    'mqtt.ver': ['qty:app_field', 'stat:code', 'proto:mqtt', 'layer:L7', 'win:packet'],
}


def tags_edge(name):
    return _EDGE[name]


# ----------------------------------------------------------------- NetFlow v3 (UNSW-NB15, BoT-IoT)
# IN = client->server (src->dst), OUT = server->client.
_NF = {
    'PROTOCOL': ['qty:protocol', 'stat:code', 'layer:L3', 'win:flow'],
    'L7_PROTO': ['qty:protocol', 'stat:code', 'layer:L7', 'win:flow'],
    'IN_BYTES': ['qty:bytes', 'stat:total', 'dir:fwd', 'win:flow'],
    'IN_PKTS': ['qty:packets', 'stat:count', 'dir:fwd', 'win:flow'],
    'OUT_BYTES': ['qty:bytes', 'stat:total', 'dir:bwd', 'win:flow'],
    'OUT_PKTS': ['qty:packets', 'stat:count', 'dir:bwd', 'win:flow'],
    'TCP_FLAGS': ['qty:tcpflag', 'stat:code', 'dir:bidir', 'proto:tcp', 'layer:L4', 'win:flow'],
    'CLIENT_TCP_FLAGS': ['qty:tcpflag', 'stat:code', 'dir:fwd', 'proto:tcp', 'layer:L4', 'win:flow'],
    'SERVER_TCP_FLAGS': ['qty:tcpflag', 'stat:code', 'dir:bwd', 'proto:tcp', 'layer:L4', 'win:flow'],
    'FLOW_DURATION_MILLISECONDS': ['qty:duration', 'stat:value', 'dir:bidir', 'win:flow'],
    'DURATION_IN': ['qty:duration', 'stat:value', 'dir:fwd', 'win:flow'],
    'DURATION_OUT': ['qty:duration', 'stat:value', 'dir:bwd', 'win:flow'],
    'MIN_TTL': ['qty:ttl', 'stat:min', 'proto:ip', 'layer:L3', 'win:flow'],
    'MAX_TTL': ['qty:ttl', 'stat:max', 'proto:ip', 'layer:L3', 'win:flow'],
    'LONGEST_FLOW_PKT': ['qty:pkt_len', 'stat:max', 'dir:bidir', 'win:flow'],
    'SHORTEST_FLOW_PKT': ['qty:pkt_len', 'stat:min', 'dir:bidir', 'win:flow'],
    'MIN_IP_PKT_LEN': ['qty:pkt_len', 'stat:min', 'proto:ip', 'layer:L3', 'win:flow'],
    'MAX_IP_PKT_LEN': ['qty:pkt_len', 'stat:max', 'proto:ip', 'layer:L3', 'win:flow'],
    'SRC_TO_DST_SECOND_BYTES': ['qty:bytes', 'qty:rate', 'stat:mean', 'dir:fwd', 'win:flow'],
    'DST_TO_SRC_SECOND_BYTES': ['qty:bytes', 'qty:rate', 'stat:mean', 'dir:bwd', 'win:flow'],
    'RETRANSMITTED_IN_BYTES': ['qty:retrans', 'qty:bytes', 'stat:total', 'dir:fwd', 'proto:tcp', 'win:flow'],
    'RETRANSMITTED_IN_PKTS': ['qty:retrans', 'qty:packets', 'stat:count', 'dir:fwd', 'proto:tcp', 'win:flow'],
    'RETRANSMITTED_OUT_BYTES': ['qty:retrans', 'qty:bytes', 'stat:total', 'dir:bwd', 'proto:tcp', 'win:flow'],
    'RETRANSMITTED_OUT_PKTS': ['qty:retrans', 'qty:packets', 'stat:count', 'dir:bwd', 'proto:tcp', 'win:flow'],
    'SRC_TO_DST_AVG_THROUGHPUT': ['qty:throughput', 'qty:rate', 'stat:mean', 'dir:fwd', 'win:flow'],
    'DST_TO_SRC_AVG_THROUGHPUT': ['qty:throughput', 'qty:rate', 'stat:mean', 'dir:bwd', 'win:flow'],
    'TCP_WIN_MAX_IN': ['qty:window', 'stat:max', 'dir:fwd', 'proto:tcp', 'layer:L4', 'win:flow'],
    'TCP_WIN_MAX_OUT': ['qty:window', 'stat:max', 'dir:bwd', 'proto:tcp', 'layer:L4', 'win:flow'],
    'ICMP_TYPE': ['qty:app_field', 'stat:code', 'proto:icmp', 'layer:L3', 'win:flow'],
    'ICMP_IPV4_TYPE': ['qty:app_field', 'stat:code', 'proto:icmp', 'layer:L3', 'win:flow'],
    'DNS_QUERY_TYPE': ['qty:app_field', 'stat:code', 'proto:dns', 'layer:L7', 'win:flow'],
    'DNS_TTL_ANSWER': ['qty:app_field', 'qty:ttl', 'stat:value', 'proto:dns', 'layer:L7', 'win:flow'],
    'FTP_COMMAND_RET_CODE': ['qty:app_field', 'stat:code', 'proto:ftp', 'layer:L7', 'win:flow'],
}
for lo, hi in [('UP', '128'), ('128', '256'), ('256', '512'), ('512', '1024'), ('1024', '1514')]:
    nm = f'NUM_PKTS_UP_TO_128_BYTES' if lo == 'UP' else f'NUM_PKTS_{lo}_TO_{hi}_BYTES'
    _NF[nm] = ['qty:size_hist', 'qty:packets', 'stat:count', 'dir:bidir', 'win:flow']
for d, dt in [('SRC_TO_DST', 'dir:fwd'), ('DST_TO_SRC', 'dir:bwd')]:
    for s, st in [('MIN', 'stat:min'), ('MAX', 'stat:max'), ('AVG', 'stat:mean'), ('STDDEV', 'stat:std')]:
        _NF[f'{d}_IAT_{s}'] = ['qty:iat', st, dt, 'win:flow']


def tags_netflow(name):
    return _NF[name]


# ----------------------------------------------------------------- N-BaIoT (Kitsune features)
# Damped windows: lambda 5,3,1,0.1,0.01 ~ 100 ms, 500 ms, 1.5 s, 10 s, 1 min.
_WIN = {'L5': 'win:w100ms', 'L3': 'win:w500ms', 'L1': 'win:w1500ms', 'L0.1': 'win:w10s', 'L0.01': 'win:w60s'}
_STAT = {'weight': 'stat:weight', 'mean': 'stat:mean', 'variance': 'stat:var', 'std': 'stat:std',
         'magnitude': 'stat:magnitude', 'radius': 'stat:radius', 'covariance': 'stat:covariance',
         'pcc': 'stat:correlation'}


def tags_nbaiot(name):
    m = re.match(r'(MI_dir|H|HH_jit|HH|HpHp)_(L[0-9.]+)_(\w+)$', name)
    pre, lam, st = m.groups()
    t = [_WIN[lam], _STAT[st]]
    if pre == 'MI_dir':
        t += ['dir:host', 'qty:pkt_len', 'layer:L2']
    elif pre == 'H':
        t += ['dir:host', 'qty:pkt_len', 'layer:L3']
    elif pre == 'HH':
        t += ['dir:channel', 'qty:pkt_len', 'layer:L3']
    elif pre == 'HH_jit':
        t += ['dir:channel', 'qty:jitter', 'qty:iat', 'layer:L3']
    elif pre == 'HpHp':
        t += ['dir:socket', 'qty:pkt_len', 'layer:L4']
    if st == 'weight':
        t += ['qty:packets']
    return t


# ----------------------------------------------------------------- IoT-23 (Zeek conn.log)
_Z = {
    'duration': ['qty:duration', 'stat:value', 'dir:bidir', 'win:flow'],
    'orig_bytes': ['qty:payload_len', 'qty:bytes', 'stat:total', 'dir:fwd', 'win:flow'],
    'resp_bytes': ['qty:payload_len', 'qty:bytes', 'stat:total', 'dir:bwd', 'win:flow'],
    'missed_bytes': ['qty:missed', 'qty:bytes', 'stat:total', 'dir:bidir', 'win:flow'],
    'orig_pkts': ['qty:packets', 'stat:count', 'dir:fwd', 'win:flow'],
    'orig_ip_bytes': ['qty:bytes', 'stat:total', 'dir:fwd', 'proto:ip', 'layer:L3', 'win:flow'],
    'resp_pkts': ['qty:packets', 'stat:count', 'dir:bwd', 'win:flow'],
    'resp_ip_bytes': ['qty:bytes', 'stat:total', 'dir:bwd', 'proto:ip', 'layer:L3', 'win:flow'],
}
_HIST = {'SYN': ['qty:syn'], 'SYNACK': ['qty:syn', 'qty:ack'], 'ACK': ['qty:ack'], 'DATA': ['qty:payload_len'],
         'FIN': ['qty:fin'], 'RST': ['qty:rst'], 'BADCHECKSUM': ['qty:checksum', 'qty:anomaly'],
         'GAP': ['qty:missed', 'qty:anomaly'], 'INCONSISTENT': ['qty:anomaly'], 'RETRANS': ['qty:retrans'],
         'ZEROWIN': ['qty:window', 'qty:anomaly'], 'MULTIFLAG': ['qty:anomaly']}


def tags_iot23(name):
    if name in _Z:
        return _Z[name]
    if name.startswith('proto_'):
        p = name[6:]
        return ['qty:protocol', 'stat:indicator', f'proto:{p}', 'layer:' + ('L3' if p == 'icmp' else 'L4'),
                'win:flow']
    if name.startswith('service_'):
        s = name[8:]
        t = ['qty:protocol', 'stat:indicator', 'layer:L7', 'win:flow']
        if s != 'none':
            t.append(f'proto:{s}')
        return t
    if name.startswith('conn_state_'):
        return ['qty:conn_state', 'stat:indicator', 'proto:tcp', 'layer:L4', 'win:flow']
    if name == 'history_FLIPPED':
        return ['qty:anomaly', 'stat:indicator', 'dir:bidir', 'win:flow']
    m = re.match(r'history_(orig|resp)_(\w+)$', name)
    side, fl = m.groups()
    t = ['stat:indicator', 'dir:' + ('fwd' if side == 'orig' else 'bwd'), 'layer:L4', 'win:flow'] + _HIST[fl]
    if fl in ('SYN', 'SYNACK', 'ACK', 'FIN', 'RST'):
        t += ['qty:tcpflag', 'proto:tcp']
    return t


TAGGERS = {'ciciot': tags_ciciot, 'edge': tags_edge, 'unsw': tags_netflow, 'botiot': tags_netflow,
           'nbaiot': tags_nbaiot, 'iot23': tags_iot23}
