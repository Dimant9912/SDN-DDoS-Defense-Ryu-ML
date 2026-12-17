#DIMITRIOS ANTONIOU - ryu connection with ML algorithm (Random Forest) for DDoS detection and mitigation WITH OpenFlow 1.3 FOR 2 TOPOLOGYS
import os
import time
import joblib
import numpy as np
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ether_types, ipv4, tcp, udp


class RyuMLDDoSDefender(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(RyuMLDDoSDefender, self).__init__(*args, **kwargs)
        self.mac_to_port = {}
        self.last_pkt_time = {}
        self.attack_counter = {}
        self.blocked_ips = set()

        
        # Αποτρέπει τον αποκλεισμό νόμιμων χρηστών από μεμονωμένα False Positives
        self.ATTACK_THRESHOLD = 10

        # Φόρτωση του Random Forest και του StandardScaler
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, "processed_data", "best_ddos_model.pkl")
        scaler_path = os.path.join(base_dir, "processed_data", "scaler.pkl")

        self.logger.info("[*] Φόρτωση μοντέλου Μηχανικής Μάθησης από: %s", model_path)
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.logger.info("[+] Ο ελεγκτής Ryu-ML είναι έτοιμος (OpenFlow 1.3 | Random Forest).")

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser

        
        # Προωθεί τα άγνωστα πακέτα στον ελεγκτή για ΕΛΕΓΧΟ Απο το μοντέλο ML
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)]
        self.add_flow(datapath, priority=0, match=match, actions=actions)
        self.logger.info("[+] Συνδέθηκε μεταγωγέας OpenFlow (DPID: %s) - Ενεργοποιήθηκε η επιθεώρηση ML.", datapath.id)

    def add_flow(self, datapath, priority, match, actions, idle_timeout=0, hard_timeout=0):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(
            datapath=datapath,
            priority=priority,
            idle_timeout=idle_timeout,
            hard_timeout=hard_timeout,
            match=match,
            instructions=inst
        )
        datapath.send_msg(mod)

    def install_drop_rule(self, datapath, src_ip):
        """Εγκαθιστά κανόνα υψηλής προτεραιότητας (DROP) στον μεταγωγέα για αποκλεισμό επίθεσης."""
        parser = datapath.ofproto_parser
        match = parser.OFPMatch(eth_type=ether_types.ETH_TYPE_IP, ipv4_src=src_ip) # Κενή λίστα ενεργειών (actions=[]) στο OpenFlow 1.3 θα σημαίνει ΠΑΝΤΑ  άμεση απόρριψη πακέτου 
        
        self.add_flow(
            datapath=datapath,
            priority=100,
            match=match,
            actions=[],
            idle_timeout=30,
            hard_timeout=60
        )
        self.blocked_ips.add(src_ip)
        self.logger.warning(
            "[ALERT - MITIGATION] Εντοπίστηκε επίθεση DDoS από %s! Εγκαταστάθηκε DROP (Priority=100).",
            src_ip
        )

    def extract_realtime_features(self, dpid, msg, ip_pkt, pkt):
        """Εξάγει τα 6 κοινά χαρακτηριστικά εισόδου σε πραγματικό χρόνο."""
        now = time.time()
        prev = self.last_pkt_time.get(dpid, None)
        inter_arrival = (now - prev) if prev is not None else 0.0
        self.last_pkt_time[dpid] = now

        protocol = int(ip_pkt.proto)
        pkt_len = int(len(msg.data))

        tcp_pkt = pkt.get_protocol(tcp.tcp)
        udp_pkt = pkt.get_protocol(udp.udp)

        if tcp_pkt is not None:
            dst_port = int(tcp_pkt.dst_port)
            syn_flag = 1 if (tcp_pkt.bits & tcp.TCP_SYN) else 0
            tcp_window = int(tcp_pkt.window_size)
        elif udp_pkt is not None:
            dst_port = int(udp_pkt.dst_port)
            syn_flag = 0
            tcp_window = 0
        else:
            dst_port = 0
            syn_flag = 0
            tcp_window = 0

        features = np.array(
            [[protocol, pkt_len, dst_port, syn_flag, tcp_window, round(inter_arrival, 6)]],
            dtype=float
        )
        return features

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev):
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match['in_port']
        dpid = datapath.id

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocols(ethernet.ethernet)[0]

        # Αγνόηση πακέτων  τοπολογίας 
        if eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return

        dst_mac = eth.dst
        src_mac = eth.src
        self.mac_to_port.setdefault(dpid, {})
        self.mac_to_port[dpid][src_mac] = in_port

        # Έλεγχος IPv4 πακέτων μεσωω Random Forest
        ip_pkt = pkt.get_protocol(ipv4.ipv4)
        if ip_pkt is not None:
            src_ip = ip_pkt.src

            if src_ip in self.blocked_ips:
                return

            features = self.extract_realtime_features(dpid, msg, ip_pkt, pkt)
            features_scaled = self.scaler.transform(features)
            prediction = int(self.model.predict(features_scaled)[0])

            if prediction == 1:
                self.attack_counter[src_ip] = self.attack_counter.get(src_ip, 0) + 1
                if self.attack_counter[src_ip] >= self.ATTACK_THRESHOLD:
                    self.install_drop_rule(datapath, src_ip)
                return
            else:
                self.attack_counter[src_ip] = 0

        
        if dst_mac in self.mac_to_port[dpid]:
            out_port = self.mac_to_port[dpid][dst_mac]
        else:
            out_port = ofproto.OFPP_FLOOD

        actions = [parser.OFPActionOutput(out_port)]

        # επιβεβαιωμένη φυσιολογική κίνηση
        if out_port != ofproto.OFP_FLOOD and ip_pkt is not None:
            match = parser.OFPMatch(
                in_port=in_port,
                eth_type=ether_types.ETH_TYPE_IP,
                ipv4_src=ip_pkt.src,
                ipv4_dst=ip_pkt.dst
            )
            self.add_flow(datapath, priority=1, match=match, actions=actions, idle_timeout=15)
            self.logger.info(
                "[ML-CHECK] Διακόπτης %s | Ροή %s -> %s | Πρόβλεψη RF: BENIGN (0)",
                dpid, ip_pkt.src, ip_pkt.dst
            )

        data = None
        if msg.buffer_id == ofproto.OFP_NO_BUFFER:
            data = msg.data

        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=data
        )
        datapath.send_msg(out)