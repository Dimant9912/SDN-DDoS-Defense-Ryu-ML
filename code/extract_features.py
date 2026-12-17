#Dimitrios Antoniou - Script for parsing pcap files and creating a custom SDN dataset 3.1
import pandas as pd
from scapy.all import PcapReader, IP, TCP, UDP

def parse_pcap(file_path, label, max_packets=50000):
    print(f"[*] Ανάγνωση αρχείου: {file_path} (Label: {label})...")
    data = []
    prev_time = None
    count = 0

    with PcapReader(file_path) as pcap_reader:
        for pkt in pcap_reader:
            if IP in pkt:
                curr_time = float(pkt.time)
                inter_arrival = (curr_time - prev_time) if prev_time is not None else 0.0
                prev_time = curr_time

                protocol = int(pkt[IP].proto)
                pkt_len = int(len(pkt))
                ip_ttl = int(pkt[IP].ttl)

                if TCP in pkt:
                    dst_port = int(pkt[TCP].dport)
                    tcp_flags = int(pkt[TCP].flags)
                    tcp_window = int(pkt[TCP].window)
                elif UDP in pkt:
                    dst_port = int(pkt[UDP].dport)
                    tcp_flags = 0
                    tcp_window = 0
                else:
                    dst_port = 0
                    tcp_flags = 0
                    tcp_window = 0

                data.append({
                    'protocol': protocol,
                    'pkt_len': pkt_len,
                    'ip_ttl': ip_ttl,
                    'dst_port': dst_port,
                    'tcp_flags': tcp_flags,
                    'tcp_window': tcp_window,
                    'inter_arrival_time': round(inter_arrival, 6),
                    'label': label
                })

                count += 1
                if count >= max_packets:
                    break

    print(f"[+] Ολοκληρώθηκε: Εξήχθησαν {len(data)} πακέτα από το {file_path}\n")
    return data

if __name__ == "__main__":
    # 0 = Φυσιολογική Κίνηση (Benign), 1 = Επίθεση DDoS
    benign_data = parse_pcap("benign_traffic.pcap", label=0, max_packets=50000)
    ddos_data = parse_pcap("ddos_attack.pcap", label=1, max_packets=50000)

    # Ενοποίηση σε ενιαίο DataFrame
    df = pd.DataFrame(benign_data + ddos_data)

    # Αποθήκευση σε CSV
    output_file = "custom_sdn_dataset.csv"
    df.to_csv(output_file, index=False)

    print("==========================================")
    print(f"Επιτυχής δημιουργία του: {output_file}")
    print(f"Συνολικές διαστάσεις (Γραμμές, Στήλες): {df.shape}")
    print("\nΚατανομή Κλάσεων (0 = Benign, 1 = DDoS):")
    print(df['label'].value_counts())
    print("\nΔείγμα πρώτων 5 εγγραφών:")
    print(df.head())
    print("==========================================")