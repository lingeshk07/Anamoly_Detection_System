# nids_detection.py (Scapy Example for Detecting DDoS)
from scapy.all import sniff
import logging

# Set up logging for alerts
logging.basicConfig(filename="nids_alerts.log", level=logging.INFO)

# Define a global counter for packet count
packet_count = 0
time_window = 10  # seconds
threshold = 1000  # Packets per time window to trigger DDoS detection

def detect_ddos(packet):
    global packet_count
    packet_count += 1

# Function to alert when DDoS attack is detected
def alert_ddos():
    alert_message = f"DDoS Alert! {packet_count} packets in {time_window} seconds."
    logging.info(alert_message)
    print(alert_message)

# Sniff packets and detect abnormal traffic patterns
def sniff_traffic():
    sniff(filter="tcp", prn=detect_ddos, store=False, timeout=time_window)
    
    # Check if DDoS threshold is exceeded
    if packet_count > threshold:
        alert_ddos()
    else:
        print(f"Normal traffic: {packet_count} packets in {time_window} seconds.")

# Run NIDS to detect DDoS in real-time
if __name__ == "__main__":
    sniff_traffic()
