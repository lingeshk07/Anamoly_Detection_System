from flask import Flask, request
from twilio.rest import Client  # Twilio client to send messages

app = Flask(__name__)

# Twilio account credentials (get these from your Twilio account)
#AUTH_TOKEN = "14bd02dc8337ac92d3ae5794906e1e1b"
#TWILIO_PHONE_NUMBER = "+17078010179"
#TARGET_PHONE_NUMBER = "+919363566719"  # The phone number to send the message to

client = Client(ACCOUNT_SID, AUTH_TOKEN)

@app.route('/sendmessage', methods=['POST'])
def send_message():
    # Receive the prediction from app3.py
    data = request.get_json()
    prediction = data.get('prediction')

    # Check if the prediction is not "normal"
    if prediction != "normal":
        # Send an SMS alert
        message = client.messages.create(
            body="Anomaly detected: " + prediction,
            from_=TWILIO_PHONE_NUMBER,
            to=TARGET_PHONE_NUMBER
        )
        return f"Message sent: {message.sid}", 200
    else:
        return "No anomaly detected. No message sent.", 200

if __name__ == '__main__':
    app.run(port=5001, debug=True)
