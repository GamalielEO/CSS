
import os
import requests
from urllib.parse import quote
from dotenv import load_dotenv

# --- Robustly find and load the .env file ---
# The script assumes it is in the project root. We construct the path to .env.
script_dir = os.path.dirname(os.path.abspath(__file__))
dotenv_path = os.path.join(script_dir, '.env')

if not os.path.exists(dotenv_path):
    print(f"Error: The .env file was not found at {dotenv_path}")
    print("Please ensure the .env file exists in the project root directory.")
    exit()

load_dotenv(dotenv_path=dotenv_path)

def send_whatsapp_message(phone, key, message):
    """
    Sends a WhatsApp message using the CallMeBot API.
    """
    encoded_message = quote(message)
    url = f"https://api.callmebot.com/whatsapp.php?phone={phone}&text={encoded_message}&apikey={key}"
    
    print(f"Attempting to send message to {phone}...")

    try:
        response = requests.get(url)
        response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)
        
        if response.status_code == 200:
            print("\nMessage sent successfully!")
            print("Please check WhatsApp on the destination phone.")
        else:
            print(f"Failed to send. Status code: {response.status_code}")
            print(f"Response: {response.text}")

    except requests.exceptions.RequestException as e:
        print(f"\nAn error occurred: {e}")
        print("\nPlease check the following:")
        print("1. Your computer has an active internet connection.")
        print("2. The WHATSAPP_API_KEY and ADMIN_PHONE_NUMBER are correct in your .env file.")
        print("3. You have completed the setup steps on the CallMeBot website for the phone number.")


if __name__ == "__main__":
    # --- Load credentials from .env file ---
    api_key = os.getenv("WHATSAPP_API_KEY")
    phone_number = os.getenv("ADMIN_PHONE_NUMBER") 
    
    # --- The message you want to send ---
    text = "This is a test message from your Child Safety application."

    # --- Execute the function ---
    if not api_key or not phone_number:
        print("Error: WHATSAPP_API_KEY and/or ADMIN_PHONE_NUMBER not found in the .env file.")
        print(f"We checked for the file at: {dotenv_path}")
        print("Please verify the file content.")
    else:
        send_whatsapp_message(phone_number, api_key, text)
