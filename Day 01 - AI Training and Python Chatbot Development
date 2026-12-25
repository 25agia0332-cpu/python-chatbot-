import datetime

print("Chatbot: Hello! How can I help you?")

while True:
    try:
        user = input().lower().strip()
    except EOFError:
        break

    if not user:
        continue

    if user in ["hi", "hello", "hey"]:
        print("Chatbot: Hello! Nice to meet you!")

    elif "weather" in user:
        print("Chatbot: Please check your weather app for today's weather.")

    elif "time" in user:
        current_time = datetime.datetime.now().strftime("%I:%M %p")
        print("Chatbot: The current time is", current_time)

    elif user in ["bye", "goodbye"]:
        print("Chatbot: Goodbye! Have a nice day!")
        break

    else:
        print("Chatbot: Sorry, I didn't understand that.")
