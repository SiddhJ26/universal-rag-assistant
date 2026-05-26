from transformers import pipeline

# Load instruction-following model
chatbot = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)

print("Local AI Chatbot Started!")
print("Type 'exit' to quit.\n")

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    prompt = f"""
    User: {user_input}
    Assistant:
    """

    response = chatbot(
        prompt,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7
    )

    generated_text = response[0]["generated_text"]

    # Extract only assistant part
    answer = generated_text.split("Assistant:")[-1]

    print("\nAI:")
    print(answer.strip())
    print("\n" + "=" * 50)