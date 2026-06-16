"""
app.py
-------
Flask web server for the FAQ Chatbot.

Routes:
  GET  /          -> Serves the chat UI (templates/index.html)
  POST /chat      -> Accepts {"message": "..."} JSON, returns chatbot response JSON
"""

from flask import Flask, render_template, request, jsonify
from chatbot import FAQChatbot

app = Flask(__name__)

# Initialize chatbot once at startup (loads FAQs + builds TF-IDF model)
bot = FAQChatbot(faq_path="faqs.json", similarity_threshold=0.25)


@app.route("/")
def index():
    """Serve the chat interface."""
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """
    Accept a user message and return the chatbot's response.

    Expected JSON body: { "message": "user's question here" }
    Returns JSON: {
        "answer": "...",
        "matched_question": "..." | null,
        "score": float
    }
    """
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "")

    response = bot.get_response(user_message)
    return jsonify(response)


@app.route("/faqs", methods=["GET"])
def get_faqs():
    """Return the full FAQ list, used to populate suggested-question chips in the UI."""
    return jsonify(bot.faqs)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)