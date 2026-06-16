"""
chatbot.py
-----------
FAQ Chatbot core logic.

Pipeline:
1. Load FAQ dataset (question/answer pairs) from faqs.json
2. Preprocess text using NLTK (lowercase, tokenize, remove stopwords, lemmatize)
3. Vectorize all FAQ questions using TF-IDF
4. For a new user query:
     - Preprocess it the same way
     - Vectorize it using the same TF-IDF model
     - Compute cosine similarity against all FAQ questions
     - Return the answer for the FAQ with the highest similarity score
       (if above a minimum confidence threshold)
"""

import json
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FAQChatbot:
    def __init__(self, faq_path="faqs.json", similarity_threshold=0.25):
        """
        Initialize the chatbot:
        - Load FAQs from JSON
        - Preprocess all FAQ questions
        - Fit a TF-IDF vectorizer on the preprocessed questions
        """
        self.similarity_threshold = similarity_threshold
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

        # Load FAQ data
        with open(faq_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)

        self.questions = [item["question"] for item in self.faqs]
        self.answers = [item["answer"] for item in self.faqs]

        # Preprocess every FAQ question once at startup
        self.processed_questions = [self.preprocess(q) for q in self.questions]

        # Build TF-IDF vectorizer & matrix from FAQ questions
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.processed_questions)

    # Maps common informal/synonym words to terms used in the FAQ dataset.
    # This improves matching for queries phrased differently than the FAQs.
    SYNONYM_MAP = {
        "pay": "paid",
        "money": "paid",
        "salary": "paid",
        "stipend": "paid",
        "1": "one",
        "code": "source code github",
        "put": "upload",
    }

    def preprocess(self, text):
        """
        Clean and normalize text:
        1. Lowercase
        2. Remove punctuation
        3. Tokenize
        4. Apply synonym normalization
        5. Remove stopwords
        6. Lemmatize each token
        Returns a single cleaned string ready for vectorization.
        """
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))

        tokens = word_tokenize(text)

        # Expand synonyms (some map to multi-word phrases)
        expanded_tokens = []
        for token in tokens:
            replacement = self.SYNONYM_MAP.get(token, token)
            expanded_tokens.extend(replacement.split())

        cleaned_tokens = [
            self.lemmatizer.lemmatize(token)
            for token in expanded_tokens
            if token not in self.stop_words and token.strip() != ""
        ]

        return " ".join(cleaned_tokens)

    def get_response(self, user_query):
        """
        Given a raw user query string, return:
        - The best matching answer (if similarity is above threshold)
        - A fallback message otherwise

        Also returns the matched question and similarity score
        for transparency / debugging in the UI.
        """
        if not user_query or not user_query.strip():
            return {
                "answer": "Please type a question so I can help you.",
                "matched_question": None,
                "score": 0.0
            }

        processed_query = self.preprocess(user_query)

        # If preprocessing removes everything (e.g., only stopwords/punctuation)
        if not processed_query.strip():
            return {
                "answer": "I couldn't understand that. Could you rephrase your question?",
                "matched_question": None,
                "score": 0.0
            }

        # Vectorize the user query using the SAME fitted vectorizer
        query_vector = self.vectorizer.transform([processed_query])

        # Compute cosine similarity between query and all FAQ questions
        similarities = cosine_similarity(query_vector, self.tfidf_matrix)[0]

        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        if best_score >= self.similarity_threshold:
            return {
                "answer": self.answers[best_idx],
                "matched_question": self.questions[best_idx],
                "score": round(float(best_score), 3)
            }
        else:
            return {
                "answer": (
                    "Sorry, I don't have an answer for that. "
                    "Try asking about the internship, tasks, submission, "
                    "certificates, or contact details."
                ),
                "matched_question": None,
                "score": round(float(best_score), 3)
            }


# Quick CLI test when running this file directly
if __name__ == "__main__":
    bot = FAQChatbot(faq_path="faqs.json")
    print("FAQ Chatbot ready! Type 'exit' to quit.\n")

    while True:
        query = input("You: ")
        if query.lower() in ("exit", "quit"):
            break

        result = bot.get_response(query)
        print(f"Bot: {result['answer']}")
        if result["matched_question"]:
            print(f"   (matched FAQ: '{result['matched_question']}', score: {result['score']})")
        print()