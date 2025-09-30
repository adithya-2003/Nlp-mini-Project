from flask import Flask, render_template, request, jsonify, send_from_directory
import string
import stanza
from indicnlp.tokenize import indic_tokenize
import nltk
from nltk.corpus import stopwords
import os
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change in production

# Upload folder
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Download NLTK stopwords
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Initialize Stanza pipelines
try:
    nlp_hi = stanza.Pipeline(lang='hi', processors='tokenize,pos,lemma', use_gpu=False)
    nlp_en = stanza.Pipeline(lang='en', processors='tokenize,pos,lemma', use_gpu=False)
except:
    stanza.download('hi')
    stanza.download('en')
    nlp_hi = stanza.Pipeline(lang='hi', processors='tokenize,pos,lemma', use_gpu=False)
    nlp_en = stanza.Pipeline(lang='en', processors='tokenize,pos,lemma', use_gpu=False)

# Hindi stopwords
stopwords_hindi = set([
    'मैं', 'आप', 'यह', 'वह', 'इस', 'क्या', 'है', 'कोई', 'की', 'नहीं', 'में',
    'हो', 'तुम', 'के', 'से', 'का', 'अधिक', 'लेकिन', 'आपको', 'इसके', 'अपने',
    'एक', 'वो', 'तथा', 'किया', 'कहीं', 'जैसे', 'अब', 'दूसरे', 'आदि',
    'यदि', 'होते', 'हुई', 'हुए', 'तक', 'इसलिए', 'जो', 'तुम्हारे', 'इन', 'उन',
    'कर', 'केवल', 'साथ', 'पर', 'यहाँ', 'उन्हें', 'भी', 'और', 'क्योंकि',
    'सभी', 'इसी', 'परंतु', 'प्रति', 'न', 'अच्छा', 'या',
    'हम', 'उस', 'इनका', 'जिन', 'बात', 'मगर', 'दो', 'कभी',
    'तुमसे', 'हमारा', 'अंदर', 'जब', 'उसे', 'हालाँकि', 'मेरे',
    'तभी', 'उसका', 'हमारे', 'करें', 'उसने', 'क्यों',
    'हमें', 'इन्हें', 'कुछ', 'इनके', 'अगले', 'हर', 'होगा', 'बड़ा',
    'प्रस्ताव', 'उनका', 'इसीलिए', 'इसका', 'उनकी',
    'एकतरफा', 'जाना', 'वहाँ', 'सम्भव'
])
stopwords_english = set(stopwords.words('english'))
punctuation = set(string.punctuation + "।")

# ---------------- CHATBOT CLASS ----------------
class RetailChatbot:
    def __init__(self):
        self.conversation_history = []

    def preprocess_text(self, text, lang='en'):
        try:
            if lang == 'hi':
                tokens = list(indic_tokenize.trivial_tokenize(text, lang='hi'))
                filtered_tokens = [w for w in tokens if w not in stopwords_hindi and w not in punctuation]
                doc = nlp_hi(" ".join(filtered_tokens))
            else:
                tokens = text.split()
                filtered_tokens = [w for w in tokens if w.lower() not in stopwords_english and w not in punctuation]
                doc = nlp_en(" ".join(filtered_tokens))
            lemmatized = [word.lemma for sent in doc.sentences for word in sent.words]
            return " ".join(lemmatized)
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return text

    def classify_query(self, processed_text):
        processed_text = processed_text.lower()
        if any(word in processed_text for word in ["return", "refund", "replace", "वापसी", "रिफंड", "बदलना"]):
            return "Return/Refund"
        elif any(word in processed_text for word in ["order", "track", "status", "आर्डर", "ट्रैक", "स्थिति"]):
            return "Order Status"
        elif any(word in processed_text for word in ["payment", "bill", "invoice", "भुगतान", "बिल", "रसीद"]):
            return "Payment Issue"
        elif any(word in processed_text for word in ["product", "item", "quality", "उत्पाद", "गुणवत्ता", "सामान"]):
            return "Product Issue"
        elif any(phrase in processed_text for phrase in [
            "customer care", "help line", "support number", "contact number", "कस्टमर केयर",
            "सहायता", "संपर्क नंबर", "help", "support", "assist", "सहायता केंद्र", "हेल्पलाइन"
        ]):
            return "Customer Care"
        else:
            return "General Query"

    def generate_response(self, category, user_message):
        responses = {
            "Return/Refund": {
                "message": "I understand you want to return or refund your order. Can you share your order ID?",
                "suggestions": ["Share Order ID", "Return Policy", "Talk to Agent"]
            },
            "Order Status": {
                "message": "I can help track your order. Could you please provide your order number?",
                "suggestions": ["Track Order", "Order History", "Delivery Issues"]
            },
            "Payment Issue": {
                "message": "I see there's a payment concern. Was the amount deducted but the order not confirmed?",
                "suggestions": ["Payment Failed", "Refund Status", "Payment Methods"]
            },
            "Product Issue": {
                "message": "Sorry to hear about the product issue. Could you share details or images so we can resolve it?",
                "suggestions": ["Product Quality", "Wrong Item", "Damage Report"]
            },
            "Customer Care": {
                "message": "Sure! You can reach customer care at +91-XXXXXXXXXX or support@example.com.",
                "suggestions": ["Call Support", "Email Support", "Live Chat"]
            },
            "General Query": {
                "message": "I'm here to help. Could you please explain your issue in more detail?",
                "suggestions": ["Order Help", "Account Issues", "Other Questions"]
            }
        }
        return responses.get(category, responses["General Query"])

    def detect_language(self, text):
        if any('\u0900' <= ch <= '\u097F' for ch in text):
            return "hi"
        return "en"

    def process_message(self, user_message):
        lang = self.detect_language(user_message)
        processed_text = self.preprocess_text(user_message, lang)
        category = self.classify_query(processed_text)
        response = self.generate_response(category, user_message)
        self.conversation_history.append({
            'user': user_message,
            'bot': response['message'],
            'category': category,
            'suggestions': response['suggestions']
        })
        return {
            'response': response['message'],
            'category': category,
            'suggestions': response['suggestions'],
            'language': lang
        }

chatbot = RetailChatbot()

# ---------------- ROUTES ----------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat_api():
    try:
        user_message = request.form.get('message', '').strip()
        lang = request.form.get('lang', 'en')

        # Handle image
        image_file = request.files.get('image')
        image_url = None
        if image_file:
            filename = secure_filename(image_file.filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            image_file.save(save_path)
            image_url = f"/uploads/{filename}"

        if not user_message and not image_file:
            return jsonify({'error': 'Empty message'}), 400

        result = chatbot.process_message(user_message if user_message else "Image sent")

        if image_url:
            result['response'] += f" (Image received: {image_url})"

        return jsonify({
            'success': True,
            'response': result['response'],
            'category': result['category'],
            'suggestions': result['suggestions'],
            'language': result['language'],
            'image_url': image_url
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

