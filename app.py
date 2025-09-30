from flask import Flask, render_template, request, jsonify, send_from_directory
import string
import stanza
from indicnlp.tokenize import indic_tokenize
import nltk
from nltk.corpus import stopwords
import os
from werkzeug.utils import secure_filename
import json
import random

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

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
    print("Downloading language models...")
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

class RetailChatbot:
    def __init__(self):
        self.conversation_history = []
        
        # Multilingual welcome responses
        self.welcome_responses_en = [
            "Welcome to our Retail Store! 👋 I'm here to help you with products, orders, and any questions you have.",
            "Hello! I'm your retail assistant. How can I make your shopping experience better today?",
            "Hi there! Welcome to our store. I'm here to assist with any questions about products, orders, or returns."
        ]
        
        self.welcome_responses_hi = [
            "हमारे रिटेल स्टोर में आपका स्वागत है! 👋 मैं यहाँ उत्पादों, ऑर्डर और आपके किसी भी सवाल में मदद के लिए हूँ।",
            "नमस्ते! मैं आपकी रिटेल सहायक हूँ। आज मैं आपकी खरीदारी के अनुभव को बेहतर कैसे बना सकती हूँ?",
            "नमस्ते! हमारे स्टोर में आपका स्वागत है। मैं उत्पादों, ऑर्डर या रिटर्न के बारे में किसी भी सवाल में सहायता के लिए यहाँ हूँ।"
        ]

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
        
        # Hindi patterns
        hindi_return = any(word in processed_text for word in ["वापसी", "रिफंड", "बदलना", "रिटर्न", "वापस"])
        hindi_order = any(word in processed_text for word in ["आर्डर", "ट्रैक", "स्थिति", "ऑर्डर", "डिलीवरी"])
        hindi_payment = any(word in processed_text for word in ["भुगतान", "बिल", "रसीद", "पेमेंट", "पैसा"])
        hindi_product = any(word in processed_text for word in ["उत्पाद", "गुणवत्ता", "सामान", "प्रोडक्ट", "चीज"])
        hindi_support = any(word in processed_text for word in ["कस्टमर", "सहायता", "संपर्क", "सपोर्ट", "हेल्प"])
        hindi_greeting = any(word in processed_text for word in ["नमस्ते", "हैलो", "हाय", "नमस्कार"])
        hindi_recommend = any(word in processed_text for word in ["सुझाव", "रिकमेंड", "उत्पाद विचार", "सलाह"])
        
        # English patterns
        english_return = any(word in processed_text for word in ["return", "refund", "replace", "exchange"])
        english_order = any(word in processed_text for word in ["order", "track", "status", "delivery", "ship"])
        english_payment = any(word in processed_text for word in ["payment", "bill", "invoice", "charge", "money"])
        english_product = any(word in processed_text for word in ["product", "item", "quality", "merchandise"])
        english_support = any(word in processed_text for word in ["customer", "help", "support", "contact", "assist"])
        english_greeting = any(word in processed_text for word in ["hello", "hi", "hey", "greetings"])
        english_recommend = any(word in processed_text for word in ["recommend", "suggestion", "product idea", "advice"])
        
        if hindi_return or english_return:
            return "Return/Refund"
        elif hindi_order or english_order:
            return "Order Status"
        elif hindi_payment or english_payment:
            return "Payment Issue"
        elif hindi_product or english_product:
            return "Product Issue"
        elif hindi_support or english_support:
            return "Customer Care"
        elif hindi_recommend or english_recommend:
            return "Product Recommendations"
        elif hindi_greeting or english_greeting:
            return "Greeting"
        else:
            return "General Query"

    def generate_response(self, category, user_message, language='en'):
        # English responses
        responses_en = {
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
            "Product Recommendations": {
                "message": "I'd be happy to recommend products! What type of products are you looking for?",
                "suggestions": ["Electronics", "Clothing", "Home & Kitchen", "Beauty Products"]
            },
            "Greeting": {
                "message": random.choice(self.welcome_responses_en),
                "suggestions": ["Product recommendations", "Track my order", "Return policy", "Contact support"]
            },
            "General Query": {
                "message": "I'm here to help. Could you please explain your issue in more detail?",
                "suggestions": ["Order Help", "Account Issues", "Product Questions", "Other Questions"]
            }
        }
        
        # Hindi responses
        responses_hi = {
            "Return/Refund": {
                "message": "मैं समझ गया कि आप अपना ऑर्डर वापस करना या रिफंड चाहते हैं। क्या आप अपना ऑर्डर आईडी साझा कर सकते हैं?",
                "suggestions": ["ऑर्डर आईडी साझा करें", "रिटर्न पॉलिसी", "एजेंट से बात करें"]
            },
            "Order Status": {
                "message": "मैं आपके ऑर्डर को ट्रैक करने में मदद कर सकता हूँ। कृपया अपना ऑर्डर नंबर प्रदान करें?",
                "suggestions": ["ऑर्डर ट्रैक करें", "ऑर्डर हिस्ट्री", "डिलीवरी समस्याएं"]
            },
            "Payment Issue": {
                "message": "मैं देख रहा हूँ कि भुगतान संबंधी समस्या है। क्या राशि कट गई लेकिन ऑर्डर कन्फर्म नहीं हुआ?",
                "suggestions": ["भुगतान विफल", "रिफंड स्थिति", "भुगतान के तरीके"]
            },
            "Product Issue": {
                "message": "उत्पाद समस्या के बारे में सुनकर अफसोस हुआ। क्या आप विवरण या चित्र साझा कर सकते हैं ताकि हम इसे हल कर सकें?",
                "suggestions": ["उत्पाद गुणवत्ता", "गलत आइटम", "क्षति रिपोर्ट"]
            },
            "Customer Care": {
                "message": "जरूर! आप कस्टमर केयर को +91-XXXXXXXXXX या support@example.com पर संपर्क कर सकते हैं।",
                "suggestions": ["सपोर्ट को कॉल करें", "ईमेल सपोर्ट", "लाइव चैट"]
            },
            "Product Recommendations": {
                "message": "मुझे उत्पादों की सिफारिश करके खुशी होगी! आप किस प्रकार के उत्पादों की तलाश कर रहे हैं?",
                "suggestions": ["इलेक्ट्रॉनिक्स", "कपड़े", "घर और रसोई", "ब्यूटी प्रोडक्ट्स"]
            },
            "Greeting": {
                "message": random.choice(self.welcome_responses_hi),
                "suggestions": ["उत्पाद सुझाव", "मेरा ऑर्डर ट्रैक करें", "रिटर्न पॉलिसी", "सपोर्ट से संपर्क करें"]
            },
            "General Query": {
                "message": "मैं मदद के लिए यहाँ हूँ। क्या आप कृपया अपनी समस्या को और विस्तार से समझा सकते हैं?",
                "suggestions": ["ऑर्डर सहायता", "अकाउंट समस्याएं", "उत्पाद प्रश्न", "अन्य प्रश्न"]
            }
        }
        
        # Choose response based on language
        if language == 'hi':
            return responses_hi.get(category, responses_hi["General Query"])
        else:
            return responses_en.get(category, responses_en["General Query"])

    def handle_suggestion_click(self, suggestion, language='en'):
        """Handle specific suggestion button clicks with detailed responses"""
        
        suggestion_responses_en = {
            # Return/Refund suggestions
            "Share Order ID": {
                "message": "Please share your order ID starting with 'ORD'. You can find it in your order confirmation email or in your account orders section.",
                "follow_up": "Once you provide the order ID, I'll help you start the return process."
            },
            "Return Policy": {
                "message": "Our return policy:\n• 30-day return window for most items\n• Items must be unused and in original packaging\n• Free returns for defective products\n• Refunds processed within 5-7 business days",
                "follow_up": "Would you like to initiate a return for any specific order?"
            },
            "Talk to Agent": {
                "message": "I'm connecting you with a human agent. Please wait a moment...\n\nIn the meantime, you can call our support at +91-XXXXXXXXXX or email support@example.com for immediate assistance.",
                "follow_up": "Is there anything specific you'd like to discuss with the agent?"
            },
            
            # Order Status suggestions
            "Track Order": {
                "message": "To track your order, I'll need your order number. You can find it in your order confirmation email.",
                "follow_up": "Please share your order number so I can provide real-time tracking information."
            },
            "Order History": {
                "message": "I can show you your recent orders. Please make sure you're logged into your account, or provide your registered email/mobile number.",
                "follow_up": "Would you like me to list your last 5 orders?"
            },
            "Delivery Issues": {
                "message": "I'm sorry to hear about delivery issues. Common solutions:\n• Check your delivery address\n• Contact the delivery partner\n• Reschedule delivery if missed\n• Report non-delivery after expected date",
                "follow_up": "Can you describe the specific delivery issue you're facing?"
            },
            
            # Payment Issue suggestions
            "Payment Failed": {
                "message": "For failed payments:\n• Check your card/bank account balance\n• Ensure CVV and expiry are correct\n• Try a different payment method\n• Wait 10-15 minutes and retry",
                "follow_up": "Would you like to try the payment again or use a different method?"
            },
            "Refund Status": {
                "message": "Refund status check:\n• Processed refunds: 5-7 business days to reflect\n• Credit card refunds: 7-10 business days\n• UPI refunds: 3-5 business days",
                "follow_up": "Please share your order ID to check specific refund status."
            },
            "Payment Methods": {
                "message": "We accept:\n• Credit/Debit Cards (Visa, MasterCard, RuPay)\n• UPI Payments\n• Net Banking\n• Wallet Payments (PayTM, PhonePe)\n• Cash on Delivery (select areas)",
                "follow_up": "Which payment method would you like to use?"
            },
            
            # Product Issue suggestions
            "Product Quality": {
                "message": "I understand you have concerns about product quality. Please share:\n• Product name/ID\n• Photos of the issue\n• When you received it\n• Specific quality concerns",
                "follow_up": "We take quality issues seriously and will resolve this promptly."
            },
            "Wrong Item": {
                "message": "I'm sorry you received the wrong item. To resolve this:\n1. Share order ID and product details\n2. Take photos of received item\n3. Keep original packaging\n4. We'll arrange pickup and correct item delivery",
                "follow_up": "Please share your order ID to start the replacement process."
            },
            "Damage Report": {
                "message": "For damaged products:\n• Take clear photos of damage\n• Keep original packaging\n• Do not use the product\n• We'll arrange pickup and replacement/refund",
                "follow_up": "Please share photos and order details for immediate assistance."
            },
            
            # Customer Care suggestions
            "Call Support": {
                "message": "You can call our customer support at:\n📞 +91-XXXXXXXXXX\n⏰ 9:00 AM - 9:00 PM (7 days a week)\nPlease have your order details ready for faster resolution.",
                "follow_up": "Is there anything specific I can help with before you call?"
            },
            "Email Support": {
                "message": "Email us at: support@example.com\nWe respond within 2-4 hours during business hours.\nPlease include:\n• Order ID\n• Detailed description\n• Photos if applicable",
                "follow_up": "Would you like me to help draft your email?"
            },
            "Live Chat": {
                "message": "Live chat is available on our website and mobile app.\n• Instant connection with agents\n• File sharing available\n• Chat history saved\nClick the chat icon in the bottom right corner of our website.",
                "follow_up": "I can help with most issues right here too!"
            },
            
            # General Query suggestions
            "Order Help": {
                "message": "I can help with:\n• Order placement\n• Order modification\n• Cancellation requests\n• Bulk orders\n• Corporate orders",
                "follow_up": "What specific order assistance do you need?"
            },
            "Account Issues": {
                "message": "Account-related help:\n• Login problems\n• Password reset\n• Profile updates\n• Address management\n• Subscription issues",
                "follow_up": "Please describe your account issue in detail."
            },
            "Product Questions": {
                "message": "I can help with product:\n• Specifications\n• Availability\n• Compatibility\n• Usage guidelines\n• Comparisons",
                "follow_up": "Which product would you like to know more about?"
            },
            "Other Questions": {
                "message": "I'm here for any other questions about:\n• Store locations\n• Business hours\n• Partnership inquiries\n• Feedback\n• Career opportunities",
                "follow_up": "Please ask your question and I'll help!"
            },
            
            # Product Recommendations suggestions
            "Electronics": {
                "message": "Great choice! For electronics, I recommend:\n• Latest smartphones with 1-year warranty\n• Laptops with extended support\n• Home appliances with installation\n• Audio devices with trial period",
                "follow_up": "Which specific electronic category interests you?"
            },
            "Clothing": {
                "message": "Fashion recommendations:\n• Seasonal collections\n• Size guides available\n• Try-before-you-buy options\n• Style consultations",
                "follow_up": "Are you looking for men's, women's, or kids' clothing?"
            },
            "Home & Kitchen": {
                "message": "Home & kitchen essentials:\n• Kitchen appliances with demo\n• Home decor with visualizer\n• Furniture with assembly\n• Cleaning equipment with tutorials",
                "follow_up": "What type of home products are you looking for?"
            },
            "Beauty Products": {
                "message": "Beauty and personal care:\n• Skincare with expert advice\n• Makeup with shade matching\n• Haircare with consultation\n• Fragrances with samples",
                "follow_up": "Do you need skincare, makeup, or haircare products?"
            }
        }
        
        suggestion_responses_hi = {
            # Return/Refund suggestions - Hindi
            "ऑर्डर आईडी साझा करें": {
                "message": "कृपया 'ORD' से शुरू होने वाली अपनी ऑर्डर आईडी साझा करें। आप इसे अपने ऑर्डर कन्फर्मेशन ईमेल या अपने अकाउंट के ऑर्डर सेक्शन में पा सकते हैं।",
                "follow_up": "एक बार आप ऑर्डर आईडी प्रदान कर देते हैं, मैं आपको रिटर्न प्रक्रिया शुरू करने में मदद करूंगा।"
            },
            "रिटर्न पॉलिसी": {
                "message": "हमारी रिटर्न पॉलिसी:\n• ज्यादातर आइटम्स के लिए 30-दिन की रिटर्न विंडो\n• आइटम अनइस्तेमाल और ओरिजिनल पैकेजिंग में होने चाहिए\n• दोषपूर्ण उत्पादों के लिए मुफ्त रिटर्न\n• रिफंड 5-7 व्यावसायिक दिनों में प्रोसेस किया जाता है",
                "follow_up": "क्या आप किसी विशेष ऑर्डर के लिए रिटर्न शुरू करना चाहेंगे?"
            },
            "एजेंट से बात करें": {
                "message": "मैं आपको एक मानव एजेंट से कनेक्ट कर रहा हूं। कृपया एक पल प्रतीक्षा करें...\n\nइस बीच, आप तत्काल सहायता के लिए हमारे सपोर्ट को +91-XXXXXXXXXX पर कॉल कर सकते हैं या support@example.com पर ईमेल कर सकते हैं।",
                "follow_up": "क्या एजेंट के साथ चर्चा करने के लिए कुछ विशेष है?"
            },
            
            # Order Status suggestions - Hindi
            "ऑर्डर ट्रैक करें": {
                "message": "अपने ऑर्डर को ट्रैक करने के लिए, मुझे आपके ऑर्डर नंबर की आवश्यकता होगी। आप इसे अपने ऑर्डर कन्फर्मेशन ईमेल में पा सकते हैं।",
                "follow_up": "कृपया अपना ऑर्डर नंबर साझा करें ताकि मैं रीयल-टाइम ट्रैकिंग जानकारी प्रदान कर सकूं।"
            },
            "ऑर्डर हिस्ट्री": {
                "message": "मैं आपके हाल के ऑर्डर दिखा सकता हूं। कृपया सुनिश्चित करें कि आप अपने अकाउंट में लॉग इन हैं, या अपना रजिस्टर्ड ईमेल/मोबाइल नंबर प्रदान करें।",
                "follow_up": "क्या आप अपने अंतिम 5 ऑर्डर सूचीबद्ध करना चाहेंगे?"
            },
            "डिलीवरी समस्याएं": {
                "message": "डिलीवरी समस्याओं के बारे में सुनकर अफसोस हुआ। सामान्य समाधान:\n• अपना डिलीवरी पता जांचें\n• डिलीवरी पार्टनर से संपर्क करें\n• याद आने पर डिलीवरी पुनर्निर्धारित करें\n• अपेक्षित तिथि के बाद गैर-डिलीवरी की रिपोर्ट करें",
                "follow_up": "क्या आप सामना कर रही विशिष्ट डिलीवरी समस्या का वर्णन कर सकते हैं?"
            },
            
            # Add more Hindi responses as needed...
            "भुगतान विफल": {
                "message": "विफल भुगतान के लिए:\n• अपने कार्ड/बैंक खाते की शेष राशि जांचें\n• सुनिश्चित करें कि सीवीवी और एक्सपायरी सही हैं\n• एक अलग भुगतान विधि आजमाएं\n• 10-15 मिनट प्रतीक्षा करें और पुनः प्रयास करें",
                "follow_up": "क्या आप भुगतान फिर से करना चाहेंगे या कोई अलग तरीका इस्तेमाल करना चाहेंगे?"
            },
            
            "सपोर्ट को कॉल करें": {
                "message": "आप हमारे कस्टमर सपोर्ट को कॉल कर सकते हैं:\n📞 +91-XXXXXXXXXX\n⏰ सुबह 9:00 - रात 9:00 (सप्ताह के 7 दिन)\nतेज समाधान के लिए कृपया अपने ऑर्डर विवरण तैयार रखें।",
                "follow_up": "कॉल करने से पहले क्या मैं किसी विशेष चीज में मदद कर सकता हूं?"
            }
        }
        
        # Choose response based on language
        if language == 'hi':
            response_data = suggestion_responses_hi.get(suggestion, {
                "message": "मैं इस सुझाव के लिए मदद कर सकता हूं। कृपया और विवरण प्रदान करें।",
                "follow_up": "क्या आप कुछ और बताना चाहेंगे?"
            })
        else:
            response_data = suggestion_responses_en.get(suggestion, {
                "message": "I can help with this suggestion. Please provide more details.",
                "follow_up": "Is there anything else you'd like to share?"
            })
        
        # Combine message and follow-up
        full_message = f"{response_data['message']}\n\n{response_data['follow_up']}"
        
        return {
            "message": full_message,
            "suggestions": ["More Help", "Contact Agent", "Main Menu"] if language == 'en' else ["अधिक मदद", "एजेंट से संपर्क करें", "मुख्य मेनू"]
        }

    def detect_language(self, text):
        # Check if text contains Hindi characters
        if any('\u0900' <= char <= '\u097F' for char in text):
            return "hi"
        return "en"

    def process_message(self, user_message):
        lang = self.detect_language(user_message)
        processed_text = self.preprocess_text(user_message, lang)
        category = self.classify_query(processed_text)
        response = self.generate_response(category, user_message, lang)
        
        self.conversation_history.append({
            'user': user_message,
            'bot': response['message'],
            'category': category,
            'suggestions': response['suggestions'],
            'language': lang
        })
        
        return {
            'response': response['message'],
            'category': category,
            'suggestions': response['suggestions'],
            'language': lang
        }

chatbot = RetailChatbot()

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat_api():
    try:
        user_message = request.form.get('message', '').strip()
        preferred_language = request.form.get('preferred_language', 'auto')
        suggestion_click = request.form.get('suggestion')  # New parameter for suggestion clicks

        # Handle image
        image_file = request.files.get('image')
        image_url = None
        if image_file and image_file.filename:
            filename = secure_filename(image_file.filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            image_file.save(save_path)
            image_url = f"/uploads/{filename}"

        # Handle suggestion clicks
        if suggestion_click:
            lang = chatbot.detect_language(suggestion_click)
            if preferred_language != 'auto':
                lang = preferred_language
            
            result = chatbot.handle_suggestion_click(suggestion_click, lang)
            
            chatbot.conversation_history.append({
                'user': f"Suggestion: {suggestion_click}",
                'bot': result['message'],
                'category': 'Suggestion Follow-up',
                'suggestions': result['suggestions'],
                'language': lang
            })
            
            response_data = {
                'success': True,
                'response': result['message'],
                'category': 'Suggestion Follow-up',
                'suggestions': result['suggestions'],
                'language': lang
            }
            
            if image_url:
                response_data['image_url'] = image_url

            return jsonify(response_data)

        # Handle quick actions
        if not user_message:
            action = request.form.get('action')
            if action == 'track_order':
                user_message = "I need to track my order"
            elif action == 'returns':
                user_message = "What is your return policy?"
            elif action == 'deals':
                user_message = "Show me current deals and promotions"
            elif action == 'support':
                user_message = "I need to speak with customer support"
            else:
                user_message = "Hello"

        if not user_message and not image_file:
            return jsonify({'error': 'Empty message'}), 400

        # Process message
        result = chatbot.process_message(user_message if user_message else "Image sent")

        # Override language if user specifically selected one
        if preferred_language != 'auto':
            result['language'] = preferred_language
            # Regenerate response with forced language
            category = result['category']
            response = chatbot.generate_response(category, user_message, preferred_language)
            result['response'] = response['message']
            result['suggestions'] = response['suggestions']

        response_data = {
            'success': True,
            'response': result['response'],
            'category': result['category'],
            'suggestions': result['suggestions'],
            'language': result['language']
        }

        if image_url:
            response_data['image_url'] = image_url

        return jsonify(response_data)
    except Exception as e:
        print(f"Error in chat_api: {e}")
        return jsonify({
            'success': False,
            'error': 'An error occurred while processing your request',
            'response': "I'm sorry, I encountered an error. Please try again.",
            'suggestions': ["Try again", "Contact support"]
        }), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)