# app_simple.py
from flask import Flask, render_template, request
from email_processor_simple import SimpleEmailProcessor

app = Flask(__name__)
spam_detector = SimpleEmailProcessor()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        email_text = request.form.get('email_text', '')
        threshold = float(request.form.get('threshold', 0.6))
        
        if not email_text.strip():
            return render_template('ndex.html', 
                               error="Please enter an email text")
        
        # Make prediction
        result = spam_detector.predict(email_text, threshold)
        
        if 'error' in result:
            return render_template('index.html', error=result['error'])
        
        # Prepare result
        if result['is_spam']:
            message = "🚨 This email is SPAM"
            alert_class = "alert-danger"
            icon = "🚨"
        else:
            message = "✅ This email is HAM (Not Spam)"
            alert_class = "alert-success"
            icon = "✅"
        
        return render_template('index.html',
                           prediction=message,
                           alert_class=alert_class,
                           icon=icon,
                           confidence=f"{result['confidence']*100:.1f}%",
                           spam_prob=f"{result['spam_probability']*100:.1f}%",
                           ham_prob=f"{result['ham_probability']*100:.1f}%",
                           threshold=f"{result['threshold_used']:.2f}",
                           email_text=email_text,
                           current_threshold=threshold)
    
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)