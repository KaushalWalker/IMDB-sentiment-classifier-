import streamlit as st
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import nltk 

# 1. Load model and vectorizer

model_path = r'C:\Users\Kaushal\Data Science\NLP\IMDB_Model.joblib'
vectorizer_path = r'C:\Users\Kaushal\Data Science\NLP\Vectorizer.joblib'

# 2. Load saved model and vectorizer 
model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

# 3. Streamlit UI

st.title('🎬 IMDB Sentiment Classifier')
st.write('Enter a movie review and see whether the model predicts it as **Positive** or **Negative**.')

#Input text
user_input = st.text_area('Write your review here:')

stop_words = ['a',
 'about',
 'above',
 'after',
 'again',
 'against',
 'ain',
 'all',
 'am',
 'an',
 'and',
 'any',
 'are',
 'aren',
 "aren't",
 'as',
 'at',
 'be',
 'because',
 'been',
 'before',
 'being',
 'below',
 'between',
 'both',
 'but',
 'by',
 'can',
 'couldn',
 "couldn't",
 'd',
 'did',
 'didn',
 "didn't",
 'do',
 'does',
 'doesn',
 "doesn't",
 'doing',
 'don',
 "don't",
 'down',
 'during',
 'each',
 'few',
 'for',
 'from',
 'further',
 'had',
 'hadn',
 "hadn't",
 'has',
 'hasn',
 "hasn't",
 'have',
 'haven',
 "haven't",
 'having',
 'he',
 "he'd",
 "he'll",
 "he's",
 'her',
 'here',
 'hers',
 'herself',
 'him',
 'himself',
 'his',
 'how',
 'i',
 "i'd",
 "i'll",
 "i'm",
 "i've",
 'if',
 'in',
 'into',
 'is',
 'isn',
 "isn't",
 'it',
 "it'd",
 "it'll",
 "it's",
 'its',
 'itself',
 'just',
 'll',
 'm',
 'ma',
 'me',
 'mightn',
 "mightn't",
 'more',
 'most',
 'mustn',
 "mustn't",
 'my',
 'myself',
 'needn',
 "needn't",
 'no',
 'nor',
 'not',
 'now',
 'o',
 'of',
 'off',
 'on',
 'once',
 'only',
 'or',
 'other',
 'our',
 'ours',
 'ourselves',
 'out',
 'over',
 'own',
 're',
 's',
 'same',
 'shan',
 "shan't",
 'she',
 "she'd",
 "she'll",
 "she's",
 'should',
 "should've",
 'shouldn',
 "shouldn't",
 'so',
 'some',
 'such',
 't',
 'than',
 'that',
 "that'll",
 'the',
 'their',
 'theirs',
 'them',
 'themselves',
 'then',
 'there',
 'these',
 'they',
 "they'd",
 "they'll",
 "they're",
 "they've",
 'this',
 'those',
 'through',
 'to',
 'too',
 'under',
 'until',
 'up',
 've',
 'very',
 'was',
 'wasn',
 "wasn't",
 'we',
 "we'd",
 "we'll",
 "we're",
 "we've",
 'were',
 'weren',
 "weren't",
 'what',
 'when',
 'where',
 'which',
 'while',
 'who',
 'whom',
 'why',
 'will',
 'with',
 'won',
 "won't",
 'wouldn',
 "wouldn't",
 'y',
 'you',
 "you'd",
 "you'll",
 "you're",
 "you've",
 'your',
 'yours',
 'yourself',
 'yourselves']

def preprocess_text(text):
     #Tokenize the text('review')
    word_token = nltk.word_tokenize(text.lower())

    #Remove stopwards and non-alphabetic characters 
    cleaned = [i for i in word_token if i.isalpha() and i not in stop_words ]

    return ' '.join(cleaned)

cleaned_text = preprocess_text(user_input)

if st.button('Predict Sentiment'):
    if user_input.strip() == "":
        st.warning("⚠️ PLease enter a review before predicting.")
    else:
        #Convert text to features
        user_input_vectorized = vectorizer.transform([cleaned_text])

        #Predict
        prediction = model.predict(user_input_vectorized)[0]
        proba = model.predict_proba(user_input_vectorized)[0]

        #Show result
        st.subheader("Prediction")
        if prediction == "positive":
            st.success(f'✅ Positive Review (Confidence: {proba[1]*100:.2f}%)')
        else:
            st.error(f'❌ Negative Review (Confidence: {proba[0]*100:.2f}%)')