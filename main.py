# Importing all the libraries
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence

# Load The imdb DataSet
word_index=imdb.get_word_index()
reverse_word_index={value: key for key,value in word_index.items()}

#Load the Pretrained Model
model=load_model('simple_rnn_imdb.h5')


# Step 2 Helper Functions
# Fuction to decode review
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i-3,'?') for i in encoded_review])

# Function to process input
def process_text(text):
    words=text.lower().split()
    encoded_review=[word_index.get(word, 2) + 3 for word in words]
    padded_review=sequence.pad_sequences([encoded_review],maxlen=500)

    return padded_review

## Prediction FUnction
def prediction_sentiment(review):
    preprocessed_input=process_text(review)
    predction=model.predict(preprocessed_input)
    sentiment='Positive' if predction[0][0] > 0.5 else 'Negative'

    return sentiment,predction[0][0]


## Streamlit app
st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as Positive or Negative')

# User Input
user_input=st.text_area('Movie Review')

if st.button('Classify'):
    preprocessed_input=process_text(user_input)

    ## Make Prediction
    prediction=model.predict(preprocessed_input)
    sentiment='Positive' if prediction[0][0] > 0.5 else 'Negative'

    ## Display The Results
    st.write(f'Sentiment:{sentiment}')
    st.write(f'Prediction Score:{prediction[0][0]}')

else:
    st.write('Please enter a movie review')
    
