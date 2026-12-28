import re

def cleaning_text(text):
    text = str(text).lower()

    # Menghapus URL
    text = re.sub(r'http\S+|www\S+', '', text)

    # Menghapus mention dan hashtag
    text = re.sub(r'@\w+|#\w+', '', text)

    # Menghapus karakter berulang berlebihan
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)

    # Menghapus simbol dan angka
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Menghapus spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip()

    return text
