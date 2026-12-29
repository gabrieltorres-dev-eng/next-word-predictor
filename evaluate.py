import re

import main

def evaluate_ngram_next_word():
    data = ""
    with open("./textdata/evaltext.txt", "r", encoding="utf-8") as fb:
        data += re.sub(r"[^a-zA-Z0-9\s]", "", fb.read().lower().strip())

    data = data.split("\n\n")
    unigram = main.load_unigram()
    bigram = main.load_bigram()
    correct_count = 0
    total_words = 0
    for paragraph in data:
        words = paragraph.split(" ")
        for indx in range(len(words)-1):
            expected_word = main.calculate_ngram_next_word(words[indx], unigram, bigram)
            total_words += 1
            if expected_word[0][0] == words[indx+1]:
                correct_count += 1

    return (correct_count / total_words) * 100

print(evaluate_ngram_next_word())