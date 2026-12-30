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
    top_10_correct = 0
    total_words = 0
    for paragraph in data:
        words = paragraph.split(" ")
        for indx in range(len(words)-1):
            expected_word = main.calculate_ngram_next_word(words[indx], unigram, bigram)
            total_words += 1
            if expected_word[0][0] == words[indx+1]:
                correct_count += 1

            if len(expected_word) >= 10:
                for i in range(10):
                    if expected_word[i][0] == words[indx+1]:
                        top_10_correct += 1
            else:
                for i in range(len(expected_word)):
                    if expected_word[i][0] == words[indx+1]:
                        top_10_correct += 1

    return [(correct_count/total_words)*100, (top_10_correct/total_words)*100]
def evaluate_decay_model():
print(evaluate_ngram_next_word())