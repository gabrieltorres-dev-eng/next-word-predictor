import re
import run_model
import main

def evaluate_ngram_next_word():
    wordlist = main.load_wordlist()
    data = ""
    with open("./textdata/evaltext.txt", "r", encoding="utf-8") as fb:
        data += re.sub(r"[^a-zA-Z0-9\s]", "", fb.read().lower().strip())

    data = data.split("\n\n")[:1000]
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
    W, b, wordlist, inv_wordlist = run_model.load_model()
    data = ""
    with open("./textdata/evaltext.txt", "r", encoding="utf-8") as fb:
        data += re.sub(r"[^a-zA-Z0-9\s]", "", fb.read().lower().strip())

    data = data.split("\n\n")[:1000]
    length = len(data)
    count = 0
    correct_count = 0
    top_10_correct = 0
    total_words = 0
    #Case for skiping non wordlist words
    skip = False
    correct_count_skip = 0
    top_10_correct_skip = 0
    total_words_skip = 0

    for paragraph in data:
        words = paragraph.split(" ")
        for indx in range(len(words) - 1):
            if words[indx + 1] not in wordlist:
                skip = True
            else:
                total_words_skip += 1
                skip = False

            expected_word = run_model.run_model(" ".join(words[:indx+1]), wordlist, inv_wordlist, W, b)
            total_words += 1
            if expected_word[0][0] == words[indx + 1]:
                correct_count += 1
                if not skip:
                    correct_count_skip += 1

            for i in range(len(expected_word)):
                if expected_word[i][0] == words[indx + 1]:
                    top_10_correct += 1
                    if not skip:
                        top_10_correct_skip += 1
        count += 1
        if count % max(1, round(length/100)) == 0:
            print(f"About {count / length * 100}% done")

    return [[(correct_count / total_words) * 100, (top_10_correct / total_words) * 100],[(correct_count_skip / total_words_skip) * 100, (top_10_correct_skip / total_words_skip) * 100]]

print(evaluate_decay_model())
print(evaluate_ngram_next_word())
