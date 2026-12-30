import math
import re
from operator import itemgetter
import numpy
from numba import njit
from pathlib import Path

#calculate prob of ngram
def calculate_prop():
    data = ""
    with open("./textdata/corpus.txt", "r", encoding="utf-8") as fb:
        data += re.sub(r"[^a-zA-Z0-9\s]", "", fb.read().lower().strip())

    data = data.split("\n\n")

    for index in range(len(data)):
        inx = data[index].find("\n")
        if inx != -1:
            data[index] = (data[index][inx:]).replace("\n", " ")

    #calculate and save unigram and bigram probs
    unigram = {}
    total_words = 0
    bigram = {}

    for section in data:
        for word in section.split():
            total_words += 1
            if (unigram.get(word) == None):
                unigram[word] = 1
            else:
                unigram[word] += 1

    #bygramCalculation
    for section in data:
        words = section.split()
        for indx in range(len(section.split())-1):
            key = f"{words[indx+1]}|{words[indx]}"
            if (bigram.get(key) == None):
                bigram[key] = 1
            else:
                bigram[key] += 1

    for key in bigram:
        bigram[key] = bigram[key] / unigram[key.split("|")[1]]




    with open("./probabilities_data/unigram.csv", "w", encoding="utf-8") as fb:
        for word in unigram:
            fb.write(f"{word},{unigram[word]/total_words}\n")

    with open("probabilities_data/bigram.csv", "w", encoding="utf-8") as fb:
        for word in bigram:
            fb.write(f"{word},{bigram[word]}\n")

def load_unigram():
    words = []
    with open("./probabilities_data/unigram.csv", "r", encoding="utf-8") as fb:
        for line in fb:
            word = line.strip().split(",")
            words.append([word[0], float(word[1])])

    words.sort(key=itemgetter(1), reverse=True)
    return words

def load_bigram():
    bigram = {}
    with open("./probabilities_data/bigram.csv", "r", encoding="utf-8") as fb:
        for line in fb:
            key, prob = line.strip().split(",")
            next_word, current = key.split("|")
            if current not in bigram:
                bigram[current] = {}
            bigram[current][next_word] = float(prob)

    for current in bigram:
        bigram[current] = sorted(bigram[current].items(), key=itemgetter(1), reverse=True)
    return bigram


def calculate_ngram_next_word(last_word, unigram, bigram):
    last_word = last_word.lower().strip()
    if last_word == "":
        return unigram
    else:
        words = bigram.get(last_word)
        if words == None:
            return calculate_ngram_next_word("",unigram,bigram)

        return words

def save_top_5k():
    words = []
    with open("./probabilities_data/unigram.csv", "r", encoding="utf-8") as fb:
        for line in fb:
            word = line.strip().split(",")
            words.append([word[0], float(word[1])])

    words.sort(key=itemgetter(1), reverse=True)

    with open("./probabilities_data/wordlist5k.txt", "w", encoding="utf-8") as fb:
        fb.write("<none>,0")
        for index in range(len(words[:4999])):
            if words[index][0] != "":
                fb.write(f"\n{words[index][0]},{index+1}")

def load_wordlist():
    text = []
    with open("./probabilities_data/wordlist5k.txt", "r", encoding="utf-8") as fb:
        text += fb.read().split("\n")

    textdic = {}
    for part in text:
        textdic[part.split(",")[0]] = int(part.split(",")[1])

    return textdic

def decayfunc(length, index):
    return math.exp(-.5*(length-index))

def vectorize(contextstring, wordlist):
    vector = numpy.array([0.0] * 5000, dtype=numpy.float32)
    words = contextstring.lower().split()
    length = len(words)
    for index in range(length):
        if wordlist.get(words[index]) == None:
            vector[0] += decayfunc(length, index)
        else:
            vector[wordlist[words[index]]] += decayfunc(length, index)
    return vector

@njit
def softmax(scores):
    e = numpy.exp(scores - numpy.max(scores))
    return e / numpy.sum(e)

@njit
def train_step(W, b, x, expected_result_index, L_rate):
    p = softmax(W @ x + b)
    used = numpy.nonzero(x)[0]
    #find if its a p of correct or incorrect word
    for indexC in range(len(p)):
        if indexC == expected_result_index:
            b[indexC] = b[indexC] - L_rate * (p[indexC] - 1)
            for indexR in used:
                W[indexC][indexR] = W[indexC][indexR] - L_rate * (p[indexC] - 1) * x[indexR]
        else:
            b[indexC] = b[indexC] - L_rate * (p[indexC])
            for indexR in used:
                W[indexC][indexR] = W[indexC][indexR] - L_rate * (p[indexC]) * x[indexR]
    return -math.log(p[expected_result_index])

def train_model(L_rate, textdic):
    if Path("./model_data/final_W.npy").is_file() and Path("./model_data/final_b.npy").is_file():
        W = numpy.load("./model_data/final_W.npy")
        b = numpy.load("./model_data/final_b.npy")
    else:
        W = numpy.zeros((5000,5000), dtype=numpy.float32)
        b = numpy.zeros(5000, dtype=numpy.float32)

    data = ""
    with open("./textdata/corpus.txt", "r", encoding="utf-8") as fb:
        data += re.sub(r"[^a-zA-Z0-9\s]", "", fb.read().lower().strip())
    data = data.split("\n\n")[20000:]
    loss = 0
    best_loss = float("inf")
    count = 0
    for paragraph_num in range(len(data)):
        words = data[paragraph_num].split()

        for index in range(len(words)-1):
            if words[index+1] not in textdic:
                continue
            expected_result_index = textdic[words[index+1]]
            x = vectorize(" ".join(words[0:(index+1)]), textdic)
            loss += train_step(W, b, x, expected_result_index, L_rate)
            count += 1
        if (paragraph_num % max(1,round(len(data)/100))) == 0:
            print(f"Training {paragraph_num}/{len(data)}% done with an average loss of {loss/count}\n")
            if (loss/count) <= best_loss:
                numpy.save(f"./model_data/HLossW.npy", W)
                numpy.save(f"./model_data/HLossb.npy", b)
                best_loss = loss/count
            count = 0
            loss = 0

    numpy.save(f"./model_data/final_W.npy", W)
    numpy.save(f"./model_data/final_b.npy", b)





def main():
    dictionary = load_wordlist()
    train_model(0.05,dictionary)

if __name__ == "__main__":
    main()