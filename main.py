import re
from operator import itemgetter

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
    return bigram


def calculate_ngram_next_word(last_word, unigram, bigram):
    last_word = last_word.lower().strip()
    if last_word == "":
        return unigram[:10]
    else:
        words = bigram.get(last_word)
        if words == None:
            return calculate_ngram_next_word("",unigram,bigram)
        words = sorted(words.items(), key=itemgetter(1), reverse=True)
        return words[:10]

def main():
    #calculate_prop()
    #test case
    unigram = load_unigram()
    bigram = load_bigram()
    print(calculate_ngram_next_word("house",unigram, bigram))
    print(calculate_ngram_next_word("thijbukn",unigram, bigram))

if __name__ == "__main__":
    main()