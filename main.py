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

    with open("./probabilities_data/bygram.csv", "w", encoding="utf-8") as fb:
        for word in bigram:
            fb.write(f"{word},{bigram[word]}\n")


def calculate_ngram_next_word(last_word):
    most_probable_words = []
    if last_word == "":
        with open("./probabilities_data/unigram.csv", "r", encoding="utf-8") as fb:
            word = fb.readline().strip().split(",")
            most_probable_words.append([word[0], word[1]])
        most_probable_words.sort(key=itemgetter(1))
        return most_probable_words[-1][0]
    else:
        #temp
        return -1

def main():
    #calculate_prop()
    pass

if __name__ == "__main__":
    main()