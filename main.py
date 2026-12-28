import re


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
        for word in section.split(" "):
            total_words += 1
            if (unigram.get(word) == None):
                unigram[word] = 1
            else:
                unigram[word] += 1


    with open("./probabilities_data/unigram.csv", "w", encoding="utf-8") as fb:
        for word in unigram:
            fb.write(f"{word},{unigram[word]/total_words}\n")





def main():
    calculate_prop()

if __name__ == "__main__":
    main()