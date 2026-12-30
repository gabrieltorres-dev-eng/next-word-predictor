import main
import numpy




def run_model(context, wordlist, inv_wordlist, W, b):
    x = main.vectorize(context, wordlist)
    used = numpy.nonzero(x)[0]
    output = main.softmax(W[:, used] @ x[used] + b)
    top_10 = []
    loops = 10
    output[0] = -1
    for ind in range(loops):
        best_word_index = 0
        best_prob = -1.0
        for index in range(len(output)):
            if output[index] > best_prob:
                best_prob = output[index]
                best_word_index = index
        top_10.append([inv_wordlist[best_word_index], float(best_prob)])
        output[best_word_index] = -1.0

    return top_10



# load model
def load_model():
    W = numpy.load("./model_data/final_W.npy")
    b = numpy.load("./model_data/final_b.npy")
    wordlist = main.load_wordlist()
    inv_wordlist = {v: k for k, v in wordlist.items()}
    return W, b, wordlist, inv_wordlist
