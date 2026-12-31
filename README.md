# next-word-predictor
 
Next-word prediction from scratch in Python and NumPy: a bigram counting model compared with a small learned model that I designed, derived and trained myself.
 
I built this in my first year of electrical engineering at the University of Ottawa to learn how language models work underneath, from counting word pairs up to training a model with gradient descent and making the training fast enough to run on a laptop.
 
## About this project
 
This is a learning project. I wrote the models, the training and the evaluation code myself. To learn the key ideas, I used YouTube videos and Claude (Anthropic's AI assistant):
 
- [Python 3 Crash Course: Learn Python 3 in 1 hour](https://www.youtube.com/watch?v=DcEfZeR71qg), since I knew C and Java much better than Python
- [Python Tutorial for Beginners 5: Dictionaries](https://www.youtube.com/watch?v=daefaLgNkw0) (Corey Schafer)
- [Linear transformations and matrices](https://www.3blue1brown.com/lessons/linear-transformations/) (3Blue1Brown)
- [Gradient Descent, Step-by-Step](https://www.youtube.com/watch?v=sDv4f4s2SB8) (StatQuest)
- [Gradient descent, how neural networks learn](https://www.youtube.com/watch?v=IHZwWFHWa-w) (3Blue1Brown)
 
I used Claude to help me debug my code, understand the concepts, and explain the parts of NumPy I needed. In particular, it helped me work out the derivatives of the loss with respect to each weight and bias, for both the correct word and the incorrect ones. The key step was writing the correct word's probability in terms of its score $s$ and a constant $K$ (the sum of $e^{\text{score}}$ for every other word):
 
$$p = \frac{e^s}{e^s + K} \qquad\Rightarrow\qquad L = -\ln p = -s + \ln(e^s + K)$$
 
which makes the derivatives come out to $\frac{\partial L}{\partial W_{ij}} = (p_i - y_i)\,x_j$ and $\frac{\partial L}{\partial b_i} = p_i - y_i$.

I used Claude as a writing aid to draft this README, and edited it to match my own understanding of the project.
 
## Results
 
Both models were trained on a dump of Simple English Wikipedia and tested on two evaluation texts that neither model trained on:
 
- **Real Wikipedia articles:** 94 English Wikipedia articles (about 40,000 words), all created years after the training dump. I also checked that none of their text appears in the training data. They're listed in `wiki_eval_pages.txt`.
- **AI-generated Wikipedia-style articles:** about 500,000 words of simulated Wikipedia articles on random topics, generated with Google Gemini. Scores use the first 1,000 paragraphs.
 
| Eval text | Model | As-is: top-1 | As-is: top-10 | Same 5,000 words: top-1 | Same 5,000 words: top-10 |
|---|---|---|---|---|---|
| Real Wikipedia | Bigram | **13.22%** | **30.00%** | **17.08%** | **40.30%** |
| Real Wikipedia | Decay model | 12.14% | 29.55% | 15.47% | 37.66% |
| AI-generated | Bigram | **9.25%** | **24.90%** | **11.73%** | **32.25%** |
| AI-generated | Decay model | 7.30% | 21.18% | 9.22% | 26.75% |
 
- **Top-1:** the model's first guess is the correct next word.
- **Top-10:** the correct next word is anywhere in its 10 guesses.
- **As-is:** every word of the evaluation text, with each model as it is. The decay model only knows 5,000 words, so it can never get the rest right.
- **Same 5,000 words:** only positions where the correct word is in the 5,000-word list are scored, and both models may only guess words from that list.
 
### What I learned from the results
 
**The bigram model wins, even with the same vocabulary.** So the small vocabulary isn't the main reason the decay model is behind. The decay model adds up each earlier word's influence separately: it can't learn word combinations, and the older words blur the strong signal from the last word, which is the bigram model's only input.
 
**The decay model struggles more with AI-written text.** Both eval sets are encyclopedia-style, but on real Wikipedia articles the decay model almost matches the bigram model (29.55% vs 30.00% top-10), while on the AI-generated articles the gap is much bigger. Both models also score lower on the AI-written text overall.
 
## How it works
 
### Model 1: bigram
 
Counts how often each word follows another in the training text:
 
$$P(\text{next} \mid \text{current}) = \frac{n(\text{current, next})}{n(\text{current})}$$
 
Prediction looks up the current word and returns the most likely next words. Unknown words fall back to the most common words overall.
 
### Model 2: decay model
 
My own design: every earlier word in the paragraph counts, but older words count less.
 
**Input.** The context becomes a vector `x` with one slot per word in a 5,000-word vocabulary (slot 0 is `<none>`, for unknown words). Each earlier word adds to its slot:
 
$$x_{\text{word}} \mathrel{+}= e^{-0.5\,d}$$
 
where $d$ is 1 for the newest word, 2 for the one before it, and so on, so the newest word adds about 0.61 and older words fade away.
 
**Prediction.** A 5,000 × 5,000 weight matrix `W` and a bias vector `b` turn the context into a probability for every word. Each column of `W` is multiplied by its matching value in `x`, the columns are added together, `b` is added, and softmax turns the result into probabilities:
 
$$p = \text{softmax}(Wx + b)$$
 
**Training.** Stochastic gradient descent with cross-entropy loss, $L = -\ln(p_{\text{correct}})$. I derived the gradients by hand with the chain rule:
 
$$\frac{\partial L}{\partial W_{ij}} = (p_i - y_i)\,x_j \qquad\qquad \frac{\partial L}{\partial b_i} = p_i - y_i$$
 
where `y` is 1 for the correct next word and 0 everywhere else. The model trains one word at a time, reading each paragraph from the start and resetting the context at each new paragraph. Examples whose answer is outside the vocabulary are skipped.
 
- Vocabulary: the 5,000 most common training words, covering about 85% of the training text
- Trained on all 50,442 sections, one pass, learning rate 0.05
- Training loss: **8.47** at the start (random guessing between 5,000 words is 8.52), about **5.6** after 20,000 sections, and about **4.8** on normal articles near the end
 
### Making training fast
 
A training step originally looped over all 25 million weights in plain Python. After discovering this would take an extremely long time, I researched and found the following ways to increase speed, then implemented them after learning how they work. Each change below gives the same model:

- Plain Python loops 
- Compiled with Numba (`@njit`)
- Numba + only updating columns where `x` is non-zero 
 
The context vector is almost all zeros, so skipping them gives the same result with fewer redundant calculations.
 
## Project structure
 
| File | What it does |
|---|---|
| `main.py` | Text cleaning, bigram counts, the 5,000-word list, and training the decay model |
| `run_model.py` | Loads the trained weights and predicts the top 10 next words |
| `evaluate.py` | Scores both models on the evaluation text |
| `probabilities_data/` | Bigram and unigram probabilities, and `wordlist5k.txt` |
 
The trained weights (`final_W.npy`, `final_b.npy`, about 100 MB) are attached to the [v1.0 release](../../releases) rather than stored in the repo. Put them in a `model_data/` folder.
 
## Running it
 
```
pip install numpy numba
```
 
1. Put the training text in `textdata/corpus.txt` and the evaluation text in `textdata/evaltext.txt`.
2. Run `calculate_prop()` and `save_top_5k()` in `main.py` to build the probabilities and the word list.
3. Run `train_model()` in `main.py` to train, or download the weights from the release.
4. Run `evaluate.py` to score both models.
 
## Data
 
- **Training text:** a dump of Simple English Wikipedia from [LGDoor/Dump-of-Simple-English-Wiki](https://github.com/LGDoor/Dump-of-Simple-English-Wiki) (`corpus.txt`, about 5.4 million words). It isn't included in this repo: download it from there and save it as `textdata/corpus.txt`.
- **Real Wikipedia evaluation text:** the 94 English Wikipedia articles listed in `wiki_eval_pages.txt`, compiled using Gemini Carbon in Antigravity. I checked that none of their text appears in the training data.
- **AI-generated evaluation text:** about 500,000 words generated with Google Gemini, using Helium agents in Antigravity, from the prompt: *"Generate a 500,000-word dataset of simulated Wikipedia article contents explaining random topics."*
 
Wikipedia text is available under the [Creative Commons Attribution-ShareAlike license](https://creativecommons.org/licenses/by-sa/4.0/).
 
## License
 
See [LICENSE](LICENSE).
 