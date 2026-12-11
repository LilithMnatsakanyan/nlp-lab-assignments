# NLP lab assignments

My homework for two semesters of the NLP course taught by [Karen Nikoghosyan](https://github.com/karennik98): from text cleaning, Naive Bayes and hidden Markov models to word embeddings, recurrent networks, sequence-to-sequence translation with attention, and fine-tuning BERT.

The assignments come from the course repositories, [nlp-course-2025.1](https://github.com/karennik98/nlp-course-2025.1) (autumn 2025) and [nlp_course_2026_2](https://github.com/karennik98/nlp_course_2026_2) (spring 2026). This repository holds my solutions only.

## First semester: classical NLP (`nlp_2025_1`, autumn 2025)

| Notebook | Topic | Result |
|---|---|---|
| task1 | Text preprocessing with the standard library: tokenizing, lowercasing, punctuation and stop words | |
| task2 | Ten regular-expression problems (emails, phone numbers, dates and more) | |
| task3 | Cleaning and extracting information from the Coachella 2015 tweets dataset | |
| task4 | Bag of words and TF-IDF on the BBC news dataset (2,225 articles, 5 categories), top words per category and centroid-based topic prediction | |
| task5 | Naive Bayes spam filter on the SMS spam dataset | Accuracy 0.982, precision 0.985, recall 0.880, F1 0.930 |
| task6 | Markov-chain poetry generator trained on Armenian poems | |
| task7 | Hidden Markov model estimated by counting, and the most likely hidden state sequence | |
| task8 | A toy HMM part-of-speech tagger written from scratch | |
| task9 | HMM part-of-speech tagger on the Brown corpus (universal tagset) | Accuracy 0.946 dev, 0.939 test |
| task10 | Word2Vec trained on an Armenian news corpus (ilur-news-corpus, 12,428 files) | |
| task11 | Word2Vec and FastText compared on the Brown corpus | |
| task12 | GloVe embeddings trained with `mittens` on the Brown corpus | |
| task13 | LDA topic modelling on 20 Newsgroups (1,000 documents, 10 topics): training, topic labelling and inference scripts | |

Four more notebooks started from starter code provided in the course, which the assignment asked us to complete and run: `glove_brown`, `hmm_pos_tagger_library`, `w2v example with brown corpus` and `Poetry Generator (1)`.

## Second semester: neural NLP with PyTorch (`nlp_2026_2`, spring 2026)

| Lab | Folder | Topic | Result |
|---|---|---|---|
| lab1 | TextClassifier | Word-embedding classifier for sports vs tech headlines (194 train, 50 test), with a look at how the embeddings move during training | 100% test accuracy on the 50 headlines |
| lab2 | LSTMTextGeneration | Word-level LSTM language model on *Frankenstein* (78,222 tokens, vocabulary 11,298) | Best validation loss 6.54 |
| lab3 | RNNTextGeneration | The same task with a plain RNN | Best validation loss 6.47 |
| lab4 | Comparing_RNN_LSTM_GRU | IMDB sentiment classification (25,000 train, 25,000 test) with RNN, LSTM and GRU | Test accuracy: RNN 74.5%, LSTM 86.6%, GRU 87.3% |
| lab5 | eng_to_rus_translator_seq2seq | English-to-Russian LSTM encoder-decoder with dropout and teacher forcing, on 30,000 sentence pairs | Best validation loss 2.79 |
| lab6 | ImprovedSeq2Seq | The lab5 model with beam search decoding, compared with greedy decoding by BLEU | Best validation loss 2.89; validation BLEU-1 0.449, BLEU-2 0.189 (greedy). Beam search did not clearly beat greedy decoding (see notes) |
| lab7 | Seq2SeqWithAttention | Encoder-decoder with attention, with attention-weight plots | Best validation loss 2.88; validation BLEU-1 0.480, BLEU-2 0.197 (greedy) |
| lab8 | BERTSentimentIMDB | Fine-tuning `bert-base-uncased` on IMDB with mixed precision | Test accuracy 0.9225, macro F1 0.9225 on 25,000 reviews (3 epochs) |

Notes on the results:
- lab1: the test set is tiny and one of its 50 headlines also appears in the training set, so 100% says little beyond "the model learned the task".
- lab8: reviews are cut to 256 tokens, which keeps about 56% of them whole; a longer limit or head-and-tail truncation would likely help.
- lab4: the reviews are padded at the start, because the models classify from the last hidden state. With end padding the plain RNN stayed at chance (50%).
- lab6 and lab7: on 100 validation sentences, beam search with k = 3, 5 or 10 scored about the same as greedy decoding or lower (lab6 BLEU-2: greedy 0.213, k=3 0.226, k=10 0.199), at 2 to 9 times the decoding time. Attention in lab7 raised BLEU-1 from 0.449 to 0.480 over lab6. Both models start to overfit after about 4 epochs of 20 (validation loss rises while training loss keeps falling).
- lab6 and lab7: the BLEU-n scores are the clipped n-gram precision for each single n times the brevity penalty, not the cumulative BLEU of the usual definition. Most sentences in the dataset are only a few words long, so 4-gram scores are close to zero.

## Running it

The second-semester labs need PyTorch, ideally with a GPU (lab8 trains BERT and was run on a 6 GB laptop GPU with mixed precision).

```bash
pip install torch numpy pandas matplotlib seaborn scikit-learn nltk gensim mittens transformers datasets tqdm jupyter
jupyter notebook
```

Data:
- Included in `nlp_2025_1/data`: the SMS spam dataset, the Coachella tweets, `student_data.csv` and Hovhannes Tumanyan's poems (public domain).
- Not included: the BBC news dataset `bbc-text.csv` (task4, available on Kaggle), the poems of Avetik Isahakyan (task6) and Robert Frost (`Poetry Generator (1)`), which are still under copyright, and the ilur-news-corpus (task10). Put them in `nlp_2025_1/data` to rerun those notebooks.
- `rus.txt` for lab5 to lab7 is the English-Russian file of Tatoeba sentence pairs (CC-BY 2.0 France) distributed by [ManyThings.org](https://www.manythings.org/anki/); place it next to the notebook.
- NLTK corpora, IMDB and BERT weights are downloaded by the notebooks.

## Next steps

- Translation: train on the full sentence-pair file with a subword tokenizer, and report corpus-level BLEU with `sacrebleu`.
- IMDB: use bidirectional and packed sequences in lab4, so padding no longer matters.
- Embeddings: evaluate the Armenian Word2Vec model on a word-similarity benchmark.
