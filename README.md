# My NLP Coursework

Անձնական backup` երկու NLP կուրսերի աշխատանքից (Yerevan State University / Armenian Code Academy)։

## Կառուցվածք

```
my_nlp_work/
├── nlp_2025_1/    Առաջին կիսամյակ (2025 գարուն)
│   ├── task1.ipynb ... task13.ipynb
│   ├── glove_brown.ipynb
│   ├── hmm_pos_tagger_library.ipynb
│   ├── Poetry Generator.ipynb
│   ├── w2v example with brown corpus.ipynb
│   └── data/  (spam.csv, bbc-text.csv, Coachella-2015-2-DFE.csv)
│
└── nlp_2026_2/    Երկրորդ կիսամյակ (2026 գարուն)
    ├── TextClassifier/           lab1
    ├── LSTMTextGeneration/       lab2
    ├── RNNTextGeneration/        lab3
    ├── Comparing_RNN_LSTM_GRU/   lab4
    ├── Seq2SeqWithAttention/     lab7
    ├── BERTSentimentIMDB/        lab8
    ├── ImprovedSeq2Seq/
    └── eng_to_rus_translator_seq2seq/
```

## Ինչ բացակայում է repo-ից

Հետևյալ ֆայլերը բացառված են .gitignore-ով (GitHub-ի 100 MB limit-ի պատճառով)`
բայց **կարող են վերարտադրվել համապատասխան notebook-ից**.

- Մարզված մոդելները` `*.pt`, `*.pkl`, `*.model` (word2vec, fasttext, glove, seq2seq)
- Մեծ dataset ֆայլեր` `rus.txt`, `armenian_w2v.model`
- Vector-ի `.npy` embedding-ներ

## Ինչպես run անել

Յուրաքանչյուր notebook self-contained է։ Ընդհանուր requirements`
```
numpy pandas matplotlib scikit-learn nltk gensim torch transformers jupyter
```
