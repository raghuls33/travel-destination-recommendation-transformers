# Travel Destination Recommendation: BERT vs RoBERTa, T5, GPT and LLaMA

Final-year Core Project (SPIC4, grade S), B.Tech Artificial Intelligence and Data Science,
Saveetha School of Engineering, Saveetha Institute of Medical and Technical Sciences (SIMATS), Chennai, India.

- **Student:** Raghul S (Raghul Sairam), Register No. 192224138
- **Supervisor:** Dr. R. Balamanigandan
- **Type:** individual project
- **Dissemination:** four research posters for Tech Star Summit 2026 (SIMATS Engineering), one per comparison
- **Full report:** [Core_Project_Report.pdf](Core_Project_Report.pdf) · [online version](https://docs.google.com/document/d/1o-L4b98T2nX0tIMH2yFZJBL1z9Eefwtimx4JN_s_TsY/view?usp=sharing)

## Research question

How does BERT compare with RoBERTa, T5, GPT and LLaMA in accuracy for recommending travel
destinations from user reviews and ratings?

## Method

Each comparison (BERT vs one other model) follows the same pipeline:

| Step | What is done |
| --- | --- |
| 1. Study design | Two groups (BERT and the comparison model), n = 25 runs per group, sample size set with G*Power at 80% power |
| 2. Data | Travel dataset of 12,000+ user reviews and ratings |
| 3. Preprocessing | Text cleaning, noise removal, normalisation |
| 4. Tokenisation | Tokenising the input, encoding sequences, preparing batches |
| 5. Feature extraction | Embeddings, context vectors, text representations |
| 6. Training | Fine-tuning BERT and the comparison model |
| 7. Evaluation | Accuracy and confusion matrix |
| 8. Comparison | Two-group statistical comparison and a bar chart of mean accuracy with 95% CI |

## Results (as reported in the Tech Star Summit 2026 posters)

| Comparison | BERT | Comparison model | Higher |
| --- | --- | --- | --- |
| BERT vs RoBERTa | 84% | 88% | RoBERTa |
| BERT vs T5 | 86% | 89% | T5 |
| BERT vs GPT | 93.5% | 87.45% | BERT |
| BERT vs LLaMA | 90% | 83% | BERT |

Each comparison was run as a separate experiment, so BERT's accuracy differs between them
(84% to 93.5%). A single shared evaluation of all five models is listed as future work.

## Code in this repository

> **Note:** the original experiment notebooks were not archived. The scripts below are a clean
> reference implementation of the pipeline described above, written in November 2026 to document
> the method. The results table above reports the accuracies from the posters; it was **not**
> produced by these scripts.

| File | Purpose |
| --- | --- |
| `train_compare.py` | Preprocesses a reviews CSV, fine-tunes one model (`bert`, `roberta`, `t5`, `gpt`, `llama`) for N runs with different seeds, saves accuracy per run and a confusion matrix |
| `stats_compare.py` | Compares two models' run accuracies: independent t-test, Cohen's d, achieved power, bar chart with 95% CI |
| `requirements.txt` | Python dependencies |

### Usage

```bash
pip install -r requirements.txt

# data/reviews.csv needs two columns: text, label (label = destination / class name)
python train_compare.py --data data/reviews.csv --model bert    --runs 25 --out results
python train_compare.py --data data/reviews.csv --model roberta --runs 25 --out results

python stats_compare.py results/bert_runs.csv results/roberta_runs.csv --out results/bert_vs_roberta.png
```

`llama` uses `meta-llama/Llama-3.2-1B` by default, which requires accepting the model licence on
Hugging Face; pass `--hf-model` to use any other checkpoint.

## Next step

The finding that architecture mattered more than model size motivates my planned master's research
on making language models efficient enough to run on small devices, for example by compressing their
input, output and conversation history without losing quality.

## References

- Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL-HLT.
- Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
- Raffel et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. JMLR 21(140).
- Radford et al. (2019). Language Models are Unsupervised Multitask Learners. OpenAI.
- Touvron et al. (2023). LLaMA: Open and Efficient Foundation Language Models. arXiv:2302.13971.
- Zhang et al. (2019). Deep Learning Based Recommender System: A Survey and New Perspectives. ACM Computing Surveys 52(1).
- He et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR.

Other work: [NihongoVerse](https://nihongoverse.web.app) · [IELTS Desk](https://ielts-desk.web.app)
