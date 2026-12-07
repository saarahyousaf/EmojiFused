# EmojiFused
Project Progress Report

Sentiment Analysis of Emoji-Fused Airline Tweets Using Machine Learning and BERT

1. Project Introduction

The purpose of this project is to implement the research paper “Sentiment Analysis of Emoji Fused Reviews Using Machine Learning and BERT” published in Scientific Reports in 2025.

The project focuses on analysing the sentiment of airline-related tweets. It uses three sentiment classes:

- Negative
- Neutral
- Positive

The main idea of the research is that emojis also carry emotional information. Therefore, removing emojis during text preprocessing may result in losing useful information.

I implemented the main methodology of the research paper and added MLflow to track experiments, results, and trained models.

2. Dataset Collection and Exploration

I used the Twitter US Airline Sentiment dataset ("Tweets.csv").

The dataset contains 14,640 tweets with their corresponding sentiment labels.

During data exploration, I checked the dataset structure, selected the tweet text and sentiment columns, removed missing records, and examined the distribution of sentiment classes.

The class distribution was:

- Negative: 62.7%
- Neutral: 21.2%
- Positive: 16.1%

This showed that the dataset is imbalanced because negative tweets are much more common than neutral and positive tweets.

3. Emoji Handling

I implemented the three emoji-handling strategies described in the research paper.

Variant I – Emoji Removal

In this approach, emojis and emoticons are removed from the text.

Variant II – Built-in Emoji Dictionary

In this approach, emojis are replaced with their descriptive names. For example, a heart emoji is converted into the words “red heart”.

Variant III – EMOJIXT-Style Dictionary

In this approach, emojis are replaced with words representing their sentiment. For example:

- ❤️ becomes "love"
- 😡 becomes "angry furious"
- 😊 becomes "happy pleased smile"

The original EMOJIXT dictionary used by the paper was not publicly available, so I created my own EMOJIXT-style dictionary for commonly used emojis.

I also checked how many tweets contained emojis or emoticons. My dataset contained 833 such tweets (5.7%), compared with approximately 794 reported in the paper.

4. Text Preprocessing

I implemented text preprocessing using NLTK and Python.

The preprocessing steps include:

1. Removing URLs and user mentions.
2. Converting text into lowercase.
3. Removing digits, punctuation, and special characters.
4. Tokenizing the text.
5. Removing stop words.
6. Applying lemmatization.
7. Applying stemming.

I created separate text versions for classical machine learning and BERT.

Classical machine learning uses fully processed text, while BERT uses lightly cleaned text by default. This helps preserve the original language information that BERT has learned during pre-training.

5. Data Splitting and Class Balancing

I divided the dataset into training, validation, and testing sets.

For classical machine learning:

- Training: 11,712 records
- Testing: 2,928 records

For BERT:

- Training: 11,712 records
- Validation: 1,464 records
- Testing: 1,464 records

I used stratified splitting to maintain the sentiment-class distribution.

I also implemented SMOTE for balancing the training data in classical machine learning experiments. For BERT, I used random oversampling of minority classes.

Importantly, I used training-only balancing as the default approach. This prevents information from the test set from leaking into the training process.

6. Classical Machine Learning Models

I implemented four classical machine learning algorithms:

1. Support Vector Machine (SVM)
2. Logistic Regression (LR)
3. Random Forest (RF)
4. Multinomial Naive Bayes (MNB)

I used two feature extraction techniques:

- TF-IDF: Converts text into numerical features based on word importance.
- Word2Vec: Converts words into numerical vectors and represents each tweet using the average of its word vectors.

Multinomial Naive Bayes was used with TF-IDF because Word2Vec can produce negative values, which are not suitable for this classifier.

I ran experiments using all three emoji-handling variants. The notebook defines 21 main classical machine learning experiments.

7. BERT Implementation

I also implemented BERT using the pre-trained "bert-base-uncased" model.

BERT was fine-tuned for the three sentiment classes:

- Negative
- Neutral
- Positive

I used the following training features:

- Training and validation datasets.
- AdamW optimizer.
- Learning-rate and weight-decay settings.
- Batch-based training.
- Validation-loss monitoring.
- Early stopping.
- Best-model checkpoint restoration.

I trained BERT separately for Variants I, II, and III.

During training, I observed that training accuracy increased while validation performance did not improve consistently. This indicates overfitting. I therefore used early stopping to avoid continuing training when validation loss stopped improving.

8. Model Evaluation

I evaluated the models using the metrics required by the research paper:

- Accuracy
- Precision
- Recall
- F1-score

I also generated confusion matrices and classification reports to understand how well the models classified each sentiment category.

The recorded main experiment results include:

Model| Variant I| Variant II| Variant III
BERT| 84.2%| 83.8%| 82.9%
Logistic Regression| 78.1%| 77.3%| 77.2%
Random Forest| 76.9%| 75.7%| 76.0%
SVM| 77.7%| 75.7%| 75.4%
Multinomial Naive Bayes| 73.3%| 75.2%| 74.9%

These are the results recorded in the notebook's main experiment table.

BERT Variant I achieved the highest recorded accuracy of approximately 84.2%. Logistic Regression Variant I achieved approximately 78.1% among the classical machine learning models.

9. Comparison with the Research Paper

I added a comparison between my experimental results and the accuracy values reported in the original paper.

The paper reported:

- BERT Variant I: 85%
- BERT Variant II: 91%
- BERT Variant III: 92%

My recorded results were:

- BERT Variant I: 84.2%
- BERT Variant II: 83.8%
- BERT Variant III: 82.9%

The results are not identical to the paper. There are possible methodological differences, including the custom EMOJIXT-style dictionary, preprocessing choices, and data-balancing approach.

The notebook also includes a comparison of per-class F1-scores for selected models.

10. Ablation Experiments

I implemented additional experiments to investigate why results may differ from the original research paper.

Experiment A – Data Leakage Investigation

I compared balancing the complete dataset before splitting with balancing only the training data.

For Random Forest with TF-IDF:

Variant| Training-only SMOTE| SMOTE before splitting
II| 75.7%| 88.3%
III| 75.5%| 88.3%

This experiment showed that balancing before splitting produced much higher accuracy. It demonstrates why test data should remain separate from training.

Experiment B – Emoji Handling and Data Augmentation

I created additional variants to examine the effect of emoji handling separately from data augmentation.

These experiments helped compare the results when emojis were removed, replaced with built-in descriptions, or replaced with sentiment words, both with and without augmentation.

11. MLflow Experiment Tracking

I integrated MLflow into the project to track experiments.

I created the experiment named:

"emoji-sentiment-airline-v2"

For each experiment, MLflow records relevant information, including:

- Model name and variant.
- Feature extraction method.
- Training configuration and parameters.
- Accuracy, precision, recall, and F1-score.
- Training time.
- Confusion matrix.
- Classification report.
- Trained model.

I also implemented the MLflow Model Registry and registered the best models from the recorded main experiments.

The registered models are:

1. "airline-emoji-sentiment-best" – BERT Variant I, accuracy 84.22%.
2. "airline-emoji-sentiment-ml-best" – Logistic Regression Variant I with TF-IDF, accuracy 78.14%.

I successfully created a backup of the MLflow database and experiment artifacts and transferred them to my local computer. I also opened the MLflow dashboard locally to view the experiments and compare their results.

12. Current Project Status

The main implementation is in place. The dataset analysis, emoji handling, preprocessing, classical machine learning experiments, BERT experiments, evaluation, comparison with the paper, ablation experiments, and MLflow tracking have been implemented.

I am currently reviewing BERT training behaviour because the training results show signs of overfitting. The improved BERT training run and its final results still need to be reviewed before treating them as final.

13. Conclusion

So far, I have implemented the main workflow of the research paper using the Twitter US Airline Sentiment dataset.

I experimented with three emoji-handling strategies, four classical machine learning algorithms, two feature extraction techniques, and BERT.

I also added MLflow for experiment tracking and model registration. The experiments show that BERT achieved the best recorded accuracy in my implementation, while the ablation experiments highlighted the importance of preventing data leakage.

The implementation is a reproduction attempt rather than an exact reproduction of the paper because some resources and implementation details, particularly the original EMOJIXT dictionary, were not publicly available.

The remaining work is to finalise the improved BERT experiment, review the final results, and complete the final discussion and submission material.
