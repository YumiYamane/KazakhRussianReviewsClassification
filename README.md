# Kazakh and Russian product review Classification

## Reproducing the Experiments

### Requirements
- Google account with access to Google Colab.
- Python environment.
- GPU runtime recommended for training.
- Internet connection for downloading the pretrained Distil-mBERT model and required dependencies.

### Software and hardware environment used

- Python: 3.13.18
- PyTorch: 2.14.1+cu130
- Transformers: 5.24.1
- NumPy: 2.4.6
- Pandas: 2.2.3
- Scikit-learn: 1.6.1
- GPU: Tesla T4

The last section in the main notebook and the `InferenceDemo.ipynb` notebook allow us to see predictions on a new input.

### Distil-mBERT checkpoints

The trained checkpoint files of this model are too large to upload to GitHub, so the links are provided instead:

seed 42 https://drive.google.com/file/d/15qCLCO8zqlL8L-uBBnqGdcyi6dWQHNs3/view?usp=drive_link

seed 123 https://drive.google.com/file/d/1Ayk-bwgoFOn8Um5Hpna1GeFss2nn1qb2/view?usp=drive_link

seed 2026 https://drive.google.com/file/d/1ikaUzNnJgE4EEA68VQ0YJsNuS57DH6nN/view?usp=drive_link

(**LSTM checkpoints** can be found here, on GitHub)

## Introduction 
The main goal of this project was to identify whether a fine-tuned pretrained Transformer classifies real product reviews better than an LSTM trained from scratch. 

The task was formulated as a classification problem with 5 classes. The model has to predict one of five classes given a customer review.

The classes defined are:

- product_defect : the product is not functioning properly
- wrong_or_missing_item : either a wrong item was delivered or it was not delivered at all
- low_quality_but_acceptable : the product quality is not high but a customer accepts due to a low price
- positive_experience : a good feedback on the product
- other_unclear : questions, irrelevant reviews, not clear defined problem with the product

## Dataset Preparation 
Two data sources were used in the project: 
1. russian_reviews_dataset (https://github.com/akanat/russian_reviews_dataset.git) 
2. KazSAnDRA (https://github.com/IS2AI/KazSAnDRA.git) 

A balanced annotation sample was created by extracting 1000 russian and 500 kazakh reviews from the Russian Reviews dataset and 500 kazakh reviews from KazSAnDRA. 

2000 reviews were labeled by AI, so this dataset is partly synthetic. 

Because the number of ‘positive_experience’ reviews was dominating too much, it was reduced from 1768 to 160 to create a more or less balanced dataset. 

The final annotated dataset contains 392 reviews. It was divided into training and validation sets using an 80/20 stratified split. A check for leakage between training and validation sets was done by counting overlapping IDs and duplicate reviews, both of them were 0. 

The test set was manually collected from the Kaspi shop (https://kaspi.kz/shop/almaty/) and labeled by me. It contains 102 reviews in total. 

## Model Architectures 
### LSTM baseline
The LSTM classifier was trained from scratch.

Regular-expression tokenizer was used to convert reviews into lowercase tokens.

Vocabulary contains 10,000 most frequent words in the training set.

Each token was converted into an integer ID and was padded or truncated to the maximum sequence length of 100.

The model has an embedding layer with the dimension of 32, followed by a hidden layer of size 32.

The dropout rate of 0.5 was applied to reduce overfitting on our small training set.

The final output layer is a fully connected linear layer with 5 classes.

In a forward pass, we pack a padded sequence to make the model process only the actual tokens and avoid unnecessary computations on padding positions.

### Distil-mBERT
The second model is the pretrained multilingual Transformer ‘distilbert/distilbert-base-multilingual-cased’.

The model uses its pretrained multilingual tokenizer to convert reviews into input IDs and attention masks.

The model has 6 Transformer layers, 768 dimension size of embedding and hidden layers, and 12 attention heads.

The maximum sequence length was set to 128.

A fresh five-class classification head was added to the pretrained model for each seed.

During the main experiment, the entire Transformer backbone and the classification head were fine-tuned using the annotated review dataset.

## Training Configurations
| Parameter | LSTM | Distil-mBERT |
|---|---|---|
| Initialization | Trained from scratch | Pretrained multilingual model |
| Batch size | 16 | 16 |
| Optimizer | Adam | AdamW |
| Learning rate | 0.0003 | 0.00002 |
| Loss function | Weighted Cross-Entropy | Weighted Cross-Entropy |
| Number of epochs | 20 | 5 |
| Random seeds | 42, 123, 2026 | 42, 123, 2026 |

## Experiments and Results

### LSTM Model Training and Evaluation across 3 seeds
LSTM results:
| Seed | Accuracy | Macro-F1 |
|-----:|---------:|---------:|
| 42   | 0.253165 | 0.199420 |
| 123  | 0.215190 | 0.188891 |
| 2026 | 0.316456 | 0.261109 |
| **Mean** | **0.261603** | **0.216473** |
| **Std**  | **0.051158** | **0.039012** |

### Distil-mBERT Model Training and Evaluation across 3 seeds
Distil-mBERT results:
| Seed | Accuracy | Macro-F1 |
|-----:|---------:|---------:|
| 42   | 0.620253 | 0.526665 |
| 123  | 0.721519 | 0.624185 |
| 2026 | 0.645570 | 0.527254 |
| **Mean** | **0.662447** | **0.559368** |
| **Std**  | **0.052700** | **0.056100** |
 
The fully fine-tuned Distil-mBERT gave better results on the validation set compared with the LSTM. 
This is probably because the model was already pretrained on a large dataset and was only adapted to our review dataset, while the LSTM was trained from scratch on a small training set.

### Testing freezing vs. unfreezing the pretrained layers
The frozen Distil-mBERT results with one seed 42:
| Metric | Score |
|--------|------:|
| Accuracy | 0.430 |
| Macro-F1 | 0.161 |

The frozen Distil-mBERT have significantly lower results compared to unfrozen fully fine-tuned one, because its pretrained backbone could not adapt to our specific review classification task, only the classification head was trained.

### Final evaluation on the test set
The best seeds of each main model was selected based on the validation results. Then, the selected checkpoints of the models with the learned weights were loaded.

| Model | Selected Seed | Accuracy | Macro-F1 |
|-------|--------------:|---------:|---------:|
| LSTM | 2026 | 0.303922 | 0.194057 |
| Distil-mBERT (unfrozen) | 123 | 0.441176 | 0.279182 |

| Model | Seed | Accuracy (Validation) | Macro-F1 (Validation) | Accuracy (Test) | Macro-F1 (Test) | Macro-F1 Drop | Accuracy Drop |
|-------|-----:|----------------------:|----------------------:|----------------:|----------------:|--------------:|--------------:|
| LSTM | 2026 | 0.316 | 0.261 | 0.304 | 0.194 | 0.067 | 0.013 |
| Distil-mBERT | 123 | 0.722 | 0.624 | 0.441 | 0.279 | 0.345 | 0.280 |

The LSTM's performance has not changed much, while Ditil-mBERT demonstrates a significant drop in both macro-F1 and accuracy, although it is still better than the LSTM. This is likely related to the differences between the validation and the test sets. Therefore, we should examine them closer. The details can be seen in the notebook.

### Confusion matrices on the test set

![Test Confusion Matrices](results/test_confusion_matrices.png)

Both models are good at identifying positive_experience reviews, possibly due to class imbalance in the training set, where positive_experience samples were dominating.
The LSTM classifies 21 of the product_defect reviews as other_unclear, while only 2 actual product_defect reviews were classified correctly. Distil-mBERT, on the other hand, predicted product_defect either as product_defect or low_quality_but_acceptable, though it is good at identifying true low_quality_but_acceptable reviews (9 out of 10).
The performance on the remaining categories is hard to tell, because they had fewer test samples. 

## Error Analysis

| Language | LSTM Errors | Distil-mBERT Errors |
|----------|------------:|--------------------:|
| kk       | 22 | 17 |
| mixed    | 8  | 6  |
| ru       | 41 | 34 |
| **Total** | **71** | **57** |

### LSTM
The model experiences some difficulties in correctly classifiying the categories and tends to stick to one category other_unclear.

### Distil-mBERT
The model has fewer errors than the LSTM, but sometimes it struggles to identify the general meaning correctly. It is hard for the model to distinguish between similar categories, such as positive_experience and low_quality_but_acceptable, product_defect and wrong_or_missing_item. The are also difficulties with mixed language reviews and excessively long or short reviews.

| Model | Language | Number of Reviews | Accuracy | Macro-F1 |
|-------|----------|------------------:|---------:|---------:|
| LSTM | kk | 34 | 0.353 | 0.242 |
| LSTM | ru | 58 | 0.293 | 0.176 |
| LSTM | mixed | 10 | Not reported (<20) | Not reported (<20) |
| Distil-mBERT | kk | 34 | 0.500 | 0.284 |
| Distil-mBERT | ru | 58 | 0.414 | 0.241 |
| Distil-mBERT | mixed | 10 | Not reported (<20) | Not reported (<20) |

Both models seem to classify Kazakh reviews better than Russian reviews, although we cannot confidently state that due to the relatively small test set. Distil-mBERT has higher metric scores in both Kazakh with an accuracy of 0.5 and a macro-f1 of 0.284 and Russian reviews with an accuracy of 0.414 and a macro-f1 of 0.241.

The number of mixed reviews is less than 20, so they require a qualitative analysis, which can be seen in the notebook.

## System Design: Real-world Application

In a real-world application, the trained model can be integrated into an E-commerce platform, such as Kaspi, to categorize customer reviews into 5 classes and show them to administrators for further business decisions.

The workflow might look like this:
1.	A customer sends a review in an E-commerce platform.
2.	The platform sends a review to a backend API through HTTP POST request.
3.	The API validates the input and loads the trained model.
4.	The review is tokenized using the same tokenizer as in training.
5.	The model calculates 5 probability scores for each category and outputs the highest one.
6.	The API returns the predicted category.
7.	The prediction is stored in a platform database alongside with the original review.
8.	An administrator dashboard shows 5 review categories and by selecting one of them, the corresponding original reviews are retrieved from the database and displayed.

The model can be updated periodically using the newly collected reviews. The new reviews should be annotated manually and added to the training set. Then the model should be retrained or fine-tuned again using the updated training set. Its performance should be evaluated on a separate test set using at least an accuracy and a macro-F1 scores; per category recall for important classes such as ‘product_defect’ or ‘wrong_or_missing_item’ can be used too. The new version of the model should be deployed only if its performance is sufficiently good (e.g., accuracy above 0.7 and macro-F1 above 0.6).

## Limitations

First of all, the training set and validation sets were small, they contained only 313 and 79 reviews respectively, because most of the reviews in the original dataset with the size of 2000 belonged to the ‘positive_experience’ category and their number had to be reduced for a balance.

Second, some categories have similar meanings such as ‘positive_experience’ and ‘low_quality_but_acceptable’, ‘product_defect’ and ‘wrong_or_missing_item’, making them difficult to distinguish.

Third, the training and the validation sets do not have mixed language reviews, which might be present in real life.

Finally, the limitations above affect the models’ performances considerably, so the predictions would require human review in highly uncertain cases.

## AI disclosure

AI was used to assist in coding, but the suggested code snippets were checked, selected and modified where necessary to match my project. All the interpretations and final implementation decisions I made by myself and take the full responsibility for this project.

## References

russian_reviews_dataset https://github.com/akanat/russian_reviews_dataset.git

KazSAnDRA https://github.com/IS2AI/KazSAnDRA.git

Kaspi shop used for the test set collection https://kaspi.kz/shop/almaty/

Pretrained Transformer Distil-mBERT https://huggingface.co/distilbert/distilbert-base-multilingual-cased
