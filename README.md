# Rakuten Product Classification – Multimodal Data Science

Classification of Rakuten France marketplace listings into 27 product type codes, from title, description and product image.

84,916 labelled listings from the [Rakuten France Multimodal Product Data Classification challenge](https://challengedata.ens.fr/participants/challenges/35/), plus 13,812 unlabelled test listings.

Best single model: a linear SVM on TF-IDF text features, weighted F1 0.76. Soft-voting ensemble of text and image models: weighted F1 «0.00».

Capstone of the Data Scientist certification (Liora, in partnership with Université Paris 1 Panthéon-Sorbonne), February to May 2025 · [Demo on Streamlit](https://feb25-bds-rakuten.streamlit.app/)

## Results

| Model | Input | Weighted F1 |
| --- | --- | --- |
| SVM, linear kernel (TF-IDF) | Text | 0.76 |
| CamemBERT, fine-tuned | Text | 0.75 |
| Logistic regression (TF-IDF) | Text | 0.74 |
| XGBoost (TF-IDF) | Text | 0.66 |
| Random forest (TF-IDF) | Text | 0.63 |
| VGG16, transfer learning | Image | 0.58 |
| Soft voting: SVM + CamemBERT + VGG16 | Text + image | «0.00» |

Single-model scores as shown in the final presentation, the Streamlit app (`pages/2_Project_Outline.py`).

## Problem

Each listing has a title, an optional free-text description and a product image. The task is to assign it the correct product type code. Three properties make this non-trivial:

- **Multilingual, noisy text** – most listings are French, with English, German and other languages mixed in; the text contains HTML remnants and encoding errors.
- **Inconsistent images** – the product fills a varying share of the frame, often with wide white margins.
- **Imbalanced classes** – the largest category has 10,209 listings, the smallest 764.

## Approach

### Text

- Cleaning of HTML remnants, redundant characters and encoding errors; handling of duplicate titles and descriptions
- Language detection with langdetect and the Gemini API; translation into French with the DeepL API
- TF-IDF and count vectors for logistic regression, random forest, SVM and XGBoost, tuned with grid search and cross-validation; SMOTETomek resampling tested against the class imbalance
- Fine-tuned CamemBERT (up to 256 tokens, balanced class weights)

### Image

- Bounding-box detection with OpenCV, then crop, pad and resize
- Duplicate detection with perceptual hashes (ImageHash)
- Transfer learning with VGG16 in PyTorch

### Fusion

Soft voting: the class probabilities of SVM, CamemBERT and VGG16 are averaged with equal weight (`votingClassifier.py`).

## Demo

```bash
streamlit run Home.py
```

The app is the project's final presentation: team, project outline and results, modelling, data overview, preprocessing and predictions on individual listings. Product images and model weights are loaded from a Google Cloud Storage bucket.

## Tech Stack

`Python` · `pandas` · `scikit-learn` · `imbalanced-learn` · `XGBoost` · `PyTorch` · `Transformers` · `OpenCV` · `ImageHash` · `NLTK` · `langdetect` · `DeepL API` · `Gemini API` · `Streamlit` · `Google Cloud Storage`

## Repository Structure

```
Home.py, pages/                  Streamlit app (final presentation)
text_utils.py, image_utils.py,   preprocessing and app helpers
loc_utils.py, streamlit_utils.py
votingClassifier.py              soft-voting ensemble and F1 evaluation
Traditional ML (Text).ipynb      classical text models
Rakuten_eCommerce_Products.ipynb text exploration and CamemBERT
Image_classification.ipynb       VGG16 transfer learning
language_analysis.ipynb,         language detection and translation
DeepL.ipynb, gemini.ipynb
X_train.csv, y_train.csv,        challenge text data
X_test.csv
data/, language_analysis/        intermediate datasets
docs/meeting-notes.md            meeting notes and working documents
```

## Setup

```bash
git clone https://github.com/PeterStieg/feb25_bds_classification-of-rakuten-e-commerce-products.git
cd feb25_bds_classification-of-rakuten-e-commerce-products
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` covers the Streamlit app. The notebooks also use XGBoost, imbalanced-learn, Transformers, NLTK and the DeepL and Gemini clients.

The text data is included in this repository. The product images are not: the app loads them from Google Cloud Storage, and for training they are available from the challenge page after registration.

## Team

Team project of three. Main contributions as listed on the app's team page (`pages/1_Team_Presentation.py`):

- **Robert Wilson** – model development and evaluation, classical machine learning, training data enrichment, target data exploration, data visualization
- **Thomas Borer** – text cleaning and localization, model development and evaluation, text classification with BERT, LLM workflow integration, voting classifier
- **Peter Stieg** – «preprocessing of text and images, image classification with VGG16, Streamlit presentation, GitHub management, cloud deployment»

A follow-up project takes a text classifier for the same products into an MLOps pipeline – [may25_bmlops](https://github.com/PeterStieg/may25_bmlops_classification-of-rakuten-e-commerce-products).

---

Meeting notes and working documents from the project are in [`docs/meeting-notes.md`](docs/meeting-notes.md).

<!--
OPEN ITEMS – fill in, then delete this block and every «…» marker:

1. Ensemble score, intro and Results table: weighted F1 of the soft-voting classifier.
   Not in the repository; votingClassifier.py computes it (`--run_type f1`) on a
   stratified 20% split. Value from the final presentation, or rerun.
   If it isn't available: delete the table row and the second sentence of line 3.
2. Your contribution, Team section: the wording in «…» is taken from the app's
   team page. Confirm it or replace it.
-->
