# CAP6415 Competition 1: Generative Prompt Age Estimation

Praneeth Reddy Gutha  
Florida Atlantic University

## What I wanted to predict

Each picture was made from a prompt that included an age. The goal was to look at the picture and guess the age written in that prompt. Kaggle uses RMSE to score the guesses. It is measured in years, and big misses affect it more than small ones. A lower score is better.

## How the model works

I used the full picture and a few closer views of the face. The full picture gives the models more context, while the closer views give them a better look at details around the face. OpenCV finds the face when it can. When it cannot find one, the code uses a crop near the center. The code also looks at flipped versions of the close crops and averages the features from both views.

I used three pretrained models to turn the pictures into numbers the code can compare. The two age models give clues about age groups. DINOv2 gives broader visual features from the picture and smaller parts of it. A method called kernel ridge regression uses those features and the known ages to learn how to estimate the age in a new picture.

The main model checks which ways of comparing pictures work best on the training data. It also checks whether it tends to guess too high or too low and makes a small correction. For the final prediction, I use 75% of the main model's guess and 25% of the second age model's guess.

The three model IDs are nateraw/vit-age-classifier, facebook/dinov2-base, and dima806/facial_age_image_detection.

## How I checked the model

I split the 424 labeled pictures into five groups using seed 42. Each group took a turn as the test group while the other four were used to fit the model. The code chooses settings using only the training part of each split. This gives one prediction for every labeled picture from a model that did not train on that picture.

The main model scored **5.022** in this check. Adding the second age model brought the score down to **4.964**. The earlier Kaggle upload scored **5.12** on the public leaderboard. The selected final upload scored **4.98** publicly. The private score was still pending when I prepared these files.

## How to run it in Colab

1. Open CAP6415_Age_Final_Submission.ipynb in Google Colab and select a GPU. The notebook needs internet access to download the pretrained models. The packages it uses are listed in requirements.txt.
2. Upload the original competition ZIP and the professor's final test ZIP to the Colab Files panel. Keep their original names.

   Original ZIP: cap6415-competition-generative-prompt-age-estimation.zip  
   Final test ZIP: GenerativePromptAgeEstimation-testset.zip

3. Run all cells. The notebook uses the 424 labeled pictures and makes a prediction for each of the 96 submission pictures. The last cell prints where it saved the CSV.
4. Compare the result with final_age_submission.csv in this folder. That is the file selected on Kaggle. Different package versions or hardware can cause small differences in the numbers.

To repeat the local score check, open CAP6415_Age_Local_Validation.ipynb in a fresh Colab session and upload only the original competition ZIP. It shows the score for each group and the score across all five groups.

The course provides the two data archives.

[Kaggle competition](https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation)
