# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model was developed by Sakshi Dubey as part of the Udacity "Deploying a Scalable ML Pipeline with FastAPI" project in December 2026. It is a scikit-learn (version 1.7.2) `RandomForestClassifier` with 100 trees, a maximum depth of 15, a minimum of 4 samples per split and `random_state=42`; all other hyperparameters use the scikit-learn defaults. The eight categorical features are one-hot encoded with a `OneHotEncoder` (unknown categories are ignored), the six continuous features are passed through unscaled, and the label is binarized with a `LabelBinarizer`. The trained model, encoder and label binarizer are saved as `model/model.pkl`, `model/encoder.pkl` and `model/lb.pkl`, and are served through a FastAPI application.

## Intended Use

The model predicts whether a person's annual income is greater than $50K (`>50K`) or at most $50K (`<=50K`) from demographic and employment attributes in the 1994 U.S. Census. It is intended for educational purposes: demonstrating how to train, test, monitor and deploy a machine learning model behind a REST API with CI/CD. It is not intended for real-world decisions about individuals, such as hiring, lending, insurance or eligibility for public services.

## Training Data

The data is the Census Income ("Adult") dataset from the UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/20/census+income), extracted from the 1994 Census database. The file `data/census.csv` contains 32,561 rows with 14 features and the `salary` label. About 24.1% of the rows have the label `>50K`. The only preprocessing applied to the file was the removal of the spaces that followed every comma. Missing values recorded as `?` in `workclass`, `occupation` and `native-country` were kept as their own category. The data was split with `train_test_split` into 80% training data (26,048 rows) and 20% test data (6,513 rows), stratified on the label with `random_state=42`.

## Evaluation Data

The evaluation data is the held-out 20% test split (6,513 rows) of the same dataset. It was processed with the encoder and label binarizer that were fitted on the training data only.

## Metrics

The model was evaluated with precision, recall and F1 score, with `>50K` treated as the positive class. On the test set the model achieved the following results:

| Metric    | Value  |
|-----------|--------|
| Precision | 0.7934 |
| Recall    | 0.5855 |
| F1        | 0.6738 |

The same metrics were computed for every value of every categorical feature in the test set (data slices), and the results are saved in `slice_output.txt`. For example, the F1 score is 0.6650 for `sex: Female` and 0.6753 for `sex: Male`, and 0.6778 for `race: White` and 0.6133 for `race: Black`. Performance varies strongly by education. The F1 score is 0.8819 for `Doctorate` and 0.8753 for `Masters`, but only 0.3662 for `HS-grad`, because the model misses most high earners in groups where they are rare.

## Ethical Considerations

The dataset contains sensitive attributes such as race, sex, marital status and native country, and the model uses them directly as features. As a result, its predictions can reflect and reinforce historical income inequalities. The slice metrics show that performance differs between demographic groups. For example, recall for women (0.5388) is lower than for men (0.5941), and recall for the `Amer-Indian-Eskimo` group is 0.3333. Some groups have very few test examples, such as `race: Other` with 45 rows and several native countries with fewer than 10 rows, so their slice metrics are unreliable. The model should not be used to make decisions that affect people.

## Caveats and Recommendations

The data dates from 1994, so the income threshold and the relationships between the features and income are outdated. The classes are imbalanced, and the model favours precision over recall: it misses roughly 41% of people who earn more than $50K. Future work could tune the decision threshold or use class weights to improve recall, tune hyperparameters with cross-validation, run a formal bias audit (for example with Aequitas), and consider removing or mitigating the effect of protected attributes. Retrain the model on recent data before using it for anything beyond this educational project.
