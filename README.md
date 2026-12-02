# Sleep Health and Lifestyle Prediction

A TensorFlow neural network project for predicting a sleep disorder from sleep, lifestyle, demographic, and health-related features.

## Dataset
Kaggle: https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset

The notebook loads `Sleep_health_and_lifestyle_dataset.csv` and predicts the `Sleep Disorder` column.

After removing records without a sleep-disorder value, the notebook uses 155 rows.

The input features are:

- Gender
- Age
- Occupation
- Sleep Duration
- Quality of Sleep
- Physical Activity Level
- Stress Level
- BMI Category
- Heart Rate
- Daily Steps
- Systolic BP
- Diastolic BP

The target classes are encoded with `LabelEncoder`.

## Data Preprocessing

The notebook performs the following preprocessing steps:

1. Loads the dataset with Pandas.
2. Removes the `Person ID` column.
3. Removes rows with a missing `Sleep Disorder` value.
4. Splits `Blood Pressure` into systolic and diastolic blood pressure.
5. Standardizes numerical features with `StandardScaler`.
6. Applies one-hot encoding with `OneHotEncoder(drop='first')` to categorical features.
7. Splits the processed data into 80% training and 20% testing sets.

## Model

The model is a Keras sequential neural network:

- Dense layer: 16 neurons, ReLU activation
- Dropout: 60%
- Dense layer: 8 neurons, ReLU activation
- Dropout: 40%
- Output layer: softmax activation

The model uses:

- Optimizer: Adam
- Loss: Sparse categorical crossentropy
- Metric: Accuracy
- Batch size: 64
- Maximum epochs: 100
- Early stopping: monitors validation loss with patience 10 and restores the best weights

## Notebook Workflow

The notebook includes:

- Dataset preview and information
- Summary statistics
- Age histogram
- BMI category count plot
- Feature preprocessing
- Train/test split
- Neural network training
- Training and validation accuracy plots
- Training and validation loss plots

## Output Interpretation

After removing rows with no `Sleep Disorder` value, the notebook works with 155 records.

The training output is a Keras epoch log. The recorded output begins with:

| Epoch | Training Accuracy | Training Loss | Validation Accuracy | Validation Loss |
|---:|---:|---:|---:|---:|
| 1 | 48.40% | 0.8590 | 41.94% | 0.7220 |
| 2 | 42.54% | 0.8092 | 41.94% | 0.7141 |
| 3 | 44.67% | 0.8418 | 41.94% | 0.7059 |
| 4 | 36.73% | 0.9073 | 41.94% | 0.6981 |
| 5 | 48.91% | 0.8035 | 41.94% | 0.6906 |

- **Accuracy** shows the proportion of records assigned to the correct sleep-disorder class.
- **Loss** measures how far the predicted probability distribution is from the correct class. Lower is better.
- **Training values** come from the 80% training portion.
- **Validation values** come from the 20% test portion used during training.
- In the first five epochs, validation loss decreases while validation accuracy remains at 41.94%. The training accuracy is unstable, so it is important not to treat the early epochs as a final model result.
- Early stopping can stop training before epoch 100 and restore the weights from the epoch with the lowest validation loss.

The accuracy and loss plots show training behavior over the completed epochs. A rising accuracy gap or rising validation loss can indicate overfitting. The notebook does not report a final held-out accuracy, confusion matrix, or per-class classification report, so these metrics should be added before relying on the model in an application.

## Implementation

The trained model can classify a person into one of the encoded `Sleep Disorder` categories based on:

- Demographic information
- Sleep duration and sleep quality
- Occupation
- Physical activity
- Stress level
- BMI category
- Blood pressure
- Heart rate
- Daily steps

A possible implementation flow is:

1. Collect the required values through a form or health questionnaire.
2. Split blood pressure into systolic and diastolic values.
3. Apply the same fitted one-hot encoder and standard scaler used during training.
4. Run the processed features through the neural network.
5. Convert the model's softmax output to the original class name with the inverse of `LabelEncoder`.
6. Display the predicted sleep-disorder category and, optionally, the probability for each category.

Example use cases include:

- A preliminary health dashboard for classifying sleep-disorder risk.
- Screening support for a wellness or lifestyle application.
- Personalized sleep and activity recommendations.
- Research or educational demonstrations of sleep-health classification.

The model is not a medical diagnosis tool. It should not replace a sleep specialist or professional medical evaluation. A production implementation should use more representative data, validation on unseen patients, and proper medical and privacy review.

## Requirements

- Python
- pandas
- numpy
- scikit-learn
- TensorFlow
- Matplotlib
- Seaborn
- Jupyter Notebook or Google Colab

Install the packages with:

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn notebook
```

## Usage

1. Place `Sleep_health_and_lifestyle_dataset.csv` in the same directory as `Sleep_Health_and_Lifestyle_Prediction.ipynb`.
2. Start Jupyter Notebook:

```bash
jupyter notebook
```

3. Open `Sleep_Health_and_Lifestyle_Prediction.ipynb`.
4. Run the notebook cells in order.
