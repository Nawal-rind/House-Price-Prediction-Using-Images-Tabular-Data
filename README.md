# House-Price-Prediction-Using-Images-Tabular-Data


## Objective
Predict housing prices by combining structured (tabular) data with house images using a multimodal machine learning approach.

## Dataset
**House Prices and Images - SoCal** (Kaggle: `ted8080/house-prices-and-images-socal`)

- `socal2.csv` — tabular data containing `image_id`, `bed`, `bath`, `sqft`, and `price`
- `socal_pics/` — folder of house images, each named by `image_id`

A random sample of 2,000 rows (with valid matching images) was used, split into 1,600 training and 400 test samples.

## Approach

1. **Data Preparation**
   - Loaded the CSV and matched each row to its corresponding image file using `image_id`.
   - Filtered out any rows with missing images.
   - Selected tabular features: `bed`, `bath`, `sqft`.
   - Scaled tabular features using `StandardScaler`.
   - Loaded and resized all images to 64x64 pixels, normalized pixel values to [0, 1].

2. **Model Architecture (Multimodal Fusion)**
   - **Image branch:** A Convolutional Neural Network (CNN) with two `Conv2D` + `MaxPooling2D` blocks, followed by a `Dense` layer, to extract visual features from house images.
   - **Tabular branch:** A small feed-forward network (`Dense` layers) to process `bed`, `bath`, `sqft`.
   - **Fusion:** The outputs of both branches were concatenated and passed through additional `Dense` layers to produce a single price prediction (regression output).

3. **Training**
   - Optimizer: Adam
   - Loss function: Mean Absolute Error (MAE)
   - Trained for 15 epochs with batch size 32.

4. **Evaluation**
   - **MAE:** ~287,988
   - **RMSE:** ~409,556

   (Errors are in the same units as house price. Given the wide price range in the dataset and the small sample/simple CNN used for speed, these results reflect a working end-to-end pipeline rather than a fully optimized model.)

## Skills Demonstrated
- Multimodal machine learning
- Convolutional Neural Networks (CNNs)
- Feature fusion (image + tabular)
- Regression modeling and evaluation (MAE, RMSE)

## Tools & Libraries
- Python, Google Colab
- Pandas, NumPy
- TensorFlow / Keras
- scikit-learn
- PIL (image processing)
- Kaggle API (dataset download)

## How to Run
1. Open the notebook in Google Colab.
2. Upload your Kaggle API credentials (`kaggle.json`) or set them manually.
3. Run the cells in order — the notebook downloads the dataset, preprocesses images and tabular data, builds and trains the multimodal model, and evaluates it using MAE and RMSE.

## Possible Improvements
- Use the full dataset instead of a 2,000-row sample.
- Train for more epochs or use a deeper CNN.
- Add data augmentation for images to improve generalization.
