# ML Challenge 2025 - Smart Product Pricing

## Competition Results

**Best Rank: 318 | Final Rank: Under 500 / 10,000+ Teams**

---

## Problem Statement

### Smart Product Pricing Challenge

In e-commerce, determining the optimal price point for products is crucial for marketplace success and customer satisfaction. This challenge involves developing a machine learning solution that analyzes product details to predict product pricing. The relationship between product attributes and pricing is complex, with factors such as brand, specifications, and product quantity directly influencing pricing decisions. The objective is to build a model that can analyze product details holistically and predict optimal pricing.

### Data Description

The dataset consists of the following columns:

1. **sample_id:** A unique identifier for the input sample
2. **catalog_content:** Text field containing title, product description and an Item Pack Quantity(IPQ) concatenated.
3. **image_link:** Public URL where the product image is available for download. 
   Example link - https://m.media-amazon.com/images/I/71XfHPR36-L.jpg
   To download images use `download_images` function from `src/utils.py`. See sample code in `src/test.ipynb`.
4. **price:** Price of the product (Target variable - only available in training data)

### Dataset Details

- **Training Dataset:** 75k products with complete product details and prices
- **Test Set:** 75k products for final evaluation

### Output Format

The output file should be a CSV with 2 columns:

1. **sample_id:** The unique identifier of the data sample. Note the ID should match the test record sample_id.
2. **price:** A float value representing the predicted price of the product.

Note: Ensure predictions are provided for all sample IDs. If the output file contains fewer or more samples than test.csv, the submission will not be evaluated.

### File Descriptions

*Source files*

1. **src/utils.py:** Contains helper functions for downloading images from the image_link. You may need to retry a few times to download all images due to possible throttling issues.
2. **sample_code.py:** Sample dummy code that can generate an output file in the given format. Usage of this file is optional.

*Dataset files*

1. **dataset/train.csv:** Training file with labels (`price`).
2. **dataset/test.csv:** Test file without output labels (`price`). Generate predictions using your model/solution on this file's data and format the output file to match sample_test_out.csv
3. **dataset/sample_test.csv:** Sample test input file.
4. **dataset/sample_test_out.csv:** Sample outputs for sample_test.csv. The output for test.csv must be formatted in the exact same way. Note: The predictions in the file might not be correct

### Constraints

1. Output format must match the provided sample output file exactly.

2. Predicted prices must be positive float values.

3. Final model must use MIT/Apache 2.0 licensed models with up to 8 billion parameters.

### Evaluation Criteria

Submissions are evaluated using **Symmetric Mean Absolute Percentage Error (SMAPE)**: a statistical measure that expresses the relative difference between predicted and actual values as a percentage, treating positive and negative errors equally.

**Formula:**
```
SMAPE = (1/n) * Σ |predicted_price - actual_price| / ((|actual_price| + |predicted_price|)/2)
```

**Example:** If actual price = $100 and predicted price = $120  
SMAPE = |100-120| / ((|100| + |120|)/2) * 100% = 18.18%

**Note:** SMAPE is bounded between 0% and 200%. Lower values indicate better performance.

### Leaderboard Information

- **Public Leaderboard:** Rankings during the challenge are based on 25,000 samples from the test set to provide real-time feedback on model performance.
- **Final Rankings:** Final decisions are based on performance across the complete 75,000 test set along with provided documentation of the proposed approach.

### Submission Requirements

1. Upload a `test_out.csv` file in the portal with the exact same formatting as `sample_test_out.csv`

2. Provide a 1-page document describing:
   - Methodology used
   - Model architecture/algorithms selected
   - Feature engineering techniques applied
   - Any other relevant information about the approach
   
   Note: A sample template for this documentation is provided in Documentation_template.md

### Academic Integrity and Fair Play

**⚠️ STRICTLY PROHIBITED: External Price Lookup**

Participants are **strictly prohibited** from obtaining prices from the internet, external databases, or any sources outside the provided dataset. This includes but is not limited to:
- Web scraping product prices from e-commerce websites
- Using APIs to fetch current market prices
- Manual price lookup from online sources
- Using any external pricing databases or services

**Enforcement:**
- All submitted approaches, methodologies, and code pipelines will be thoroughly reviewed and verified
- Any evidence of external price lookup or data augmentation from internet sources will result in **immediate disqualification**

**Fair Play:** This challenge is designed to test machine learning and data science skills using only the provided training data.

---

## Repository Structure

- **src/utils.py** - Helper functions for image downloading and data processing
- **sample_code.py** - Reference implementation for output file generation
- **dataset/** - Training and test datasets
- **Documentation_template.md** - Template for methodology documentation

## Key Technical Considerations

- Multimodal approach: Combine textual features (catalog_content) and visual features (product images)
- Feature engineering techniques for both text and image data
- Ensemble methods combining different model architectures
- Robust preprocessing and outlier handling strategies
