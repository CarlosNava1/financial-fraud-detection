Financial Fraud Detection with Deep Learning



A deep learning–based system for credit card fraud detection using a highly imbalanced real-world dataset.

The project focuses on fraud recall and discrimination power, rather than raw accuracy, following industry best practices.



&nbsp;Motivation



Financial fraud detection is a critical challenge in modern payment systems. Real datasets typically exhibit:



Extreme class imbalance (≈ 0.17% fraud)



High cost of false negatives



Need for metrics beyond accuracy



This project addresses these challenges using PyTorch and appropriate evaluation metrics.



&nbsp;Modeling Approach



Baseline Multilayer Perceptron (MLP) neural network



Trained using Binary Cross-Entropy loss



Evaluation focused on:



ROC-AUC (primary metric)



Precision / Recall



Decision threshold analysis



The goal is not to maximize accuracy, but to separate fraudulent and legitimate transactions effectively.



&nbsp;Key Results



ROC-AUC ≈ 0.94



Fraud recall adjustable via decision threshold



Clear demonstration of the real-world trade-off:



High recall → more false positives



Threshold tuning based on business constraints



This behavior mirrors real production fraud detection systems.



Project Structure

financial-fraud-detection/

│

├── data/

│   └── creditcard.csv        # Dataset (not included)

│

├── src/

│   ├── train\_baseline.py     # Model training

│   ├── model.py              # Neural network definition

│   └── utils.py              # Metrics and helpers

│

├── results/

│   └── metrics.txt           # Evaluation outputs

│

├── requirements.txt

└── README.md



&nbsp;Dataset



The project uses the Credit Card Fraud Dataset (UCI / Kaggle):



284,807 transactions



492 fraudulent cases (≈ 0.17%)



Features anonymized using PCA



&nbsp;Download link:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud



&nbsp;The dataset is not included in the repository due to size constraints.



Training

python src/train\_baseline.py





The script:



Preprocesses and normalizes data



Trains the neural network



Evaluates performance using ROC-AUC and classification metrics



Allows decision threshold customization



Evaluation Metrics



ROC-AUC (primary)



Precision / Recall



F1-score



Accuracy (not prioritized)



In fraud detection, ROC-AUC and recall are significantly more informative than accuracy.



Real-World Applications



This approach is applicable to:



Banking systems



FinTech platforms



Payment processors



Real-time fraud monitoring pipelines



The model can be deployed as:



A risk scoring engine



A pre-filtering system



A trigger for manual transaction review



&nbsp;Technologies



Python 3.10



PyTorch



NumPy



Scikit-learn



Future Work



Autoencoder-based anomaly detection



Cost-sensitive learning



Ensemble models



Precision–Recall curve analysis



Model deployment as a microservice



&nbsp;Author



Carlos Nava

Telecommunications Engineer

Interests:



Applied Machine Learning



Fraud detection systems



Signal processing, vision, and real-world data

