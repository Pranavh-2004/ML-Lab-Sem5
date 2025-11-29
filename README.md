# UE23CS352A : Machine Learning Laboratory

This repository contains code, documentation, and detailed problem statements for the laboratory exercises conducted during the fifth semester as part of the **Machine Learning (ML)** course.

## Repository Overview

The repository is structured into weekly folders, each dedicated to the laboratory exercises for a specific week, along with a hackathon folder for additional projects.

### Folders

- **Lab1**: PyTorch Basics - Introduction to PyTorch tensors, operations, and fundamental concepts for machine learning.
- **Lab2**: Data Analysis Fundamentals - Hands-on experience with NumPy arrays, Pandas DataFrames, and scikit-learn basics using real-world datasets like Titanic.
- **Lab3**: Decision Trees & Classification - Implementation of decision tree classifiers using both scikit-learn and PyTorch on datasets like mushrooms, nursery, and tic-tac-toe.
- **Lab4**: Hyperparameter Tuning & Ensemble Methods - Manual and automated grid search, voting classifiers, and ROC curve analysis on wine quality, HR attrition, and banknote authentication datasets.
- **Lab5**: Placeholder for future lab content.
- **Lab6**: Polynomial Regression with Neural Networks - Building neural networks to fit polynomial functions with personalized assignments based on student ID.
- **Lab7**: Support Vector Machines (SVM) - Implementation and comparison of SVM classifiers with linear, RBF, and polynomial kernels, including decision boundary visualization.
- **Lab8**: Naive Bayes Classifier - From-scratch implementation of Multinomial Naive Bayes for text classification on PubMed 20k RCT medical abstracts dataset.
- **Lab9**: Unsupervised Learning & Clustering - K-means clustering implementation for bank customer segmentation with PCA dimensionality reduction and silhouette analysis.
- **Lab10**: Convolutional Neural Networks (CNN) - Building and training CNNs for image classification on the Rock-Paper-Scissors dataset using PyTorch.
- **Hackathon**: Contains additional projects and hackathon submissions.

## About the Course

The course, _UE23CS352A : Machine Learning_, focuses on hands-on learning of fundamental machine learning algorithms, deep learning techniques, and practical implementation skills. Topics include supervised learning (classification and regression), unsupervised learning (clustering), neural networks, CNNs, hyperparameter tuning, model evaluation, and data preprocessing.

## Installation Instructions for macOS

To work on the exercises in this repository, you will need Python 3.8+ and various machine learning libraries. Here's how to set up your environment:

### Prerequisites

```bash
# Install Python 3 (if not already installed)
brew install python3

# Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install core ML packages
pip3 install numpy pandas matplotlib seaborn scikit-learn

# Install PyTorch (for Labs 1, 3, 6, 10)
pip3 install torch torchvision torchaudio

# Install Jupyter for notebook exercises
pip3 install jupyter jupyterlab

# Install additional packages for specific labs
pip3 install kagglehub  # For Lab10 dataset download
```

### Running Lab Exercises

Each lab folder contains Jupyter notebooks with specific instructions. Generally:

```bash
# Activate virtual environment
source .venv/bin/activate

# Launch Jupyter Lab
jupyter lab

# Or launch Jupyter Notebook
jupyter notebook

# Navigate to the desired lab folder and open the .ipynb file
```

#### Lab-Specific Instructions

```bash
# Lab1 - PyTorch Basics
cd Lab1
jupyter notebook Pytorch_basics.ipynb

# Lab2 - Data Analysis
cd Lab2
# Work with NumPy_Arrays.ipynb, pandas_tutorial.ipynb, sklearn.ipynb

# Lab3 - Decision Trees
cd Lab3/Sklearn\ Implementation
python3 RR_G_PES1UG23CS433_Lab3.py

# Lab4 - Hyperparameter Tuning
cd Lab4
jupyter notebook RR_G_PES1UG23CS433_PranavHemanth-ML_Lab4.ipynb

# Lab6 - Polynomial Regression
cd Lab6
jupyter notebook RR_G_PES1UG23CS433_PranavHemanth-ML_Lab6.ipynb

# Lab7 - Support Vector Machines
cd Lab7
jupyter notebook RR_G_PES1UG23CS433_PranavHemanth-ML_Lab7.ipynb

# Lab8 - Naive Bayes
cd Lab8
jupyter notebook RR_G_PES1UG23CS433_PranavHemanth-ML_Lab8.ipynb

# Lab9 - K-means Clustering
cd Lab9
jupyter notebook RR_G_PES1UG23CS433_PranavHemanth-ML_Lab9.ipynb

# Lab10 - CNN Image Classification
cd Lab10
jupyter notebook RR_G_PES1UG23CS433_PranavHemanth-ML_Lab10.ipynb
```

## Contributions

We welcome contributions to improve this repository! Here's how you can contribute:

1. **Bug Reports**: If you find any issues in the code or documentation, feel free to open an issue in the repository.
2. **Enhancements**: Submit pull requests to add new features, improve existing code, or update documentation.
3. **Suggestions**: Share your ideas by creating a discussion thread.

### Guidelines for Contributors

- Ensure your code follows Python best practices and PEP 8 style guidelines.
- Provide detailed commit messages and explanations for your changes.
- Test your code thoroughly before submitting a pull request.
- Include appropriate documentation and comments in your code.
- For Jupyter notebooks, ensure all cells run successfully and outputs are cleared before committing.

Thank you for your contributions!

## License

This repository is licensed under the MIT License. See the [LICENSE](LICENSE) file for more details.

## Acknowledgments

Special thanks to the faculty and teaching assistants of UE23CS352A for their guidance and support throughout the course.
