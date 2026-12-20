# Course Recommendation System

## Project Overview

This project aims to build an intelligent Course Recommendation System for online-learning students using enrollment and engagement data from HarvardX and MITx.

The system analyzes students' course interactions to recommend courses they are likely to take next.

The project integrates data understanding, data cleaning, exploratory data analysis, recommendation models, and an interactive web application built using Streamlit.

## Dataset Description

The project uses the HarvardX / MITx Person-Course Dataset (2012–2013).

**Dataset Overview:**
- Raw records: 673,195
- Cleaned records: 641,138
- Unique students: 476,532
- Number of courses: 16

The dataset contains information about:
- Student and course IDs.
- Course registration and engagement.
- Course viewing and exploration.
- Course certification and grades.
- Student demographics.
- Learning activity statistics.

## Project Workflow

The project follows these main steps:

1. **Data Understanding**
   - Dataset exploration.
   - Data types inspection.
   - Missing values analysis.
   - Duplicate detection.
   - Student and course statistics.

2. **Data Cleaning**
   - Removing duplicate records.
   - Handling missing values.
   - Removing empty columns.
   - Fixing data types and invalid values.

3. **Exploratory Data Analysis (EDA)**
   - Course engagement analysis.
   - Student enrollment patterns.
   - Course popularity analysis.
   - Certification rate analysis.
   - Data visualization.

4. **Interaction Score**
   - Converting engagement indicators into interaction scores for each student-course pair.

5. **Recommendation Models**
   - Association Rules.
   - Popularity-Based Recommendation.
   - Item-Based Collaborative Filtering.
   - Hybrid Recommendation Models.

6. **Model Evaluation**
   - Hit Rate@5.
   - Precision@5.
   - Comparing recommendation performance.

7. **Streamlit Application**
   - Upload datasets.
   - Clean and explore data.
   - Visualize analysis results.
   - Train recommendation models.
   - Generate course recommendations.
   - Export analysis results and visualizations.

## Model Performance

The models are evaluated using a hidden-course recommendation task.

| Model | Hit Rate@5 |
|---|---:|
| Collaborative Filtering | 0.779 |
| Best Hybrid Model | 0.764 |
| Popularity Baseline | 0.687 |
| Association Rules | 0.214 |

Collaborative Filtering achieved the best recommendation performance among the evaluated models.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Mlxtend
- Streamlit
- Jupyter Notebook

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd Course-Recommendation-System
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

## Project Structure

```text
Course-Recommendation-System/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── notebooks/
│   └── analysis.ipynb
│
├── data/
│   └── dataset.csv
│
└── outputs/
    └── visualizations/
```

*Note: The project structure may vary depending on the actual repository files.*

## Conclusion

This project demonstrates an end-to-end data science workflow, combining data preprocessing, exploratory analysis, recommendation algorithms, model evaluation, and interactive application development to provide personalized course recommendations for online learners.
